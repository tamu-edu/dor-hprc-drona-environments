"""Text generation on Graphcore IPUs for hf_infer.py (device "ipu"), through PopTorch.

Works for any causal or encoder-decoder model that this transformers version and PopTorch can handle: there are no
model names in here. The layers are divided over the IPUs by size, and the model is compiled for one text length and
batch size before the first answer (minutes). IpuModel has the part of the transformers interface that hf_infer.py uses.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time

MB_PER_IPU = 450        # weights per IPU (in 16 bits); the rest of its 900 MB is for the program and the data
BIG_MB = 900            # larger models are passed to the compiler in a separate file (its own format stops at 2 GB)
LENGTH_STEP = 64        # text lengths are rounded up to this, so that similar runs reuse a compiled model


def log(msg):
    print(msg, flush=True)


def free_ipus():
    """(free, all) healthy IPUs of this node, or None when gc-monitor does not tell."""
    try:
        out = subprocess.run(["gc-monitor", "-j"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout
        ipus = [i for card in json.loads(out.decode())["cards"] for i in card["ipus"]]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None
    healthy = [i for i in ipus if not str(i.get("Error") or "").strip()]
    return sum(1 for i in healthy if not str(i.get("PID") or "").strip(" -")), len(healthy)


def fix_autocast(torch):
    """PyTorch 2.0 knows no autocast for IPU. transformers only asks to switch it off: do that for the CPU type."""
    class Autocast(torch.autocast):
        def __init__(self, device_type, *args, enabled=True, **kwargs):
            if device_type not in ("cpu", "cuda") and not enabled:
                device_type = "cpu"
            super().__init__(device_type, *args, enabled=enabled, **kwargs)
    torch.autocast = Autocast


def pick_next(torch, logits, ids, do_sample=False, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0):
    """Next token per row. logits: batch x vocabulary; ids: the tokens so far per row (for the repetition penalty)."""
    if repetition_penalty and repetition_penalty != 1.0:
        for row, seen in zip(logits, ids):
            seen = torch.tensor(sorted(set(seen)))
            row[seen] = torch.where(row[seen] > 0, row[seen] / repetition_penalty, row[seen] * repetition_penalty)
    if not do_sample:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k:
        kth = logits.topk(min(int(top_k), logits.shape[-1])).values[:, -1:]
        logits = logits.masked_fill(logits < kth, -float("inf"))
    if top_p and top_p < 1.0:
        values, order = logits.sort(descending=True)
        probs = values.softmax(-1)
        values = values.masked_fill(probs.cumsum(-1) - probs >= top_p, -float("inf"))   # the most likely one stays
        logits = torch.full_like(logits, -float("inf")).scatter(-1, order, values)
    return torch.multinomial(logits.softmax(-1), 1)[:, 0]


class IpuModel:
    def __init__(self, torch, model, seq2seq, max_ipus):
        import poptorch
        fix_autocast(torch)
        self.torch, self.poptorch, self.seq2seq, self.max_ipus = torch, poptorch, seq2seq, max_ipus
        self.model = model.half().eval()
        self.config = model.config
        self.emb, self.head = model.get_input_embeddings(), model.get_output_embeddings()
        if self.head is None:
            sys.exit("This model has no separate output layer, so it cannot run on IPU here. Choose a GPU.")
        self.compiled = self.shape = None
        self.tmp = tempfile.TemporaryDirectory(prefix="hf_ipu_")
        self.ipus = 0
        outer = self

        class Net(torch.nn.Module):
            """Scores of the next token only: keeps the (large) output layer to one position per text."""
            def __init__(self):
                super().__init__()
                self.model = outer.model

            def forward(self, ids, mask, at, dec=None):
                args = {"input_ids": ids, "attention_mask": mask, "use_cache": False, "return_dict": False}
                if dec is not None:
                    args["decoder_input_ids"] = dec
                hook = outer.head.register_forward_pre_hook(
                    lambda _m, a: ((a[0] * at.to(a[0].dtype).unsqueeze(-1)).sum(1, keepdim=True),) + tuple(a[1:]))
                try:
                    return self.model(**args)[0][:, 0]
                finally:
                    hook.remove()
        self.net = Net().eval()

    def parameters(self):
        return self.model.parameters()

    def _size(self, module):
        return sum(p.numel() for p in module.parameters()) * 2 / 1e6

    def _layers(self):
        """The model's layers in order: the items of its outermost ModuleLists."""
        torch, layers, lists = self.torch, [], []
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.ModuleList) and len(module) > 1 and not any(name.startswith(x + ".") for x in lists):
                lists.append(name)
                layers += list(module)
        return layers

    def needed(self):
        return 2 ** max(0, math.ceil(math.log2(self._size(self.model) / MB_PER_IPU)))

    def _place(self, n):
        """Divide the layers over n IPUs by size, in order; the embedding is on the first."""
        poptorch = self.poptorch
        poptorch.removeBlocks(self.model)
        layers = self._layers()
        total = self._size(self.model)
        ipu, used, count = 0, total - sum(map(self._size, layers)), [0] * n
        if n > 1:
            poptorch.BeginBlock(self.emb, "embedding", ipu_id=0)
        for i, layer in enumerate(layers):
            size = self._size(layer)
            if ipu < n - 1 and used + size / 2 > total / n:
                ipu, used = ipu + 1, 0
            used += size
            count[ipu] += 1
            if n > 1:
                poptorch.BeginBlock(layer, "layer%d" % i, ipu_id=ipu)
        if n > 1:
            poptorch.BeginBlock(self.head, "head", ipu_id=0 if self.head.weight is self.emb.weight else n - 1)
        opts = poptorch.Options()
        opts.setExecutionStrategy(poptorch.ShardedExecution(poptorch.AutoStage.AutoIncrement))
        opts.setAvailableMemoryProportion({"IPU%d" % i: 0.2 for i in range(n)})
        opts.connectionType(poptorch.ConnectionType.OnDemand)      # compile first, then take the IPUs
        cache = os.path.expandvars(os.environ.get("HF_IPU_CACHE", ""))
        if cache:
            os.makedirs(cache, exist_ok=True)
            opts.enableExecutableCaching(cache)
        if total > BIG_MB:
            opts._Popart.set("saveInitializersToFile", os.path.join(self.tmp.name, "weights.onnx"))
        log("IPUs       %d, layers per IPU: %s" % (n, ", ".join(map(str, count))))
        return opts

    def _wait(self, n):
        """Wait until n IPUs are free (the run's time limit ends a wait that takes too long)."""
        said = False
        while True:
            found = free_ipus()
            if found is None or found[0] >= n:
                return
            if found[1] < n:
                sys.exit("The run needs %d IPUs, but this node has only %d that work. Choose a GPU." % (n, found[1]))
            if not said:
                log("Waiting    needs %d IPUs, %d of %d are free" % (n, found[0], found[1]))
                said = True
            time.sleep(30)

    def prepare(self, longest, new_tokens, batch):
        """Compile for texts of up to `longest` tokens plus the answer. Does nothing when that is already done."""
        limit = getattr(self.config, "max_position_embeddings", None) or getattr(self.config, "n_positions", None)
        up = lambda n: int(math.ceil(n / float(LENGTH_STEP)) * LENGTH_STEP)
        if self.seq2seq:
            shape = (batch, up(longest), up(new_tokens + 1))
        else:
            length = up(longest + new_tokens)
            if limit and length > limit:
                if longest + new_tokens > limit:
                    sys.exit("The longest input has %d tokens; with %d new tokens that is more than this model can handle "
                             "(%d). Lower Max new tokens, or use shorter inputs." % (longest, new_tokens, limit))
                length = limit
            shape = (batch, length, 0)
        if self.compiled is not None and self.shape[0] == batch and all(a >= b for a, b in zip(self.shape, shape)):
            return
        if self.compiled is not None:
            self.compiled.destroy()
        torch, n, t0 = self.torch, self.ipus or self.needed(), time.time()
        ones = torch.ones(shape[0], shape[1], dtype=torch.long)
        example = [ones, ones]
        if self.seq2seq:
            dec = torch.ones(shape[0], shape[2], dtype=torch.long)
            example += [dec.half(), dec]
        else:
            example += [ones.half()]
        while True:
            if n > self.max_ipus:
                sys.exit("The model with these settings needs more than the %d IPUs a run can use here. Use a smaller model, "
                         "a lower Batch size or Max new tokens, or choose a GPU." % self.max_ipus)
            self._wait(n)
            opts = self._place(n)
            log("Compiling  for %s at a time, %s; this takes minutes" % (
                batch, "inputs up to %d and answers up to %d tokens" % shape[1:] if self.seq2seq
                else "input and answer together up to %d tokens" % shape[1]))
            compiled = self.poptorch.inferenceModel(self.net, opts)
            try:
                compiled.compile(*example)
                break
            except Exception as exc:                 # noqa: BLE001  PopTorch raises many types
                text = " ".join(str(exc).split())
                if "out of memory" not in text.lower():
                    sys.exit("This model cannot run on IPU (%s: %s). Choose a GPU." % (type(exc).__name__, text[:600]))
                log("Does not fit on %d IPU(s); trying %d" % (n, n * 2))
                compiled.destroy()
                n *= 2
        self.compiled, self.shape, self.ipus = compiled, shape, n
        log("\nCompiled in %.0f s\n" % (time.time() - t0))

    def _attach(self):
        while not self.compiled.isAttachedToDevice():
            try:
                self.compiled.attachToDevice()
            except Exception as exc:                 # noqa: BLE001  another run took them while we compiled
                found = free_ipus()
                if found is None or found[0] >= self.ipus:
                    sys.exit("Cannot use the IPUs: %s" % " ".join(str(exc).split())[:400])
                self._wait(self.ipus)

    def generate(self, input_ids, attention_mask, max_new_tokens=256, pad_token_id=0, **how):
        """Like transformers' generate for the settings of hf_infer.py; prompts may be padded on the left."""
        torch = self.torch
        prompts = [row[m.bool()].tolist() for row, m in zip(input_ids, attention_mask)]
        real = len(prompts)
        self.prepare(max(map(len, prompts)), max_new_tokens, self.shape[0] if self.shape and self.shape[0] >= real else real)
        self._attach()
        batch, length, dec_length = self.shape
        prompts += [prompts[0]] * (batch - real)     # the batch size is fixed: fill up, drop the extra rows below
        end = self.model.generation_config.eos_token_id
        end = set(end if isinstance(end, (list, tuple)) else [end])
        start = self.config.decoder_start_token_id if self.seq2seq else None
        rows = [[start] for _ in prompts] if self.seq2seq else [list(p) for p in prompts]
        begin = [len(r) for r in rows]
        finished = [i >= real for i in range(batch)]

        def table(lists, width):
            return torch.tensor([r + [pad_token_id] * (width - len(r)) for r in lists])

        def lengths(lists, width):
            return torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in lists])
        width = dec_length or length
        for _ in range(max_new_tokens):
            at = torch.zeros(batch, width)
            for i, r in enumerate(rows):
                at[i, len(r) - 1] = 1
            if self.seq2seq:
                out = self.compiled(table(prompts, length), lengths(prompts, length), at.half(), table(rows, width))
            else:
                out = self.compiled(table(rows, length), lengths(rows, length), at.half())
            for i, token in enumerate(pick_next(torch, out.float(), rows, **how).tolist()):
                if not finished[i]:
                    rows[i].append(token)
                    finished[i] = token in end
            if all(finished):
                break
        answers = [r[b:] for r, b in zip(rows, begin)][:real]
        answers = table(answers, max(map(len, answers)))
        return answers if self.seq2seq else torch.cat([input_ids, answers], dim=1)
