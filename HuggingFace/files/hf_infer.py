#!/usr/bin/env python3
"""Generate text with a Hugging Face model (Inference workflow).

Reads config.json next to the job script (Drona writes it; you can edit it in the preview):
    {"model": "/path/to/model/folder",            a downloaded model (or any folder from save_pretrained)
     "input": {"type": "text", "prompts": ["...", ...]}
           or {"type": "dataset", "dataset": "/path or org/name", "split": "test", "column": "",
               "max_samples": 20},                   column "": found automatically
     "chat": "auto" | "yes" | "no",                  wrap prompts in the model's chat template (auto: if it has one)
     "system_prompt": "",
     "generation": {"max_new_tokens": 200, "do_sample": true, "temperature": 0.7, "top_p": 0.9, "top_k": 50,
                    "repetition_penalty": 1.0},
     "batch_size": 4, "dtype": "auto" | "bfloat16" | "float16" | "float32", "seed": 42,
     "device": "cuda" | "xpu" | "cpu",               what the job asked for: stop when PyTorch does not find that GPU
               or "ipu", "max_ipus": 8,              Graphcore IPUs, see hf_ipu.py (16 bits, no adapter alone)
     "output_dir": "results",
     "session": {"idle_minutes": 15}}                optional: keep the model loaded for more runs, see below

Writes <output_dir>/results.json (prompt, output, token counts per sample) and results.txt (readable).
Causal language models (GPT-style) and encoder-decoder models (T5-style) are supported, and a LoRA adapter
folder of the Fine-tuning workflow (adapter_config.json, no config.json; loaded on its base model with peft).
Runs on NVIDIA GPUs (cuda), Intel GPUs (xpu) or CPU, whichever this PyTorch finds. With the accelerate package the
model is spread over all visible GPUs when it does not fit on one (device_map="auto"); without it, one GPU is used.

Session ("Keep the model loaded"): after the first run the job waits for more runs. Everything goes through
files in the job folder, no port is opened:
    session/<job id>/requests/<id>.json   a run to do: the keys of config.json that may change (input,
                                          generation, chat, system_prompt, batch_size, seed); the model is fixed
    session/<job id>/done/<id>.json       {"ok": true, "folder": "results/run-002"} or {"ok": false, "error": ...}
    session/<job id>/state.json           what the job is doing (the form reads it)
    session/<job id>/end                  create this file to end the session after the current run
Each run writes to its own folder, <output_dir>/run-001, run-002, ... A run that fails does not end the session.
The session ends after idle_minutes without a new run, on "end", or at the job's time limit.
"""
import importlib.util
import json
import os
import signal
import sys
import time

TEXT_COLUMNS = ("text", "prompt", "question", "instruction", "input", "content", "sentence", "query", "document")


def log(msg):
    print(msg, flush=True)


def find_device(torch):
    """("cuda" | "xpu" | "cpu", number of GPUs)."""
    for name in ("cuda", "xpu"):
        backend = getattr(torch, name, None)
        if backend is not None and backend.is_available():
            return name, backend.device_count()
    return "cpu", 0


def check_device(wanted, found):
    """Stop when the job asked for a GPU that PyTorch cannot use, instead of running slowly on the CPU."""
    if wanted in ("cuda", "xpu") and found != wanted:
        sys.exit("The job asked for %s GPUs, but PyTorch finds none on %s. Either this PyTorch is built for "
                 "another kind of GPU, or the node has a problem: run again, and report the node to your HPC support."
                 % ({"cuda": "NVIDIA", "xpu": "Intel"}[wanted], os.uname().nodename))


def pick_dtype(torch, name, device):
    if name and name != "auto":
        return getattr(torch, name)
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16 if device == "xpu" else torch.float32


def load_texts(spec):
    """List of input texts from the config's "input"."""
    if spec.get("type", "text") == "text":
        texts = [p for p in spec.get("prompts", []) if str(p).strip()]
        if not texts:
            sys.exit("config.json: input.prompts is empty.")
        return texts

    from datasets import load_dataset
    name = os.path.expanduser(os.path.expandvars(spec["dataset"]))
    split = spec.get("split") or None
    log("Loading dataset %s%s" % (name, " (split %s)" % split if split else ""))
    ds = load_dataset(name, split=split)
    if not split:                                   # a DatasetDict: take test, validation or train
        for s in ("test", "validation", "train"):
            if s in ds:
                split = s
                break
        else:
            split = list(ds.keys())[0]
        log("  no split given, using %r (available: %s)" % (split, ", ".join(ds.keys())))
        ds = ds[split]
    column = spec.get("column") or ""
    if not column:
        strings = [c for c, f in ds.features.items() if getattr(f, "dtype", "") in ("string", "large_string")]
        column = next((c for c in TEXT_COLUMNS if c in strings), strings[0] if strings else "")
        if not column:
            sys.exit("The dataset has no text column (columns: %s). Set input.column in config.json."
                     % ", ".join(ds.column_names))
        log("  text column: %r (columns: %s)" % (column, ", ".join(ds.column_names)))
    elif column not in ds.column_names:
        sys.exit("The dataset has no column %r (columns: %s)." % (column, ", ".join(ds.column_names)))
    n = int(spec.get("max_samples") or 0)
    if n > 0:
        ds = ds.select(range(min(n, len(ds))))
    log("  %d samples" % len(ds))
    return [str(t) for t in ds[column]]


class Generator:
    """The loaded model; run() generates for one set of inputs and settings."""

    def __init__(self, cfg):
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch, self.transformers = torch, transformers

        self.model_path = model_path = os.path.expanduser(os.path.expandvars(cfg["model"]))
        ipu = cfg.get("device") == "ipu"
        self.device, self.ngpu = ("ipu", 0) if ipu else find_device(torch)
        check_device(cfg.get("device"), self.device)
        spread = self.ngpu > 0 and importlib.util.find_spec("accelerate") is not None
        if self.ngpu > 1 and not spread:
            sys.exit("Using %d GPUs needs the accelerate package (pip install accelerate). Install it, or use 1 GPU."
                     % self.ngpu)
        self.dtype = torch.float16 if ipu else pick_dtype(torch, cfg.get("dtype"), self.device)

        log("Model      %s" % model_path)
        log("Device     %s%s, %s" % (self.device, " x %d" % self.ngpu if self.ngpu else "",
                                     str(self.dtype).replace("torch.", "")))
        log("torch %s, transformers %s" % (torch.__version__, transformers.__version__))

        adapter = (os.path.isfile(os.path.join(model_path, "adapter_config.json"))
                   and not os.path.isfile(os.path.join(model_path, "config.json")))
        if adapter:                                  # a LoRA adapter alone: peft loads its base model too
            from peft import AutoPeftModelForCausalLM
            with open(os.path.join(model_path, "adapter_config.json")) as fh:
                log("LoRA adapter on %s" % json.load(fh).get("base_model_name_or_path", "?"))
            mcfg, self.seq2seq, Model = None, False, AutoPeftModelForCausalLM
        else:
            mcfg = AutoConfig.from_pretrained(model_path)
            self.seq2seq = bool(getattr(mcfg, "is_encoder_decoder", False))
            Model = AutoModelForSeq2SeqLM if self.seq2seq else AutoModelForCausalLM
        dtype_key = ("dtype" if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56)
                     else "torch_dtype")
        kwargs = {dtype_key: self.dtype}
        if ipu:
            kwargs["attn_implementation"] = "eager"
        if spread:
            kwargs["device_map"] = "auto"
        t0 = time.time()
        try:
            self.model = Model.from_pretrained(model_path, **kwargs)
        except ValueError as exc:
            sys.exit("This model cannot generate text (%s: %s). Inference supports causal LM (GPT-style) and "
                     "encoder-decoder (T5-style) models."
                     % (", ".join(getattr(mcfg, "architectures", None) or ["?"]), exc))
        if self.ngpu and not spread:                 # one GPU without accelerate: load in memory, then move
            try:
                self.model.to(self.device)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                sys.exit("The model does not fit in the memory of this GPU. Use a GPU with more memory, or install "
                         "accelerate in the environment and use several GPUs.")
        self.model.eval()
        self.tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        template = os.path.join(model_path, "chat_template.jinja")
        if not getattr(self.tok, "chat_template", None) and os.path.isfile(template):
            with open(template, encoding="utf-8") as fh:     # its own file since transformers 4.50; older ones miss it
                self.tok.chat_template = fh.read()
        if ipu:
            from hf_ipu import IpuModel
            self.model = IpuModel(torch, self.model, self.seq2seq, int(cfg.get("max_ipus") or 8))
        log("Loaded in %.0f s%s" % (time.time() - t0, "; layers per GPU: %s" % _spread(self.model)
                                    if self.ngpu > 1 else ""))

    def run(self, cfg, texts, out_dir):
        """Generate for the texts with the settings of cfg; write results.json and results.txt to out_dir."""
        torch, tok, seq2seq = self.torch, self.tok, self.seq2seq
        seed = int(cfg.get("seed", 42))
        self.transformers.set_seed(seed)
        chat = cfg.get("chat", "auto")
        use_chat = (not seq2seq) and getattr(tok, "chat_template", None) and chat in ("auto", "yes")
        if chat == "yes" and not use_chat:
            log("Note: the model has no chat template; prompts are used as they are.")
        system = (cfg.get("system_prompt") or "").strip()

        def render(text):
            if not use_chat:
                return text
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        gen = dict(cfg.get("generation", {}))
        if not gen.get("do_sample", True):
            for k in ("temperature", "top_p", "top_k"):
                gen.pop(k, None)
        gen["pad_token_id"] = tok.pad_token_id
        batch = max(int(cfg.get("batch_size", 4)), 1)
        first = next(self.model.parameters()).device

        os.makedirs(out_dir, exist_ok=True)
        results, new_tokens, t_gen = [], 0, time.time()
        log("Generating for %d input(s), %d at a time%s\n" % (len(texts), batch,
                                                              ", chat template" if use_chat else ""))
        if self.device == "ipu":                     # compiled once, for the longest input
            batch = min(batch, len(texts))
            self.model.prepare(max(len(ids) for ids in tok([render(t) for t in texts], truncation=True,
                                                           add_special_tokens=not use_chat)["input_ids"]),
                               int(gen.get("max_new_tokens", 256)), batch)
            self.ngpu, t_gen = self.model.ipus, time.time()
        for start in range(0, len(texts), batch):
            chunk = texts[start:start + batch]
            enc = tok([render(t) for t in chunk], return_tensors="pt", padding=True, truncation=True,
                      add_special_tokens=not use_chat).to(first)
            with torch.no_grad():
                out = self.model.generate(**enc, **gen)
            for i, text in enumerate(chunk):
                ids = out[i] if seq2seq else out[i][enc["input_ids"].shape[1]:]
                answer = tok.decode(ids, skip_special_tokens=True).strip()
                n_new = int((ids != tok.pad_token_id).sum())
                new_tokens += n_new
                results.append({"index": start + i, "prompt": text, "output": answer,
                                "prompt_tokens": int(enc["attention_mask"][i].sum()), "new_tokens": n_new})
                log("=== %d ===\n>>> %s\n%s\n" % (start + i + 1, text[:300] + ("..." if len(text) > 300 else ""),
                                                 answer))
        secs = time.time() - t_gen

        summary = {"model": self.model_path, "device": self.device, "gpus": self.ngpu,
                   "dtype": str(self.dtype).replace("torch.", ""),
                   "samples": len(results), "new_tokens": new_tokens, "seconds": round(secs, 1),
                   "tokens_per_second": round(new_tokens / secs, 1) if secs else None,
                   "chat_template": bool(use_chat), "system_prompt": system if use_chat else "",
                   "generation": cfg.get("generation", {}), "seed": seed,
                   "job_id": os.environ.get("SLURM_JOB_ID", ""), "finished": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(
                       time.time() + int(os.environ.get("HF_CLOCK_SHIFT") or 0)))}   # an IPU node's clock can be off
        with open(os.path.join(out_dir, "results.txt"), "w", encoding="utf-8") as fh:
            for r in results:
                fh.write("=== %d ===\n>>> %s\n\n%s\n\n" % (r["index"] + 1, r["prompt"], r["output"]))
        write_json(os.path.join(out_dir, "results.json"), {"summary": summary, "results": results})
        log("Done: %d samples, %d new tokens in %.0f s (%.1f tokens/s)" % (len(results), new_tokens, secs,
                                                                             summary["tokens_per_second"] or 0))
        log("Results in %s/results.json and results.txt" % out_dir)


def write_json(path, data):
    """Write and rename, so a reader never sees half a file."""
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


class Stop(BaseException):
    """Slurm ends the job (cancel or time limit)."""


class Session:
    """Runs from files in session/<job id>/, see the top of this file."""
    POLL = 1.0                                       # seconds between looks at the requests folder
    PER_RUN = ("input", "generation", "chat", "system_prompt", "batch_size", "seed")

    def __init__(self, cfg):
        self.cfg = cfg
        self.idle = max(float(cfg["session"].get("idle_minutes") or 15), 0.05) * 60
        self.dir = os.path.join("session", os.environ.get("SLURM_JOB_ID") or "local")
        self.requests = os.path.join(self.dir, "requests")
        self.done = os.path.join(self.dir, "done")
        for d in (self.requests, self.done):
            os.makedirs(d, exist_ok=True)
        self.out = cfg.get("output_dir") or "results"
        self.runs = 0
        signal.signal(signal.SIGTERM, self._terminate)

    @staticmethod
    def _terminate(_sig, _frame):
        raise Stop()

    def state(self, state, **more):
        data = {"state": state, "job_id": os.environ.get("SLURM_JOB_ID", ""), "model": self.cfg["model"],
                "idle_minutes": self.idle / 60, "runs": self.runs,
                "job_end": os.environ.get("SLURM_JOB_END_TIME", ""), "updated": int(time.time())}
        data.update(more)
        write_json(os.path.join(self.dir, "state.json"), data)

    def new_folder(self):
        os.makedirs(self.out, exist_ok=True)
        n = 1
        while True:                                  # never reuse a folder, also not of an earlier job
            path = os.path.join(self.out, "run-%03d" % n)
            try:
                os.mkdir(path)
                return path
            except FileExistsError:
                n += 1

    def do(self, gen, cfg, request_id=""):
        folder = self.new_folder()
        self.runs += 1
        log("\n######## %s ########" % os.path.basename(folder))
        self.state("busy", folder=folder)
        answer = {"ok": True, "folder": folder}
        try:
            write_json(os.path.join(folder, "config.json"), cfg)
            gen.run(cfg, load_texts(cfg.get("input", {})), folder)
        except (Exception, SystemExit) as exc:       # a bad request or out of memory: the session goes on
            answer = {"ok": False, "folder": folder, "error": "%s: %s" % (type(exc).__name__, exc)
                      if not isinstance(exc, SystemExit) else str(exc)}
            log("This run failed: %s" % answer["error"])
            write_json(os.path.join(folder, "error.json"), answer)
        if not answer["ok"] and gen.ngpu:
            getattr(gen.torch, gen.device).empty_cache()
        if request_id:
            write_json(os.path.join(self.done, request_id + ".json"), answer)

    def claim(self):
        """(id, settings) of the oldest request, or None. The rename makes it ours: the sender can only take
        back a request that is still in the folder."""
        for name in sorted(n for n in os.listdir(self.requests) if n.endswith(".json") and n[0] != "."):
            taken = os.path.join(self.dir, "current.json")
            try:
                os.replace(os.path.join(self.requests, name), taken)
            except FileNotFoundError:
                continue
            try:
                with open(taken, encoding="utf-8") as fh:
                    req = json.load(fh)
                if not isinstance(req, dict):
                    raise ValueError("not a JSON object")
            except ValueError as exc:
                log("Request %s is not valid JSON: %s" % (name, exc))
                write_json(os.path.join(self.done, name), {"ok": False, "error": "not valid JSON: %s" % exc})
                continue
            return name[:-5], req
        return None

    def serve(self):
        reason = "stopped by an error (see the job log)"
        try:
            self.state("loading")
            gen = Generator(self.cfg)
            self.do(gen, {k: v for k, v in self.cfg.items() if k != "session"})
            reason = self.loop(gen)
        except Stop:
            reason = "the job was cancelled or reached its time limit"
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            self.state("ended", reason=reason)
            log("\nSession ended: %s. %d run(s) in %s/" % (reason, self.runs, self.out))

    def loop(self, gen):
        log("\nThe model stays loaded: send more prompts with Run a model > Use a loaded model. The session ends after %g min "
            "without a run." % (self.idle / 60))
        since, waiting = time.time(), False
        while True:
            if os.path.exists(os.path.join(self.dir, "end")):
                return "ended by you"
            req = self.claim()
            if req:
                cfg = {k: v for k, v in self.cfg.items() if k != "session"}
                cfg.update({k: v for k, v in req[1].items() if k in self.PER_RUN})
                self.do(gen, cfg, req[0])
                since, waiting = time.time(), False
                continue
            if time.time() - since > self.idle:
                return "no new run for %g minutes" % (self.idle / 60)
            if not waiting:
                self.state("waiting", idle_until=int(since + self.idle))
                waiting = True
            time.sleep(self.POLL)


def main():
    with open(sys.argv[1] if len(sys.argv) > 1 else "config.json", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if cfg.get("session"):
        Session(cfg).serve()
        return
    texts = load_texts(cfg.get("input", {}))         # before the model: a wrong dataset fails quickly
    Generator(cfg).run(cfg, texts, cfg.get("output_dir") or "results")


def _spread(model):
    m = getattr(model, "hf_device_map", None) or {}
    count = {}
    for dev in m.values():
        count[dev] = count.get(dev, 0) + 1
    return ", ".join("%s: %d" % (k, v) for k, v in sorted(count.items(), key=lambda kv: str(kv[0])))


if __name__ == "__main__":
    main()
