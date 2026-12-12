#!/usr/bin/env python3
"""Fine-tune a Hugging Face model with the Trainer (Fine-tuning workflow).

Reads config.json next to the job script (Drona writes it; you can edit it in the preview):
    {"model": "/path/to/model/folder",
     "task": "causal_lm" | "classification",
     "data": {"source": "/path/to/dataset/folder" | "org/name" | "/path/file.jsonl|.json|.csv|.parquet",
              "subset": "", "train_split": "train", "eval_split": "", "eval_fraction": 0.1,
              "max_samples": 0, "max_length": 512},
     "columns": {"format": "text" | "pair", "text": "", "prompt": "", "context": "", "response": "", "label": ""},
                 causal_lm: format "text" (train on all of the text column) or "pair" (prompt + response
                 columns, loss on the response only); a column "" is found automatically, except context:
                 optional, its text (where a row has any) goes below the prompt; "" = none
                 classification: "text" + "label" (strings or numbers; classes found in the data)
     "chat": "auto" | "yes" | "no",          prompt/response pairs in the model's chat template
     "method": "full" | "lora",
     "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "load_in_4bit": false},
     "training": {"epochs": 1, "max_steps": 0, "learning_rate": 2e-5, "batch_size": 8, "grad_accum": 1,
                  "warmup_ratio": 0.03, "weight_decay": 0.0, "gradient_checkpointing": false,
                  "save_total_limit": 2, "logging_steps": 10},
     "wandb": {"enabled": false, "project": "drona-huggingface"},
     "device": "cuda" | "xpu" | "cpu",       what the job asked for: stop when PyTorch does not find that GPU
     "seed": 42, "output_dir": "results"}

Writes <output_dir>/checkpoints/ (one per epoch, the last save_total_limit kept), <output_dir>/final_model/
(LoRA: the base model with the adapter merged in, plus the adapter alone in <output_dir>/adapter/; LoRA on a
4-bit model: the adapter only, which Inference loads on top of its base model), metrics.json and
trainer_state.json (loss per step).
Runs on NVIDIA GPUs (cuda), one Intel GPU (xpu) or CPU. Mixed precision: bfloat16 on GPUs that support it, else float16; float32 on CPU.
"""
import inspect
import json
import math
import os
import sys
import time

TEXT_COLUMNS = ("text", "sentence", "content", "document", "review", "question", "prompt", "input")
PROMPT_COLUMNS = ("prompt", "instruction", "question", "input", "query")
CONTEXT_COLUMNS = ("context", "input")   # only suggested at Generate, never used unasked
RESPONSE_COLUMNS = ("response", "output", "answer", "completion", "target", "chosen")
LABEL_COLUMNS = ("label", "labels", "class", "category", "target")
FILE_TYPES = {".json": "json", ".jsonl": "json", ".csv": "csv", ".tsv": "csv", ".parquet": "parquet",
              ".txt": "text"}


def log(msg):
    print(msg, flush=True)


def fail(msg):
    sys.exit("ERROR: " + msg)


def find_device(torch, wanted):
    """("cuda" | "xpu" | "cpu", number of GPUs); stops when the job asked for a GPU that PyTorch cannot use."""
    found, count = "cpu", 0
    for name in ("cuda", "xpu"):
        backend = getattr(torch, name, None)
        if backend is not None and backend.is_available():
            found, count = name, backend.device_count()
            break
    if wanted in ("cuda", "xpu") and found != wanted:
        fail("The job asked for %s GPUs, but PyTorch finds none on %s. Either this PyTorch is built for another kind "
             "of GPU, or the node has a problem: run again, and report the node to your HPC support."
             % ({"cuda": "NVIDIA", "xpu": "Intel"}[wanted], os.uname().nodename))
    return found, count


# --------------------------------------------------------------------------- data

def load_splits(data):
    """(train, eval or None) datasets from the config's "data"."""
    from datasets import load_dataset
    src = os.path.expanduser(os.path.expandvars(data["source"]))
    subset = data.get("subset") or None
    ext = os.path.splitext(src)[1].lower()
    if os.path.isfile(src):
        if ext not in FILE_TYPES:
            fail("%s: use a .jsonl, .json, .csv, .tsv, .parquet or .txt file." % src)
        kwargs = {"delimiter": "\t"} if ext == ".tsv" else {}
        log("Loading %s" % src)
        ds = load_dataset(FILE_TYPES[ext], data_files={"train": src}, **kwargs)
    else:
        log("Loading dataset %s%s" % (src, " (subset %s)" % subset if subset else ""))
        ds = load_dataset(src, subset)
    log("  splits: %s" % ", ".join("%s %d" % (k, len(v)) for k, v in ds.items()))

    train_name = data.get("train_split") or "train"
    if train_name not in ds:
        fail("The dataset has no split %r (splits: %s)." % (train_name, ", ".join(ds)))
    train = ds[train_name]
    eval_name = data.get("eval_split") or ""
    frac = float(data.get("eval_fraction") or 0)
    evaluation = None
    if eval_name:
        if eval_name not in ds:
            fail("The dataset has no split %r for evaluation (splits: %s)." % (eval_name, ", ".join(ds)))
        evaluation = ds[eval_name]
    elif frac > 0:
        parts = train.train_test_split(test_size=frac, seed=int(data.get("seed", 42)))
        train, evaluation = parts["train"], parts["test"]
        log("  evaluation: %.0f%% of %s held out" % (frac * 100, train_name))
    n = int(data.get("max_samples") or 0)
    if n > 0:
        train = train.shuffle(seed=int(data.get("seed", 42))).select(range(min(n, len(train))))
        if evaluation is not None:
            # shuffled: a split may be sorted by label (imdb), and its first rows are then all one class
            evaluation = evaluation.shuffle(seed=int(data.get("seed", 42))).select(
                range(min(max(n // 10, 1), len(evaluation))))
    log("  training on %d samples%s" % (len(train), ", evaluating on %d" % len(evaluation)
                                         if evaluation is not None else ", no evaluation"))
    return train, evaluation


def pick(columns, given, candidates, what):
    if given:
        if given not in columns:
            fail("The dataset has no column %r for the %s (columns: %s)." % (given, what, ", ".join(columns)))
        return given
    found = next((c for c in candidates if c in columns), "")
    if not found:
        fail("No %s column found among %s; set it in the form (columns: %s)." % (what, ", ".join(candidates),
                                                                               ", ".join(columns)))
    log("  %s column: %r" % (what, found))
    return found


# --------------------------------------------------------------------------- tasks

def prepare_causal_lm(cfg, tok, train, evaluation):
    """Tokenized datasets with labels; prompt tokens are masked (-100) for prompt/response pairs."""
    cols = cfg.get("columns", {})
    names = train.column_names
    max_len = int(cfg["data"].get("max_length") or 512)
    use_pairs = cols.get("format", "text") == "pair"
    chat = cfg.get("chat", "auto")
    templ = getattr(tok, "chat_template", None) and chat in ("auto", "yes")
    if use_pairs:
        p_col = pick(names, cols.get("prompt"), PROMPT_COLUMNS, "prompt")
        r_col = pick(names, cols.get("response"), RESPONSE_COLUMNS, "response")
        c_col = cols.get("context") or ""
        if c_col:
            pick(names, c_col, (), "context")
        log("  training on %s%s -> %s pairs%s (loss on the response only)" % (
            p_col, " + " + c_col if c_col else "", r_col, ", chat template" if templ else ""))
    else:
        t_col = pick(names, cols.get("text"), TEXT_COLUMNS, "text")
        log("  training on the whole text of %r" % t_col)

    def encode(ex):
        if not use_pairs:
            ids = tok(str(ex[t_col]) + (tok.eos_token or ""), truncation=True, max_length=max_len,
                      add_special_tokens=True)["input_ids"]
            return {"input_ids": ids, "labels": list(ids)}
        prompt, answer = str(ex[p_col]), str(ex[r_col])
        context = str(ex[c_col]).strip() if c_col and ex[c_col] is not None else ""
        if context:
            prompt += "\n\n" + context
        if templ:
            head = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True)
            full = tok.apply_chat_template([{"role": "user", "content": prompt},
                                            {"role": "assistant", "content": answer}], tokenize=False)
            special = False
        else:
            head = prompt + "\n"
            full = head + answer + (tok.eos_token or "")
            special = True
        head_ids = tok(head, add_special_tokens=special)["input_ids"]
        ids = tok(full, add_special_tokens=special, truncation=True, max_length=max_len)["input_ids"]
        n = min(len(head_ids), len(ids))
        return {"input_ids": ids, "labels": [-100] * n + ids[n:]}

    def tokenize(ds):
        out = ds.map(encode, remove_columns=ds.column_names, desc="tokenizing")
        kept = out.filter(lambda ex: any(l != -100 for l in ex["labels"]), desc="dropping empty")
        if len(kept) < len(out):
            log("  left out %d of %d samples: nothing to learn within %d tokens (the prompt fills them, or the text is "
                "empty); a larger Max length keeps long ones" % (len(out) - len(kept), len(out), max_len))
        return kept

    return tokenize(train), (tokenize(evaluation) if evaluation is not None else None), None


def prepare_classification(cfg, tok, train, evaluation):
    """Tokenized datasets with integer labels; returns (train, eval, label names)."""
    cols = cfg.get("columns", {})
    names = train.column_names
    t_col = pick(names, cols.get("text"), TEXT_COLUMNS, "text")
    l_col = pick(names, cols.get("label"), LABEL_COLUMNS, "label")
    max_len = int(cfg["data"].get("max_length") or 512)
    feature = train.features[l_col]
    if hasattr(feature, "names"):                         # ClassLabel: names given; -1 = unlabelled
        labels = list(feature.names)
        to_id = None
    else:
        values = sorted({v for v in train[l_col] if v is not None and v != ""}, key=lambda v: (str(type(v)), v))
        if all(isinstance(v, int) for v in values) and values and min(values) >= 0:
            labels = [str(i) for i in range(max(values) + 1)]
            to_id = None
        else:
            labels = [str(v) for v in values]
            to_id = {v: i for i, v in enumerate(values)}
    if len(labels) < 2:
        fail("The label column %r has fewer than 2 classes." % l_col)
    log("  %d classes: %s%s" % (len(labels), ", ".join(labels[:10]), " ..." if len(labels) > 10 else ""))

    def encode(ex):
        enc = tok(str(ex[t_col]), truncation=True, max_length=max_len)
        value = ex[l_col]
        enc["labels"] = to_id.get(value, -1) if to_id is not None else (-1 if value is None else int(value))
        return enc

    def tokenize(ds):
        out = ds.map(encode, remove_columns=ds.column_names, desc="tokenizing")
        return out.filter(lambda ex: 0 <= ex["labels"] < len(labels), desc="dropping unlabelled")

    return tokenize(train), (tokenize(evaluation) if evaluation is not None else None), labels


class PadCollator:
    """Pads input_ids/attention_mask with the pad token and labels with -100 (causal LM)."""

    def __init__(self, tok):
        self.pad = tok.pad_token_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad] * (n - len(b["input_ids"])) for b in batch]
        mask = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        labels = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask),
                "labels": torch.tensor(labels)}


def accuracy(pred):
    import numpy as np
    logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
    return {"accuracy": float((np.argmax(logits, axis=-1) == pred.label_ids).mean())}


# --------------------------------------------------------------------------- main

def main():
    with open(sys.argv[1] if len(sys.argv) > 1 else "config.json") as fh:
        cfg = json.load(fh)
    cfg["data"]["seed"] = cfg.get("seed", 42)
    task = cfg.get("task", "causal_lm")
    method = cfg.get("method", "full")
    lora = cfg.get("lora", {})
    tr = cfg.get("training", {})
    out_dir = os.path.abspath(cfg.get("output_dir") or "results")

    import torch
    import transformers
    from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)

    seed = int(cfg.get("seed", 42))
    transformers.set_seed(seed)
    device, ngpu = find_device(torch, cfg.get("device"))
    gpu = device != "cpu"
    bf16 = gpu and (device == "xpu" or torch.cuda.is_bf16_supported())
    fp16 = gpu and not bf16
    quant = method == "lora" and bool(lora.get("load_in_4bit"))
    if quant and not gpu:
        fail("4-bit loading needs a GPU.")
    model_path = os.path.expanduser(os.path.expandvars(cfg["model"]))

    log("Model      %s" % model_path)
    log("Task       %s, %s%s" % (task, "LoRA" if method == "lora" else "full fine-tuning", " on 4-bit" if quant else ""))
    log("Device     %s, %s" % ("%s x %d" % (device, ngpu) if gpu else "cpu",
                               "bf16 mixed precision" if bf16 else "fp16 mixed precision" if fp16 else "fp32"))
    log("torch %s, transformers %s" % (torch.__version__, transformers.__version__))

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    train, evaluation = load_splits(cfg["data"])
    if task == "classification":
        train, evaluation, labels = prepare_classification(cfg, tok, train, evaluation)
    else:
        train, evaluation, labels = prepare_causal_lm(cfg, tok, train, evaluation)
    if len(train) == 0:
        fail("No training samples left after tokenizing; check the columns.")

    # model
    kwargs = {}
    if method == "lora":                     # frozen base in half precision; adapters train in fp32
        kwargs["torch_dtype"] = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32
    if quant:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
        kwargs["device_map"] = {"": 0}
    if "torch_dtype" in kwargs and tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56):
        kwargs["dtype"] = kwargs.pop("torch_dtype")
    if task == "classification":
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, num_labels=len(labels), id2label=dict(enumerate(labels)),
            label2id={l: i for i, l in enumerate(labels)}, ignore_mismatched_sizes=True, **kwargs)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tok.pad_token_id
        collator = DataCollatorWithPadding(tok)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        collator = PadCollator(tok)
    gc = bool(tr.get("gradient_checkpointing"))
    if method == "lora":
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        if quant:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gc)
        elif gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        targets = lora.get("target_modules") or "all-linear"
        if isinstance(targets, str) and targets != "all-linear":
            targets = [t.strip() for t in targets.replace(",", " ").split() if t.strip()]
        model = get_peft_model(model, LoraConfig(
            r=int(lora.get("r", 16)), lora_alpha=int(lora.get("alpha", 32)),
            lora_dropout=float(lora.get("dropout", 0.05)), target_modules=targets,
            task_type=TaskType.SEQ_CLS if task == "classification" else TaskType.CAUSAL_LM))
        model.print_trainable_parameters()
        if gc:
            log("  gradient checkpointing on: %s" % getattr(model.base_model.model, "is_gradient_checkpointing", "?"))

    # training arguments (names differ between transformers versions)
    params = inspect.signature(TrainingArguments.__init__).parameters
    has_eval = evaluation is not None and len(evaluation) > 0
    args = {
        "output_dir": os.path.join(out_dir, "checkpoints"),
        "num_train_epochs": float(tr.get("epochs", 1)),
        "max_steps": int(tr.get("max_steps") or -1) or -1,
        "learning_rate": float(tr.get("learning_rate", 2e-5)),
        "per_device_train_batch_size": int(tr.get("batch_size", 8)),
        "per_device_eval_batch_size": int(tr.get("batch_size", 8)),
        "gradient_accumulation_steps": int(tr.get("grad_accum", 1)),
        "warmup_ratio": float(tr.get("warmup_ratio", 0.03)),
        "weight_decay": float(tr.get("weight_decay", 0.0)),
        "lr_scheduler_type": "cosine",
        "logging_steps": int(tr.get("logging_steps", 10)),
        "logging_first_step": True,
        "save_strategy": "epoch" if int(tr.get("max_steps") or 0) <= 0 else "steps",
        "save_total_limit": int(tr.get("save_total_limit", 2)),
        "bf16": bf16, "fp16": fp16,
        "gradient_checkpointing": gc and method != "lora",
        "seed": seed,
        "report_to": ["wandb"] if cfg.get("wandb", {}).get("enabled") else "none",
        "run_name": os.environ.get("SLURM_JOB_NAME") or "drona-finetune",
        "dataloader_num_workers": min(4, max(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")) - 1, 0)),
        "remove_unused_columns": False,
    }
    if args["save_strategy"] == "steps":
        args["save_steps"] = args["max_steps"]
    strategy = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    args[strategy] = args["save_strategy"] if has_eval else "no"
    if has_eval and args["save_strategy"] == "steps":
        args["eval_steps"] = args["max_steps"]
    if not gpu and "use_cpu" in params:
        args["use_cpu"] = True
    if "warmup_ratio" not in params:          # transformers 5: warmup_steps takes a ratio below 1
        args["warmup_steps"] = args.pop("warmup_ratio")
    if "activation_checkpointing" in params:  # transformers 5 name; gradient_checkpointing is its alias
        args["activation_checkpointing"] = args.pop("gradient_checkpointing")
    unknown = [k for k in args if k not in params]
    for k in unknown:
        log("Note: this transformers version has no TrainingArguments.%s; it is left out." % k)
        args.pop(k)
    if cfg.get("wandb", {}).get("enabled"):
        os.environ.setdefault("WANDB_PROJECT", cfg["wandb"].get("project") or "drona-huggingface")
    trainer_kwargs = {"model": model, "args": TrainingArguments(**args), "train_dataset": train,
                      "eval_dataset": evaluation if has_eval else None, "data_collator": collator}
    tparams = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs["processing_class" if "processing_class" in tparams else "tokenizer"] = tok
    if task == "classification":
        trainer_kwargs["compute_metrics"] = accuracy
    trainer = Trainer(**trainer_kwargs)

    t0 = time.time()
    result = trainer.train()
    metrics = dict(result.metrics)
    if has_eval:
        ev = trainer.evaluate()
        metrics.update(ev)
        if "eval_loss" in ev and task == "causal_lm":
            metrics["eval_perplexity"] = math.exp(min(ev["eval_loss"], 50))
    metrics["minutes"] = round((time.time() - t0) / 60, 1)

    # save
    final = os.path.join(out_dir, "final_model")
    if method == "lora":
        adapter = os.path.join(out_dir, "adapter")
        model.save_pretrained(adapter)
        tok.save_pretrained(adapter)
        if quant:
            model.save_pretrained(final)
            log("Saved the LoRA adapter in %s (base model: %s; Inference loads both)." % (final, model_path))
        else:
            merged = model.merge_and_unload()
            merged.save_pretrained(final)
            log("Saved the model with the LoRA adapter merged in %s, the adapter alone in %s." % (final, adapter))
    else:
        trainer.save_model(final)
        log("Saved the fine-tuned model in %s." % final)
    tok.save_pretrained(final)
    trainer.state.save_to_json(os.path.join(out_dir, "trainer_state.json"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    log("Metrics: %s" % ", ".join("%s %.4g" % (k, v) for k, v in sorted(metrics.items())
                                   if isinstance(v, (int, float))))
    if task == "classification":
        log("Done. The classifier is in %s; load it with the transformers pipeline \"text-classification\" (Run a model "
            "is for models that generate text)." % final)
    else:
        log("Done. Use the model: Inference > Model from > A folder > %s" % final)


if __name__ == "__main__":
    main()
