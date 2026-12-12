"""Scan a PyTorch project and adapt CUDA-specific calls so the code runs on the selected device.

Used by utils.prepare_torch_code at Generate. Nothing in the project is changed: the adapted copies go
into the preview (code/<path>) and are written into the run's code snapshot at submit.

Scope (decided 2026-12-05): no real CUDA code (.cu kernels, compiled extensions). What is adapted are
device-specific PyTorch calls, mapped to drona_torch (files/drona_torch.py), which picks cuda, xpu or cpu
at run time. On NVIDIA GPUs nothing needs changing, so adapt() is only called for Intel GPUs and CPU.
Python 3.6+, standard library only.
"""
import ast
import difflib
import os
import re

SKIP_DIRS = {".git", ".hg", ".svn", "__pycache__", ".ipynb_checkpoints", ".mypy_cache", ".pytest_cache",
             ".tox", ".venv", "venv", "env", ".env", ".idea", ".vscode", "node_modules", ".drona",
             "data", "datasets", "dataset", "checkpoints", "ckpt", "outputs", "output", "runs", "logs",
             "wandb", "mlruns", "lightning_logs", "results", "cache", ".cache"}
MAX_FILES = 300
MAX_BYTES = 1 * 2**20

DEV = "drona_torch.device()"
DTYPE = "drona_torch.device_type()"

# (label, pattern, replacement); applied in this order to code lines (comments left alone)
RULES = [
    ("torch.cuda.amp → torch.amp", re.compile(r"\btorch\.cuda\.amp\.(autocast|GradScaler)\(\s*\)"),
     r"torch.amp.\1(" + DTYPE + ")"),
    ("torch.cuda.amp → torch.amp", re.compile(r"\btorch\.cuda\.amp\.(autocast|GradScaler)\("),
     r"torch.amp.\1(" + DTYPE + ", "),
    ("torch.device('cuda…') → drona_torch.device()",
     re.compile(r"\btorch\.device\(\s*f?([\"'])cuda(?::[^\"']*)?\1(?:\s*%\s*[\w.]+)?\s*\)"), DEV),
    ("torch.cuda.is_available() → drona_torch.accelerator_available()",
     re.compile(r"\btorch\.cuda\.is_available\(\)"), "drona_torch.accelerator_available()"),
    ("torch.cuda.device_count() → drona_torch.device_count()",
     re.compile(r"\btorch\.cuda\.device_count\(\)"), "drona_torch.device_count()"),
    ("torch.cuda.set_device/synchronize → drona_torch",
     re.compile(r"\btorch\.cuda\.(set_device|synchronize)\("), r"drona_torch.\1("),
    ("other torch.cuda.* calls → drona_torch.acc().*",
     re.compile(r"\btorch\.cuda\.(empty_cache|manual_seed_all|manual_seed|max_memory_allocated|memory_allocated|"
                r"reset_peak_memory_stats|max_memory_reserved|memory_reserved|get_device_name|"
                r"get_device_properties|current_device|memory_summary|Event|Stream|stream|current_stream)\b"),
     r"drona_torch.acc().\1"),
    (".cuda() → .to(drona_torch.device())",
     re.compile(r"\.cuda\(\s*non_blocking\s*=\s*([\w.]+)\s*\)"), r".to(" + DEV + r", non_blocking=\1)"),
    (".cuda() → .to(drona_torch.device())", re.compile(r"\.cuda\([^()]*\)"), ".to(" + DEV + ")"),
    ("device_type='cuda' → drona_torch.device_type()",
     re.compile(r"\bdevice_type\s*=\s*([\"'])cuda\1"), "device_type=" + DTYPE),
    ("'cuda:N' → drona_torch.device()",
     re.compile(r"(?<![\w])f?([\"'])cuda:[^\"']*\1(?:\s*%\s*[\w.]+)?"), "str(" + DEV + ")"),
    ("'cuda' → drona_torch.device_type()", re.compile(r"([\"'])cuda\1"), DTYPE),
    ("'nccl' → drona_torch.dist_backend()", re.compile(r"([\"'])nccl\1"), "drona_torch.dist_backend()"),
]

DIST_MARKERS = re.compile(r"init_process_group|DistributedDataParallel|FullyShardedDataParallel|\bfully_shard\b|"
                          r"\bAccelerator\(|deepspeed\.initialize|drona_torch\.setup\(")
CUDA_ONLY_PACKAGES = ("apex", "flash_attn", "bitsandbytes", "xformers", "deepspeed", "cupy", "pycuda",
                      "tensorrt", "nvidia.dali")


def _code_part(line):
    """(code, comment) of a line: splits at a # that is not inside a string (simple scanner)."""
    quote = None
    i = 0
    while i < len(line):
        c = line[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "#":
            return line[:i], line[i:]
        i += 1
    return line, ""


def _import_line_index(lines, text):
    """Where `import drona_torch` goes: after the module docstring and `from __future__` imports."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is not None and tree.body:
        pos = 0
        for node in tree.body:
            # a string expression (ast.Str has .s before 3.8, ast.Constant has .value)
            value = getattr(node, "value", None) if isinstance(node, ast.Expr) else None
            is_doc = isinstance(getattr(value, "value", getattr(value, "s", None)), str)
            future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
            if is_doc or future:
                pos = getattr(node, "end_lineno", None) or _end_line(lines, node.lineno)
                continue
            break
        return pos
    # no parse: after shebang/encoding lines
    pos = 0
    while pos < len(lines) and lines[pos].startswith("#"):
        pos += 1
    return pos


def _end_line(lines, start):
    """End line (1-based) of a statement starting at `start` (Python < 3.8 has no end_lineno)."""
    first = lines[start - 1]
    for q in ('"""', "'''"):
        if q in first:
            if first.count(q) >= 2:
                return start
            for j in range(start, len(lines)):
                if q in lines[j]:
                    return j + 1
    return start


def adapt_source(text):
    """(new text, {rule label: count}) for one file; text unchanged when nothing applies."""
    lines = text.splitlines(True)
    counts = {}
    out = []
    in_triple = None
    for line in lines:
        stripped = line.lstrip()
        # leave docstrings / multi-line strings alone (simple tracking of triple quotes)
        if in_triple:
            out.append(line)
            if stripped.count(in_triple) % 2 == 1 or line.count(in_triple) % 2 == 1:
                in_triple = None
            continue
        for q in ('"""', "'''"):
            if line.count(q) % 2 == 1:
                in_triple = q
                break
        if in_triple or stripped.startswith("#"):
            out.append(line)
            continue
        code, comment = _code_part(line)
        for label, pattern, repl in RULES:
            code, n = pattern.subn(repl, code)
            if n:
                counts[label] = counts.get(label, 0) + n
        out.append(code + comment)
    if not counts:
        return text, counts
    new_lines = out
    if not re.search(r"^\s*import drona_torch\b", "".join(new_lines), re.M):
        idx = _import_line_index(new_lines, "".join(new_lines))
        new_lines = new_lines[:idx] + ["import drona_torch  # added by Drona: device-neutral helpers\n"] + new_lines[idx:]
    return "".join(new_lines), counts


def project_files(project):
    """Relative paths of the project's .py files (skipping caches, venvs and data folders), at most MAX_FILES."""
    found = []
    for root, dirs, files in os.walk(project):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and d.lower() not in SKIP_DIRS
                         and not os.path.islink(os.path.join(root, d)))
        for f in sorted(files):
            if f.endswith(".py"):
                found.append(os.path.relpath(os.path.join(root, f), project))
                if len(found) >= MAX_FILES:
                    return found, True
    return found, False


def read(path):
    try:
        if os.path.getsize(path) > MAX_BYTES:
            return None
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError):
        return None


def scan(project, entry, device, nproc_total, adapt):
    """Scan the project. Returns dict:
      changed:  {relpath: (old, new)}   files adapted for the device (only when adapt and device != cuda)
      counts:   {rule label: n}         summed over files
      hints:    [(level, text)]         warnings/notes for the user
      distributed: bool                 the code starts a process group / uses DDP-like wrappers
    """
    files, capped = project_files(project)
    result = {"changed": {}, "counts": {}, "hints": [], "distributed": False}
    texts = {}
    for rel in files:
        t = read(os.path.join(project, rel))
        if t is not None:
            texts[rel] = t
    alltext = "\n".join(texts.values())
    hints = result["hints"]
    if capped:
        hints.append(("note", "The project has more than %d Python files; only the first %d were checked."
                      % (MAX_FILES, MAX_FILES)))

    result["distributed"] = bool(DIST_MARKERS.search(alltext))
    uses_cuda = bool(re.search(r"\.cuda\(|torch\.cuda\.|[\"']cuda|[\"']nccl[\"']", alltext))

    if device != "cuda" and uses_cuda:
        if adapt:
            for rel, text in texts.items():
                new, counts = adapt_source(text)
                if new != text:
                    result["changed"][rel] = (text, new)
                    for k, v in counts.items():
                        result["counts"][k] = result["counts"].get(k, 0) + v
        else:
            hints.append(("warning", "The code uses CUDA-specific calls (.cuda(), torch.cuda.*, 'cuda', 'nccl') "
                          "and \"Adapt my code\" is off: on %s these calls fail. Turn it on, or make the code "
                          "device-neutral (see drona_torch.py in the run)." % ("Intel GPUs" if device == "xpu" else "CPU")))

    # from torch.cuda.amp import ... : names used later without device type; not rewritten
    if device != "cuda" and re.search(r"from\s+torch\.cuda\.amp\s+import", alltext):
        hints.append(("warning", "`from torch.cuda.amp import ...` is CUDA-only and is not changed automatically: "
                      "use `torch.amp.autocast(drona_torch.device_type())` and `torch.amp.GradScaler(...)` instead."))
    if device == "xpu":
        bad = sorted({p for p in CUDA_ONLY_PACKAGES
                      if re.search(r"^\s*(import|from)\s+%s\b" % re.escape(p), alltext, re.M)})
        if bad:
            hints.append(("warning", "The code imports CUDA-only package(s) %s, which do not run on Intel GPUs. "
                          "Pick an NVIDIA GPU, or remove them." % ", ".join(bad)))
    if re.search(r"^\s*(import|from)\s+(lightning|pytorch_lightning)\b", alltext, re.M):
        hints.append(("warning" if device == "xpu" else "note",
                      "The code uses PyTorch Lightning%s. Its own launcher may conflict with torchrun; the "
                      "PyTorch-Lightning environment is made for Lightning code."
                      % (", which has no Intel GPU support" if device == "xpu" else "")))

    if nproc_total > 1:
        if not result["distributed"]:
            hints.append(("warning", "The code has no distributed training (no init_process_group, "
                          "DistributedDataParallel or FSDP), so more accelerators do not make it faster: "
                          "the job starts one process, which uses one accelerator. For more, add DDP "
                          "(drona_torch.setup() starts the process group) and run again."))
        elif "DistributedDataParallel" in alltext and "DistributedSampler" not in alltext:
            hints.append(("warning", "DistributedDataParallel without a DistributedSampler: every process "
                          "trains on the full dataset instead of its share. Pass "
                          "sampler=DistributedSampler(dataset) to the DataLoader (and call "
                          "sampler.set_epoch(epoch) each epoch)."))
    if "torch.save" not in alltext and "save_checkpoint" not in alltext:
        hints.append(("note", "No checkpoint saving found (torch.save): when the job reaches its run time "
                      "limit, the training so far is lost."))
    if re.search(r"num_workers\s*=\s*0\b", alltext):
        hints.append(("note", "A DataLoader uses num_workers=0: data loading then runs in the training "
                      "process and can keep the accelerator waiting. Try a few workers (e.g. 4)."))
    if entry and entry in texts and "__main__" not in texts[entry] and not re.search(r"^\S", texts[entry], re.M):
        hints.append(("note", "%s has no top-level code or `if __name__ == \"__main__\":` block; "
                      "check that it is the script that starts the training." % entry))
    return result


def unified_diff(changed):
    parts = []
    for rel in sorted(changed):
        old, new = changed[rel]
        parts.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                          "project/" + rel, "run/code/" + rel))
    return "".join(parts)
