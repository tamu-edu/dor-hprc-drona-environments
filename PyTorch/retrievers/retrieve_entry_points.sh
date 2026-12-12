#!/bin/bash
# "Entry point" dropdown: the .py files in the project folder (two levels), likely training scripts first.
# Param: PROJECT.
cd "$(dirname "$0")" || exit 1
python3 - <<'PY'
import json, os, re
project = os.environ.get("PROJECT", "").strip()
if not project or project.startswith("$") or not os.path.isdir(project):
    print("[]"); raise SystemExit
skip = {".git", "__pycache__", ".venv", "venv", "env", ".ipynb_checkpoints", "data", "datasets", ".drona"}
found = []
for root, dirs, files in os.walk(project):
    depth = os.path.relpath(root, project).count(os.sep) + (0 if root == project else 1)
    dirs[:] = sorted(d for d in dirs if d not in skip and not d.startswith(".")) if depth < 2 else []
    found += [os.path.relpath(os.path.join(root, f), project) for f in sorted(files) if f.endswith(".py")]
    if len(found) > 400:
        break
def rank(p):
    name = os.path.basename(p)
    return (0 if re.match(r"(train|main|run|finetune|fine_tune|pretrain)\w*\.py$", name) else 1,
            p.count(os.sep), p)
print(json.dumps([{"value": p, "label": p} for p in sorted(found, key=rank)]))
PY
