#!/usr/bin/env python3
"""Write the PyTorch site file for this cluster (admin task): ../site/<cluster>.json.

The form's "PyTorch software" list shows the site's shared PyTorch virtual environments first (then the
user's own ModuLair venvs). This script finds them: every venv under --root that has torch installed,
with the device its torch build is for (+cuXXX -> NVIDIA "cuda", +xpu -> Intel GPU "xpu", +cpu ->
"cpu"; a build without a tag is the default CUDA build) and the modules that provide its Python
(from pyvenv.cfg "home", e.g. .../Python/3.12.3-GCCcore-13.3.0/bin -> GCCcore/13.3.0 Python/3.12.3).

    ./generate_pytorch_site.py --cluster aces --root /path/to/shared/virtualenvs --xpu-types pvc
    ./generate_pytorch_site.py --cluster aces -n          # print only (directories from the existing file)

    {"venvs": [{"label": "...", "device": "cuda", "torch": "2.8.0+cu126", "python": "3.12.3",
                "modules": "GCCcore/13.3.0 Python/3.12.3", "activate": ".../bin/activate"}, ...],
     "xpu_types": ["pvc"],            accelerator values (drona_gpu) that are Intel GPUs; others are NVIDIA
     "root": "...", "generated": "2026-12-05"}

Later runs need only --cluster: --root and --xpu-types are kept from the existing file. Hand edits:
labels may be changed and entries removed; a re-run rewrites the list (keeps "label" of known paths).
Cluster name: --cluster, else DRONA_CLUSTER (cluster_name in Drona's config.yml).
Python 3.6 compatible, standard library only.
"""
import argparse
import datetime
import glob
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.join(os.path.dirname(HERE), "site")
sys.path.insert(0, os.path.dirname(HERE))
from site_config import python_modules, torch_build  # noqa: E402


def fail(msg):
    sys.exit("error: " + msg)


def find_venvs(root, old_labels):
    out = []
    for cfg in sorted(glob.glob(os.path.join(root, "*", "pyvenv.cfg")) + glob.glob(os.path.join(root, "*", "*", "pyvenv.cfg"))):
        venv = os.path.dirname(cfg)
        version, device = torch_build(venv)
        if not version:
            continue
        py, modules = python_modules(venv)
        activate = os.path.join(venv, "bin", "activate")
        dev_label = {"cuda": "NVIDIA GPU", "xpu": "Intel GPU", "cpu": "CPU only"}[device]
        label = old_labels.get(activate) or "PyTorch %s (%s), Python %s: %s" % (
            version.partition("+")[0], dev_label, py or "?", os.path.basename(venv))
        out.append({"label": label, "device": device, "torch": version, "python": py,
                    "modules": modules, "activate": activate})
    return out


def main():
    ap = argparse.ArgumentParser(description="Write ../site/<cluster>.json (shared PyTorch venvs).")
    ap.add_argument("--cluster", help="cluster_name in Drona's config.yml (default: DRONA_CLUSTER)")
    ap.add_argument("--root", help="directory with the shared venvs (searched two levels deep)")
    ap.add_argument("--xpu-types", help="comma-separated accelerator values that are Intel GPUs (e.g. pvc)")
    ap.add_argument("-n", "--dry-run", action="store_true", help="print the result, write nothing")
    args = ap.parse_args()

    cluster = (args.cluster or os.environ.get("DRONA_CLUSTER", "")).strip().lower()
    if not cluster or not re.fullmatch(r"[\w.-]+", cluster):
        fail("give --cluster NAME (cluster_name in Drona's config.yml) or set DRONA_CLUSTER")
    path = os.path.join(SITE_DIR, cluster + ".json")
    old = {}
    if os.path.isfile(path):
        with open(path) as fh:
            old = json.load(fh)
    root = args.root or old.get("root")
    if not root:
        fail("first run on this cluster: give --root (the directory with the shared venvs)")
    if not os.path.isdir(root):
        fail("not a directory: " + root)
    xpu = [t.strip().lower() for t in args.xpu_types.split(",") if t.strip()] if args.xpu_types is not None \
        else old.get("xpu_types", [])
    old_labels = {v.get("activate"): v.get("label") for v in old.get("venvs", [])}

    data = {"venvs": find_venvs(os.path.realpath(root), old_labels), "xpu_types": xpu,
            "root": os.path.realpath(root), "generated": datetime.date.today().isoformat()}
    for key in ("exclude_nodes", "exclude_nodes_note"):   # hand-set keys are kept
        if key in old:
            data[key] = old[key]
    text = json.dumps(data, indent=2) + "\n"
    if not data["venvs"]:
        print("warning: no venv with torch found under " + root, file=sys.stderr)
    if args.dry_run:
        print("would write %s:\n%s" % (path, text))
        return
    os.makedirs(SITE_DIR, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=SITE_DIR, prefix="." + cluster + ".")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    print("wrote %s (%d venvs)" % (path, len(data["venvs"])))


if __name__ == "__main__":
    main()
