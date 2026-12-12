#!/usr/bin/env python3
"""Write the HuggingFace site file for this cluster (admin task): ../site/<cluster>.json.

The form's "Software" list shows the site's shared virtual environments with Hugging Face libraries first
(then the user's own ModuLair venvs). This script finds them: every venv under --root with transformers
or huggingface_hub installed; those whose torch is built for Intel GPUs (+xpu) only when the site file has
"xpu_types" (see --xpu-types). For each it records the versions of the Hugging Face packages
(torch, transformers, datasets, accelerate, peft, ...) and the modules that provide its Python (from
pyvenv.cfg "home", e.g. .../Python/3.12.3-GCCcore-13.3.0/bin -> GCCcore/13.3.0 Python/3.12.3).

    ./generate_hf_site.py --cluster aces --root /path/to/shared/virtualenvs
    ./generate_hf_site.py --cluster aces --hf-home '$SCRATCH/.cache/huggingface'
    ./generate_hf_site.py --cluster aces --xpu-types pvc      # accelerator values that are Intel GPUs
    ./generate_hf_site.py --cluster aces -n          # print only (root from the existing file)

    {"venvs": [{"label": "...", "activate": ".../bin/activate", "python": "3.12.3",
                "modules": "GCCcore/13.3.0 Python/3.12.3", "packages": {"torch": "2.8.0+cu126", ...}}, ...],
     "hf_home": "...",        optional: the jobs' default cache folder (default $SCRATCH/.cache/huggingface)
     "root": "...", "generated": "2026-12-05"}

Later runs need only --cluster: --root, --hf-home and --xpu-types are kept from the existing file ('--hf-home default'
removes it). Hand edits: labels may be changed and entries removed; a re-run rewrites the list (keeps
"label" of known paths). Cluster name: --cluster, else DRONA_CLUSTER (cluster_name in Drona's config.yml).
Python 3.6 compatible, standard library only.
"""
import argparse
import datetime
import glob
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.join(os.path.dirname(HERE), "site")
sys.path.insert(0, os.path.dirname(HERE))
from site_config import packages, python_modules, torch_device  # noqa: E402


def fail(msg):
    sys.exit("error: " + msg)


def find_venvs(root, old_labels, xpu):
    out = []
    cfgs = glob.glob(os.path.join(root, "*", "pyvenv.cfg")) + glob.glob(os.path.join(root, "*", "*", "pyvenv.cfg"))
    for cfg in sorted(cfgs):
        venv = os.path.dirname(cfg)
        found = packages(venv)
        if "transformers" not in found and "huggingface_hub" not in found:
            continue
        if not xpu and "torch" in found and torch_device(found["torch"]) == "xpu":
            continue
        py, modules = python_modules(venv)
        activate = os.path.join(venv, "bin", "activate")
        main = ", ".join("%s %s" % (p, found[p].partition("+")[0]) for p in ("transformers", "torch") if p in found)
        label = old_labels.get(activate) or "%s, Python %s: %s" % (main or "huggingface_hub", py or "?",
                                                                  os.path.basename(venv))
        out.append({"label": label, "activate": activate, "python": py, "modules": modules,
                    "packages": found})
    return out


def main():
    ap = argparse.ArgumentParser(description="Write ../site/<cluster>.json (shared Hugging Face venvs).")
    ap.add_argument("--cluster", default=os.environ.get("DRONA_CLUSTER", ""))
    ap.add_argument("--root", help="folder with the shared virtual environments (searched 2 levels deep)")
    ap.add_argument("--hf-home", help="default cache folder of the jobs ('default' removes the setting)")
    ap.add_argument("--xpu-types", help="accelerator values that are Intel GPUs, comma-separated ('' for none)")
    ap.add_argument("-n", "--dry-run", action="store_true", help="print the result, do not write it")
    args = ap.parse_args()
    cluster = args.cluster.strip().lower()
    if not cluster:
        fail("no cluster name: give --cluster or set DRONA_CLUSTER")
    path = os.path.join(SITE_DIR, cluster + ".json")
    old = {}
    if os.path.isfile(path):
        with open(path) as fh:
            old = json.load(fh)
    root = args.root or old.get("root")
    if not root:
        fail("give --root (no existing %s to take it from)" % path)
    if not os.path.isdir(root):
        fail("%s is not a folder" % root)
    labels = {v["activate"]: v["label"] for v in old.get("venvs", []) if "activate" in v and "label" in v}
    xpu = (old.get("xpu_types", []) if args.xpu_types is None
           else [t.strip().lower() for t in args.xpu_types.split(",") if t.strip()])
    site = {"venvs": find_venvs(root, labels, xpu)}
    # settings written by hand (hf_downloads, restricted_models, ...) are kept
    site.update({k: v for k, v in old.items() if k not in ("venvs", "hf_home", "xpu_types", "root", "generated")})
    if xpu:
        site["xpu_types"] = xpu
    hf_home = old.get("hf_home") if args.hf_home is None else (None if args.hf_home == "default" else args.hf_home)
    if hf_home:
        site["hf_home"] = hf_home
    site["root"] = root
    site["generated"] = datetime.date.today().isoformat()
    text = json.dumps(site, indent=2) + "\n"
    if args.dry_run:
        sys.stdout.write(text)
        return
    os.makedirs(SITE_DIR, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=SITE_DIR, suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
    print("wrote %s: %d environments" % (path, len(site["venvs"])))


if __name__ == "__main__":
    main()
