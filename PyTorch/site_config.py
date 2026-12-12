"""Site settings of the PyTorch environment: site/<cluster>.json (see configuration/generate_pytorch_site.py)."""
import glob
import json
import os
import re
import shutil
import subprocess

ENV_DIR = os.path.dirname(os.path.abspath(__file__))


def find_tool(name):
    """Path of a cluster command, or None. The Drona app does not always have the PATH of a login shell: then the one of
    /etc/profile decides."""
    path = shutil.which(name)
    if path:
        return path
    try:
        out = subprocess.run(["bash", "-c", 'source /etc/profile >/dev/null 2>&1; type -P "$0"', name], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, universal_newlines=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def cluster_name():
    return os.environ.get("DRONA_CLUSTER", "").strip().lower()


def load_site():
    """The site file of this cluster as a dict ({} when there is none)."""
    name = cluster_name()
    path = os.path.join(ENV_DIR, "site", name + ".json")
    if not name or not os.path.isfile(path):
        return {}
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def device_for(gpu, site=None):
    """torch device type for an accelerator value: cpu (none/empty), xpu (listed in xpu_types), else cuda."""
    gpu = (gpu or "").strip().lower()
    if gpu in ("", "none") or gpu.startswith("$"):
        return "cpu"
    site = load_site() if site is None else site
    return "xpu" if gpu in [t.lower() for t in site.get("xpu_types", [])] else "cuda"


def torch_build(venv):
    """(torch version, device) of a venv: +xpu -> xpu, +cpu -> cpu, +cuXXX or untagged (the PyPI default
    build) -> cuda; (None, None) when torch is not installed."""
    for info in glob.glob(os.path.join(venv, "lib", "python*", "site-packages", "torch-*.dist-info")):
        version = os.path.basename(info)[len("torch-"):-len(".dist-info")]
        tag = version.partition("+")[2]
        if tag.startswith("xpu"):
            return version, "xpu"
        if tag == "cpu":
            return version, "cpu"
        return version, "cuda"
    return None, None


def python_modules(venv):
    """(python version, modules) from the venv's pyvenv.cfg "home", e.g. a home of
    .../Python/3.12.3-GCCcore-13.3.0/bin gives ('3.12.3', 'GCCcore/13.3.0 Python/3.12.3')."""
    try:
        with open(os.path.join(venv, "pyvenv.cfg")) as fh:
            cfg = dict(line.split("=", 1) for line in fh if "=" in line)
    except OSError:
        return "", ""
    cfg = {k.strip(): v.strip() for k, v in cfg.items()}
    version = cfg.get("version", cfg.get("version_info", ""))
    m = re.search(r"/Python/(\d+\.\d+\.\d+)-GCCcore-([\d.]+)/", cfg.get("home", "") + "/")
    if m:
        return m.group(1), "GCCcore/%s Python/%s" % (m.group(2), m.group(1))
    return version, ""


def modulair_venv_dir(name):
    """Directory of a ModuLair venv (user or group), from its activation commands; None if not found."""
    activate = find_tool("activate_venv")
    if not activate:
        return None
    tool = os.path.join(os.path.dirname(os.path.realpath(activate)), "json_to_command")
    try:
        out = subprocess.run([tool, name], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"^source\s+(\S+)/bin/activate\s*$", out, re.M)
    return m.group(1) if m else None


def remembered_venvs():
    """PyTorch software the user submitted jobs with, last used first (files/drona_remember_venv.py): a venv path
    (chosen through "Other: path"), site:<activate path> or modulair:<venv name>."""
    try:
        with open(os.path.join(os.path.expanduser("~"), ".drona", "pytorch", "venvs.json")) as fh:
            return [p for p in json.load(fh)["venvs"] if isinstance(p, str)]
    except (OSError, ValueError, KeyError, TypeError):
        return []
