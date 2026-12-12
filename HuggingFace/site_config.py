"""Site settings and software checks of the HuggingFace environment.

Site file: site/<cluster>.json (written by configuration/generate_hf_site.py), e.g.
    {"venvs": [{"label": "...", "activate": ".../bin/activate", "python": "3.12.3",
                "modules": "GCCcore/13.3.0 Python/3.12.3", "packages": {"torch": "2.8.0+cu126", ...}}, ...],
     "hf_home": "$SCRATCH/.cache/huggingface",      optional: default cache folder of the jobs
     "hf_downloads": "$SCRATCH/huggingface",        optional: default folder of the Download workflow
     "login_download_gb": 5,                         optional: smaller downloads run on the login node (0: never)
     "xpu_types": ["pvc"],                           optional: accelerator values that are Intel GPUs
     "exclude_nodes": {"pvc": "node1,node2"},        optional: nodes to keep an accelerator's jobs off
     "ipu": {"host": "node", "setup": "source ...",  optional: Graphcore IPU node, reached over ssh (no batch system);
             "venv": "...", "cache": "...",          setup: shell line that loads the Poplar SDK; venv, cache: folders
                                                     per user ($USER), best on the node's own disk
             "max_ipus": 8, "max_hours": 4,          per run
             "access": "...",                        how users get access, shown when the node refuses them
             "tested_params": 4e8},                  a larger model gets a "not tested" warning
     "restricted_models": {                          optional: repos the site does not allow (warning only)
        "title": "...", "message": "...", "links": [{"label": "...", "url": "..."}],
        "orgs": {"Qwen": "Alibaba", ...},            Hub organisation -> developer named in the policy
        "name_keywords": {"qwen": "Alibaba", ...}},  word in the repo name (re-uploads, quantized copies)
     "root": "...", "generated": "2026-12-05"}
Python 3.6 compatible, standard library only (also used by the retrievers).
"""
import glob
import json
import os
import re
import shutil
import subprocess

ENV_DIR = os.path.dirname(os.path.abspath(__file__))

# Hugging Face packages the workflows use, as installed distribution names (lower case, "_" for "-")
HF_PACKAGES = ("torch", "transformers", "datasets", "accelerate", "peft", "bitsandbytes", "huggingface_hub",
               "safetensors", "wandb")
REQUIRED = {
    "inference": ("torch", "transformers"),   # accelerate only for several GPUs (utils._extras)
    "finetune": ("torch", "transformers", "datasets", "accelerate"),
    "download": (),   # hf_download.py needs only python3
}
OPTIONAL = {  # package -> what needs it
    "inference": {"datasets": "inference on a dataset"},
    "finetune": {"peft": "LoRA", "bitsandbytes": "4-bit LoRA"},
    "download": {},
}
WORKFLOWS = tuple(REQUIRED)

DEFAULT_DOWNLOADS = "$SCRATCH/huggingface"
# Inference downloads a Hub model inside the GPU job; above this size the form suggests Download first.
BIG_DOWNLOAD_GB = 20
# Download workflow, Run as: Automatic: below this size it runs on the login node, without a Slurm job.
LOGIN_DOWNLOAD_GB = 5
# When a model repo has *.safetensors, Inference skips its other weight formats (same weights, other formats).
OTHER_WEIGHTS = ("*.bin", "*.pth", "*.pt", "*.ckpt", "*.gguf", "*.onnx", "*.onnx_data", "*.msgpack", "*.h5",
                 "*.ot", "*.tflite", "*.mlmodel", "onnx/*", "openvino/*", "coreml/*", "original/*")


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


def downloads_root(site=None):
    """Default parent folder of downloads: the site's "hf_downloads", else $SCRATCH/huggingface."""
    return (load_site() if site is None else site).get("hf_downloads") or DEFAULT_DOWNLOADS


def login_download_gb(site=None):
    """Size limit (GB) of downloads on the login node: the site's "login_download_gb" (0: never), else the default."""
    try:
        return float((load_site() if site is None else site).get("login_download_gb", LOGIN_DOWNLOAD_GB))
    except (TypeError, ValueError):
        return LOGIN_DOWNLOAD_GB


HOST_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")


def login_host():
    """Login node for small downloads: DRONA_LOGIN_HOST (login_host in Drona's config.yml, written by its setup.sh);
    "" for none: every download is a Slurm job."""
    host = os.environ.get("DRONA_LOGIN_HOST", "").strip()
    return host if HOST_NAME.match(host) else ""


def default_folder(kind, repo_id, site=None):
    """Default download folder of a repo, e.g. $SCRATCH/huggingface/models/org/name."""
    return "%s/%ss/%s" % (downloads_root(site), kind, repo_id)


def skipped_weights(filenames):
    """ignore_patterns for an Inference download: the other weight formats when safetensors are there."""
    if not any(f.endswith(".safetensors") for f in filenames):
        return []
    import fnmatch
    return [p for p in OTHER_WEIGHTS if any(fnmatch.fnmatch(f, p) for f in filenames)]


def kept_size(files, ignore):
    """Bytes downloaded for [{"rfilename", "size"}] when the ignore patterns are skipped."""
    import fnmatch
    return sum(f.get("size") or 0 for f in files
               if not any(fnmatch.fnmatch(f.get("rfilename", ""), p) for p in ignore))


def _norm(name):
    return re.sub(r"[-_.]+", "_", name).lower()


def _site_packages_dirs(venv):
    """site-packages of the venv, plus those of its base Python when the venv includes them."""
    dirs = glob.glob(os.path.join(venv, "lib", "python*", "site-packages"))
    cfg = _pyvenv_cfg(venv)
    if cfg.get("include-system-site-packages", "").lower() == "true" and cfg.get("home"):
        base = os.path.dirname(cfg["home"].rstrip("/"))
        dirs += glob.glob(os.path.join(base, "lib", "python*", "site-packages"))
    return dirs


def packages(venv, names=HF_PACKAGES):
    """{package: version} of the given packages installed in a venv (from *.dist-info / *.egg-info)."""
    wanted = {_norm(n) for n in names}
    found = {}
    for sp in _site_packages_dirs(venv):
        for info in glob.glob(os.path.join(sp, "*.dist-info")) + glob.glob(os.path.join(sp, "*.egg-info")):
            base = os.path.basename(info).rsplit(".", 1)[0]
            m = re.match(r"(.+?)-(\d[^-]*)", base)
            if not m:
                continue
            name = _norm(m.group(1))
            if name in wanted and name not in found:
                found[name] = m.group(2)
    return found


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


def missing(found, workflow):
    """(required packages missing, {optional package: what needs it} missing) for a workflow."""
    req = [p for p in REQUIRED.get(workflow, ()) if p not in found]
    opt = {p: why for p, why in OPTIONAL.get(workflow, {}).items() if p not in found}
    return req, opt


def torch_device(version):
    """Device a torch build is for: +xpu -> xpu, +cpu -> cpu, +cuXXX or untagged (PyPI default) -> cuda."""
    tag = (version or "").partition("+")[2]
    if tag.startswith("xpu"):
        return "xpu"
    if tag == "cpu":
        return "cpu"
    return "cuda"


DEVICE_NAMES = {"cuda": "NVIDIA GPUs", "xpu": "Intel GPUs", "cpu": "CPU only"}


def fits_device(found, device):
    """Whether a venv's PyTorch suits the job's device (cpu: any build runs). Unknown or no torch: True (the package
    check names a missing torch)."""
    torch = (found or {}).get("torch")
    return device in ("", "cpu", "ipu") or not torch or torch_device(torch) == device


def software_options():
    """Environments for the Software field, in the order Automatic tries them: the site's shared venvs, then the
    user's and their groups' ModuLair venvs. [(value, label, {package: version} or None when unknown, shared)]."""
    options = [("site:" + v["activate"], v.get("label", v["activate"]), v.get("packages", {}), True)
               for v in load_site().get("venvs", [])]
    list_venvs = find_tool("list_venvs")
    if not list_venvs:
        return options
    try:
        out = subprocess.run([list_venvs, "-a"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=30).stdout
        data = json.loads(out or "{}")
    except (OSError, ValueError, subprocess.SubprocessError):
        return options
    named = [(env["name"], "My venv: " + env["name"]) for env in data.get("user", {}).get("environments", [])]
    for group, g in sorted(data.get("groups", {}).items()):
        named += [(env["name"], "Group %s venv: %s" % (group, env["name"])) for env in g.get("environments", [])]
    for name, label in named:
        folder = modulair_venv_dir(name)
        options.append(("modulair:" + name, label, packages(folder) if folder else None, False))
    return options


def software_name(value):
    """Short name of a Software value: the venv's folder name, or the ModuLair name."""
    kind, _, rest = (value or "").partition(":")
    if kind == "site":
        return os.path.basename(os.path.dirname(os.path.dirname(rest)))
    return rest or value


def automatic_software(needed, device, options=None):
    """(value, label) of the first environment with all needed packages and a PyTorch for the device, or None."""
    for value, label, found, _shared in (software_options() if options is None else options):
        if found is not None and all(p in found for p in needed) and fits_device(found, device):
            return value, label
    return None


def ipu_site(site=None):
    """The site's "ipu" settings with defaults, or {} when the cluster has no (usable) IPU node."""
    ipu = (load_site() if site is None else site).get("ipu") or {}
    if not HOST_NAME.match(str(ipu.get("host", ""))):
        return {}
    out = {"access": "Your account may have no access to the IPU nodes; ask your HPC support.", "setup": ":", "venv": "$HOME/hf_ipu_venv", "cache": "", "max_ipus": 8, "max_hours": 4,
           "tested_params": 0}
    out.update(ipu)
    return out


def ipu_model_types(hf_home):
    """Model types ("llama", "t5", ...) that the IPU software knows, as ipu-run.sh wrote them after installing it; empty
    set before the first IPU run."""
    try:
        with open(os.path.join(os.path.expandvars(hf_home), "ipu_model_types.txt")) as fh:
            return set(fh.read().split())
    except OSError:
        return set()


def gpu_device(gpu, site=None):
    """PyTorch device of an accelerator value: cpu (none or empty), ipu, xpu (the site's "xpu_types"), else cuda."""
    gpu = (gpu or "").strip().lower()
    if gpu in ("", "none"):
        return "cpu"
    if gpu == "ipu":
        return "ipu"
    site = load_site() if site is None else site
    return "xpu" if gpu in [t.lower() for t in site.get("xpu_types", [])] else "cuda"


def _pyvenv_cfg(venv):
    try:
        with open(os.path.join(venv, "pyvenv.cfg")) as fh:
            cfg = dict(line.split("=", 1) for line in fh if "=" in line)
    except OSError:
        return {}
    return {k.strip(): v.strip() for k, v in cfg.items()}


def python_modules(venv):
    """(python version, modules) from the venv's pyvenv.cfg "home", e.g. a home of
    .../Python/3.12.3-GCCcore-13.3.0/bin gives ('3.12.3', 'GCCcore/13.3.0 Python/3.12.3')."""
    cfg = _pyvenv_cfg(venv)
    version = cfg.get("version", cfg.get("version_info", ""))
    m = re.search(r"/Python/(\d+\.\d+\.\d+)-GCCcore-([\d.]+)/", cfg.get("home", "") + "/")
    if m:
        return m.group(1), "GCCcore/%s Python/%s" % (m.group(2), m.group(1))
    return version, ""


def restricted(repo_id, site=None):
    """(developer, how) when the site's policy names this repo's developer, else None.
    how is "org" (published by that developer) or "name" (the name suggests a model of that developer,
    e.g. a quantized re-upload)."""
    policy = (load_site() if site is None else site).get("restricted_models") or {}
    repo_id = (repo_id or "").strip()
    if not policy or not repo_id:
        return None
    org, _, name = repo_id.partition("/")
    orgs = {k.lower(): v for k, v in (policy.get("orgs") or {}).items()}
    if org.lower() in orgs:
        return orgs[org.lower()], "org"
    words = [w for w in re.split(r"[^a-z0-9]+", (name or org).lower()) if w]
    for key, developer in (policy.get("name_keywords") or {}).items():
        if any(w.startswith(key.lower()) for w in words):   # qwen matches Qwen2.5, deepseek DeepSeek-R1
            return developer, "name"
    return None

