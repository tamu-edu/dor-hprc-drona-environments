"""Options for the PyTorch software dropdown (see retrieve_torch_venvs.sh). Values:
site:<activate path> | modulair:<venv name> | venv:<path used before> | path   (resolved by utils.setup_torch_env).
The ones the user submitted jobs with come first, last used first, so the form (autoSelect "first") selects the last one."""
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from site_config import device_for, find_tool, load_site, modulair_venv_dir, remembered_venvs, torch_build   # noqa: E402

gpu = os.environ.get("GPU", "").strip().lower()
if gpu.startswith("$"):
    gpu = ""
site = load_site()
device = device_for(gpu, site)

options = []
venvs = site.get("venvs", [])
# matching builds first; CPU jobs can use any build (a GPU build runs on CPU too)
match = [v for v in venvs if v.get("device") == device or device == "cpu"]


def newest_first(v):
    """Releases before dev/nightly builds, then the highest torch version first."""
    base = v.get("torch", "").partition("+")[0]
    nums = tuple(int(x) for x in re.findall(r"\d+", base.split(".dev")[0])[:3])
    return (".dev" in base, tuple(-n for n in nums))


match.sort(key=newest_first)
for v in match:
    options.append({"value": "site:" + v["activate"], "label": v.get("label", v["activate"])})

SHORT = {"cuda": "NVIDIA", "xpu": "Intel GPU", "cpu": "CPU only"}
listed = {os.path.realpath(os.path.dirname(os.path.dirname(v["activate"]))) for v in venvs}


def add_venv(value, label, folder):
    """Add a venv with its torch build; not without torch, with a build for another device, or twice."""
    if not folder:   # location unknown: cannot check, Generate cannot either
        options.append({"value": value, "label": label})
        return
    version, built = torch_build(folder)
    real = os.path.realpath(folder)
    if not version or real in listed or (device != "cpu" and built != device):
        return
    listed.add(real)
    options.append({"value": value, "label": "%s (torch %s, %s)" % (label, version.partition("+")[0], SHORT[built])})


# ModuLair venvs (before the remembered paths, so one that was registered later is listed once)
list_venvs = find_tool("list_venvs")
if list_venvs:
    try:
        out = subprocess.run([list_venvs, "-a"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=30).stdout
        data = json.loads(out or "{}")
        for env in data.get("user", {}).get("environments", []):
            add_venv("modulair:" + env["name"], "My venv: " + env["name"], modulair_venv_dir(env["name"]))
        for group, g in sorted(data.get("groups", {}).items()):
            for env in g.get("environments", []):
                add_venv("modulair:" + env["name"], "Group %s venv: %s" % (group, env["name"]),
                         modulair_venv_dir(env["name"]))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass

# venvs used before through "Other: path"; the full path tells equal names apart
recent = remembered_venvs()
paths = [p for p in recent if not p.startswith(("site:", "modulair:"))
         and os.path.isfile(os.path.join(p, "bin", "activate"))]
names = [os.path.basename(p) for p in paths]
for p in paths:
    name = os.path.basename(p)
    add_venv("venv:" + p, "My venv: " + (p if names.count(name) > 1 else name), p)

# last used first (only those still listed for this accelerator), then the rest in the order above
rank = {(c if c.startswith(("site:", "modulair:")) else "venv:" + c): i for i, c in enumerate(recent)}
options.sort(key=lambda o: rank.get(o["value"], len(rank)))   # stable: the rest keep their order

options.append({"value": "path", "label": "Other: path to a virtual environment"})
print(json.dumps(options))
