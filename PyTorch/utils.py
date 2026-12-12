"""PyTorch environment: map.json functions.

Mode A, "My training script": the user's project folder and entry point run with torchrun, one launcher
per node (files/drona_torch_launch.sh) and one process per accelerator, on NVIDIA GPUs (cuda), Intel GPUs
(xpu, e.g. PVC) or CPU. At Generate the project is checked (torch_adapt.scan) and, for Intel GPUs and CPU,
CUDA-specific calls are rewritten in copies shown in the preview; at submit the driver copies the project
into <run>/code (files/drona_snapshot.py), keeping those adapted copies. The project itself is never changed.

Slurm checks, job cancel, workflow actions and monitoring come from runtime_support
(drona_runtime_utils) through map.json.
"""
import os
import re
import shlex
import subprocess
from pathlib import Path

from drona_utils import (drona_add_additional_file, drona_add_error, drona_add_mapping, drona_add_note,
                         drona_add_warning)

from site_config import device_for, load_site, modulair_venv_dir, python_modules, torch_build
import torch_adapt

ENV_DIR = Path(__file__).resolve().parent
HELPERS = [  # (file in files/, preview name); written to .drona/ in the run, not shown in the preview
    ("drona_torch.py", "drona_torch.py"),
    ("drona_torch_launch.sh", "Launcher"),
    ("drona_snapshot.py", "Code snapshot"),
    ("drona_remember_venv.py", "Remember environment"),
]
DEVICE_NAMES = {"cuda": "NVIDIA GPUs", "xpu": "Intel GPUs", "cpu": "CPU"}
CPUS_PER_ACCELERATOR = 8


def _unset(value):
    """True for an empty form value or its unreplaced $placeholder."""
    return value is None or str(value).strip() == "" or str(value).strip().startswith("$")


def _value(value, default=""):
    return default if _unset(value) else str(value).strip()


def _int(value, default):
    try:
        return int(_value(value, default))
    except ValueError:
        return default


def _checked(value):
    return not _unset(value) and str(value).strip().lower() not in ("no", "false", "0", "off")


# --------------------------------------------------------------------------- driver and job files

def retrieve_driver_contents(mode, cancel_jobs=""):
    if _unset(mode):
        return 'echo "No workflow mode selected: choose Create or Manage." >&2\nexit 1\n'
    if mode == "create":
        drona_add_additional_file("jobscripts/pytorch-job.slurm", "Job Script", preview_order=1)
        drona_add_additional_file("jobscripts/env.sh", "env.sh", preview_order=2)
        for name, preview in HELPERS:
            drona_add_additional_file(str(ENV_DIR / "files" / name), preview, preview_order=-1,
                                      name=".drona/" + name)
        return (ENV_DIR / "drivers" / "driver-create.sh").read_text()
    return (ENV_DIR / "drivers" / "driver-manage.sh").read_text()


# --------------------------------------------------------------------------- resources

def retrieve_torch_device(gpu):
    """DRONA_DEVICE for the job script: cuda, xpu or cpu."""
    return device_for(_value(gpu))


def retrieve_torch_slurm_params(mode, nodes, gpu, numgpu, cpus, mem, walltime, account, extra):
    """One Slurm task per node (the launcher), all of the node's CPUs for it; the cluster profile checks
    the request and adds TIME/MEM/NODES/CPUS/PARTITION/EXTRA."""
    from drona_runtime_utils import retrieve_slurm_params

    if mode != "create":
        return ""
    gpu = _value(gpu, "none")
    nodenum = max(_int(nodes, 1), 1)
    per_node = max(_int(numgpu, 1), 1) if gpu != "none" else 0
    default_cpus = CPUS_PER_ACCELERATOR * max(per_node, 1)
    cpunum = max(_int(cpus, default_cpus), 1)
    if _unset(cpus):
        drona_add_note("CPUs per node not set: the job gets %d (%d per accelerator), for the training "
                       "processes and their DataLoader workers." % (cpunum, CPUS_PER_ACCELERATOR)
                       if per_node else
                       "CPUs per node not set: the job gets %d." % cpunum)
    if per_node and cpunum < 2 * per_node:
        drona_add_warning("%d CPUs for %d accelerators per node leaves little for data loading; "
                          "the GPUs may wait for data." % (cpunum, per_node))
    extra = _value(extra)
    # Site setting: nodes to keep this accelerator's jobs off (site/<cluster>.json "exclude_nodes",
    # e.g. {"pvc": "ac024,ac068"}), unless the user already set --exclude or --nodelist / -w
    exclude = load_site().get("exclude_nodes", {}).get(gpu.lower(), "")
    if exclude and not re.search(r"(--exclude|--nodelist|-w\b|-x\b)", extra):
        extra = ("%s --exclude=%s" % (extra, exclude)).strip()
        drona_add_note("This cluster keeps %s jobs off nodes %s (a known problem with PyTorch there; "
                       "set by the site). Your own --exclude or --nodelist under Extra Slurm options "
                       "replaces it." % (gpu.upper(), exclude))
    return retrieve_slurm_params(str(nodenum), str(nodenum), str(cpunum), _value(mem), gpu,
                                 str(per_node or ""), _value(walltime), _value(account), extra)


# --------------------------------------------------------------------------- software

def _check_build(where, version, built_for, device):
    if not version:
        drona_add_error("%s has no PyTorch installed. Pick another environment, or install torch in it "
                        "(for Intel GPUs the xpu build)." % where)
    elif built_for == "cpu" and device != "cpu":
        drona_add_warning("%s has the CPU-only build of PyTorch (%s): the job will not use the %s."
                          % (where, version, DEVICE_NAMES[device]))
    elif built_for != "cpu" and device != "cpu" and built_for != device:
        drona_add_error("%s has PyTorch %s, built for %s, but the job runs on %s. Pick an environment "
                        "with %s build." % (where, version, DEVICE_NAMES[built_for], DEVICE_NAMES[device],
                                           "a CUDA" if device == "cuda" else "an xpu"))


def _remember(choice):
    """At submit, the driver records the choice: the PyTorch software list shows it first (and selects it) next time."""
    drona_add_mapping("REMEMBER_VENV", "python3 .drona/drona_remember_venv.py " + shlex.quote(choice))


def setup_torch_env(mode, venv, venv_path, gpu):
    """Lines of env.sh that load the selected PyTorch software; checks the torch build against the device."""
    if mode != "create":
        return ""
    drona_add_mapping("REMEMBER_VENV", "")
    device = device_for(_value(gpu))
    venv = _value(venv)
    if not venv:
        drona_add_error("Pick the PyTorch software (a virtual environment with torch).")
        return "# no PyTorch software selected"

    if venv.startswith("site:"):
        activate = venv[len("site:"):]
        entry = next((v for v in load_site().get("venvs", []) if v.get("activate") == activate), None)
        venv_dir = os.path.dirname(os.path.dirname(activate))
        if not os.path.isfile(activate):
            drona_add_error("The shared environment %s no longer exists; pick another one." % venv_dir)
        version, built = torch_build(venv_dir)
        _check_build("The shared environment %s" % os.path.basename(venv_dir), version, built, device)
        _remember(venv)
        modules = (entry or {}).get("modules") or python_modules(venv_dir)[1]
        lines = ["# shared PyTorch environment" + (": torch " + version if version else "")]
        if modules:
            lines.append("module load " + modules)
        lines.append("source " + shlex.quote(activate))
        return "\n".join(lines)

    if venv.startswith("modulair:"):
        name = venv[len("modulair:"):]
        venv_dir = modulair_venv_dir(name)
        if venv_dir:
            version, built = torch_build(venv_dir)
            _check_build("Your environment %s" % name, version, built, device)
        _remember(venv)
        return "# your ModuLair virtual environment (loads its Python modules)\nsource activate_venv " + shlex.quote(name)

    # path to a venv: one used before (venv:<path>) or typed/browsed now
    known = venv.startswith("venv:")
    path = (venv[len("venv:"):] if known else _value(venv_path)).rstrip("/")
    if path.endswith("/bin/activate"):
        path = path[: -len("/bin/activate")]
    if not path:
        drona_add_error("Enter the path of the virtual environment.")
        return "# no virtual environment path"
    if not os.path.isfile(os.path.join(path, "bin", "activate")):
        drona_add_error("%s is not a virtual environment (no bin/activate)." % path)
        return "source " + shlex.quote(path + "/bin/activate")
    version, built = torch_build(path)
    _check_build("The environment %s" % path, version, built, device)
    if version:
        _remember(path)
    modules = python_modules(path)[1]
    lines = ["# virtual environment " + path]
    if modules:
        lines.append("module load " + modules)
    else:
        drona_add_note("Could not tell which Python module %s was made with; env.sh loads none. "
                       "Add a module load line to env.sh in the preview if it needs one." % path)
    lines.append("source " + shlex.quote(path + "/bin/activate"))
    return "\n".join(lines)


# --------------------------------------------------------------------------- code

def prepare_torch_code(mode, project, entry, args, adapt, gpu, numgpu, nodes):
    """Checks the project, adds the adapted files and code_changes.diff to the preview and sets the
    ENTRY / ARGS / SNAPSHOT / NPROC_LINE mappings."""
    if mode != "create":
        return ""
    project = _value(project).rstrip("/")
    entry = _value(entry)
    device = device_for(_value(gpu))
    nodenum = max(_int(nodes, 1), 1)
    per_node = max(_int(numgpu, 1), 1) if device != "cpu" else 1
    nproc_total = nodenum * per_node

    drona_add_mapping("ARGS", _value(args))
    drona_add_mapping("NPROC_LINE", "")
    if not project:
        drona_add_error("Pick your project folder (the folder with your training code).")
        drona_add_mapping("SNAPSHOT", "")
        drona_add_mapping("ENTRY", "train.py")
        return ""
    if not os.path.isdir(project):
        drona_add_error("Cannot find the project folder %s." % project)
    if entry.startswith(project + "/"):
        entry = entry[len(project) + 1:]
    if not entry:
        drona_add_error("Pick the entry point: the Python file in your project that starts the training.")
        entry = "train.py"
    elif not os.path.isfile(os.path.join(project, entry)):
        drona_add_error("Cannot find %s in %s." % (entry, project))
    drona_add_mapping("ENTRY", shlex.quote(entry))
    drona_add_mapping("SNAPSHOT", "python3 .drona/drona_snapshot.py %s code || exit 1" % shlex.quote(project))
    if not os.path.isdir(project):
        return ""

    result = torch_adapt.scan(project, entry, device, nproc_total, _checked(adapt))
    multi_node_error = nproc_total > 1 and nodenum > 1 and not result["distributed"]
    for level, text in result["hints"]:
        if multi_node_error and text.startswith("The code has no distributed training"):
            continue   # the error below says it
        (drona_add_warning if level == "warning" else drona_add_note)(text)

    if nproc_total > 1 and not result["distributed"]:
        if multi_node_error:
            drona_add_error("More than one node needs distributed training code (DDP or FSDP); otherwise "
                            "every node runs the same training. Use one node, or add DDP.")
        drona_add_mapping("NPROC_LINE", "export DRONA_NPROC=1   # no distributed code found: one process per node")

    changed = result["changed"]
    if changed:
        for rel in sorted(changed):
            drona_add_additional_file(content=changed[rel][1], name="code/" + rel,
                                      preview_name="%s (adapted)" % rel, preview_order=4)
        drona_add_additional_file(content=torch_adapt.unified_diff(changed), name="code_changes.diff",
                                  preview_name="Code changes", preview_order=3)
        n = sum(result["counts"].values())
        names = ", ".join(sorted(changed)[:5]) + (", ..." if len(changed) > 5 else "")
        drona_add_note("Adapted %d CUDA-specific call%s in %d file%s (%s) for %s. Review them in the Code "
                       "changes tab: the run uses the adapted copies, your project folder is not changed. "
                       "Untick \"Adapt my code\" to run the code unchanged."
                       % (n, "" if n == 1 else "s", len(changed), "" if len(changed) == 1 else "s", names,
                          DEVICE_NAMES[device]))
    return ""
