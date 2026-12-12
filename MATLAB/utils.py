import grp
import json
import os
import re
import shlex
from pathlib import Path

from drona_utils import drona_add_additional_file, drona_add_error, drona_add_mapping, drona_add_warning
from drona_runtime_utils import cluster_max_cores, drona_cluster_name, retrieve_slurm_params

# Version list per cluster: module_versions/<cluster>.json, written by an admin with
# runtime_support/configuration/generate_module_versions.py Matlab (read by drona_module_versions.sh)
MODULE_VERSIONS_DIR = Path(__file__).resolve().parent / "module_versions"
MODULE_LIST = re.compile(r"^[A-Za-z0-9_.+-]+(/[A-Za-z0-9_.+-]+)*( +[A-Za-z0-9_.+-]+(/[A-Za-z0-9_.+-]+)*)*$")

# Optional: name of a Unix group whose members may use MATLAB (sites where MATLAB is restricted
# software). Non-members get a warning at Generate. Empty: no check (default).
ACCESS_GROUP = ""

# "any" GPU: run the cluster checks with a GPU type that has the same partition and the
# strictest limits on that cluster, then drop the type from --gres (see _any_gpu_filter)
ANY_GPU_PROXY = {"aces": "a30", "grace": "a40", "faster": "a30", "launch": "a30"}


def retrieve_cluster():
    # Drona's cluster name (config.yml cluster_name), lowercased
    return drona_cluster_name()


def retrieve_driver_contents(mode, cancel_jobs=""):
    """Create mode submits jobscripts/matlab-job.slurm with the shared sbatch driver, manage mode runs
    the cancel/delete actions. An unselected mode (None, "" or the unmapped "$name") gets the create driver."""
    base = Path(__file__).resolve().parent

    if mode == "manage":
        file_path = base / "drivers/driver-manage.sh"
    else:
        file_path = base / "drivers/driver-create.sh"
        drona_add_additional_file("jobscripts/matlab-job.slurm", "Job Script", preview_order=1)
        drona_add_additional_file("jobscripts/drona_matlab_wrapper.m", "MATLAB Wrapper", preview_order=2)

    with open(file_path, 'r') as file:
        return file.read()


def _any_gpu_filter(key, value):
    # --gres=gpu:<type>:<n> -> --gres=gpu:<n>
    if key == "PARTITION":
        return re.sub(r"--gres=gpu:[^:\s]+:", "--gres=gpu:", value)
    return value


def retrieve_matlab_slurm_params(workers, threads, memory, gpu, numgpu, walltime, account, extra):
    """Single-node MATLAB job: the client plus `workers` pool workers, each with `threads` threads.
    ntasks is workers+1, or workers when the pool alone fills the node (the client then shares a core).
    Adds MATLAB_WORKERS/MATLAB_THREADS for the job script; the shared cluster checks add the Slurm mappings."""
    if not allow_matlab():
        drona_add_warning("MATLAB is restricted software on this cluster and you are not on its access list. "
                          "Ask your cluster's support staff to be added.")

    w = int(workers) if str(workers).isdigit() else 0
    t = max(int(threads) if str(threads).isdigit() else 1, 1)

    # a local pool is single node, so cap before the cluster checks (they would add nodes instead)
    maxcores = cluster_max_cores()
    if maxcores:
        if t > maxcores:
            drona_add_warning(f"Threads reduced from {t} to {maxcores} (cores per node).")
            t = maxcores
        maxtasks = maxcores // t
        if w > maxtasks:
            drona_add_warning(f"Workers reduced from {w} to {maxtasks} to fit on a single node ({maxcores} cores, {t} threads each).")
            w = maxtasks
        tasks = min(w + 1, maxtasks)
    else:
        tasks = w + 1

    drona_add_mapping("MATLAB_WORKERS", str(w))
    drona_add_mapping("MATLAB_THREADS", str(t))

    mapping_filter = None
    if gpu == "any":
        gpu = ANY_GPU_PROXY.get(retrieve_cluster(), "any")
        mapping_filter = _any_gpu_filter

    return retrieve_slurm_params("1", str(tasks), str(t), memory, gpu, numgpu, walltime, account, extra,
                                 mapping_filter=mapping_filter)


def _cluster_versions():
    try:
        with open(MODULE_VERSIONS_DIR / (drona_cluster_name() + ".json")) as f:
            return [o["value"] for o in json.load(f) if o.get("value")]
    except (OSError, ValueError, TypeError, KeyError):
        return []


def retrieve_version(version=""):
    """The "module load" argument: the selected dropdown value, or the newest version of this
    cluster when none was selected. A bare release ("R2024b", stored by workflows made before
    the version list came from module_versions/) becomes "Matlab/R2024b"."""
    version = " ".join((version or "").split())
    if version.startswith("$"):
        version = ""
    if not version:
        versions = _cluster_versions()
        if not versions:
            drona_add_error("No MATLAB versions are configured for this cluster. Ask your cluster's support staff to run "
                            "runtime_support/configuration/generate_module_versions.py Matlab "
                            "with -o set to the MATLAB environment's module_versions directory.")
            return ""
        version = versions[0]
    if "/" not in version:
        version = "Matlab/" + version
    if not MODULE_LIST.match(version):
        drona_add_error(f"Invalid MATLAB version: {version!r}")
        return ""
    return version


def retrieve_main(mainscript=""):
    mainscript = (mainscript or "").strip()
    if not mainscript or mainscript.startswith("$"):
        drona_add_warning("No main MATLAB script selected. Select one, or edit the DRONA_MATLAB_MAIN line in the job script preview.")
        return ""
    return os.path.basename(mainscript)


def retrieve_matlabpath(mainscript, matlabroot):
    """MATLABPATH = directory of the main script plus the selected directories
    (the picker returns several as one colon-joined string)."""
    dirs = []
    if mainscript:
        dirs.append(os.path.dirname(mainscript))
    if matlabroot:
        dirs.extend(d for d in matlabroot.split(":") if d)
    dirs = [d for i, d in enumerate(dirs) if d and d not in dirs[:i]]
    if not dirs:
        return ""
    return "export MATLABPATH=" + shlex.quote(":".join(dirs)) + ":$MATLABPATH"


def allow_matlab():
    """True unless ACCESS_GROUP is set and the user is not in that group. A group that doesn't
    exist on this cluster counts as no restriction."""
    if not ACCESS_GROUP:
        return True
    try:
        group = grp.getgrnam(ACCESS_GROUP)
    except KeyError:
        return True
    return group.gr_gid in os.getgroups() or os.getenv("USER", "") in group.gr_mem
