"""AlphaFold-Batch: map.json functions.

Create: check the inputs, set the resources, and write one GPU job (jobscripts/alphafold-batch.job) that runs
run_batch.py. The driver runs make_inputs.py before it submits. Manage: submit the same job again to go on, or
remove the search results of finished predictions (clean_batch.py)."""
import json
import os
import re
import shlex
from datetime import date
from pathlib import Path

from drona_utils import drona_add_additional_file, drona_add_error, drona_add_mapping, drona_add_note, drona_add_warning
from drona_runtime_utils import cluster_max_cores, drona_cluster_name, retrieve_slurm_params

import clean_batch
import make_inputs
from run_batch import BUCKETS, prediction_cost

ENV_DIR = Path(__file__).resolve().parent
JOB_FILE = "alphafold-batch.job"
# Resources; a site file can set others ("cpus_per_gpu", "mem", "mem_next"). A search used 51-84 GB on ACES.
CPUS_PER_GPU = 16
MEM_FIRST_GPU, MEM_NEXT_GPU = 128, 64   # GB
DEFAULT_RECYCLES = 10
MAX_HOURS = 48
# Time, measured on an A30: a search 6-7 min, a prediction in the smallest size 17 s a seed, the first one in every
# size about 1 min more
SEARCH_MINUTES, PART, SECONDS_SMALLEST = 8, 200, 17
MODEL_FILES = ("af3.bin", "af3.bin.zst")
# About the largest input that fits in GPU memory (residues); larger ones run much slower or fail
GPU_LIMITS = {"h200": 7000, "h100": 5120, "a100": 5120, "a40": 3000, "a30": 1500, "a10": 1500, "rtx": 1500, "t4": 1000}


def _value(value):
    """Field value, or "" when the field is not set (None, "" or the unmapped "$name")."""
    value = "" if value is None else str(value).strip()
    return "" if value.startswith("$") else value


def _checked(value):
    return _value(value).lower() not in ("", "no", "false", "0")


def _number(value, default, label):
    value = _value(value)
    if not value:
        return default
    if not re.match(r"^[0-9]+$", value) or int(value) < 1:
        drona_add_error("%s must be a whole number of at least 1." % label)
        return default
    return int(value)


def retrieve_driver_contents(mode):
    mode = _value(mode)
    if mode not in ("create", "manage"):
        return 'echo "No workflow mode selected: choose Create or Manage." >&2\nexit 1\n'
    return (ENV_DIR / "drivers" / ("driver-%s.sh" % mode)).read_text()


# --------------------------------------------------------------------------- Create

def _site():
    """AlphaFast of this cluster: alphafast/<cluster>.json (configuration/README), or None."""
    try:
        with open(str(ENV_DIR / "alphafast" / ((drona_cluster_name() or "").lower() + ".json"))) as f:
            site = json.load(f)
    except (OSError, ValueError):
        return None
    return site if all(isinstance(site.get(k), str) and site[k] for k in ("sif", "db", "mmseqs_db")) else None


def _gb(value, default):
    """Memory of a site file ("240G") as a number."""
    found = re.match(r"^([0-9]+)G?$", str(value or "").strip().upper())
    return int(found.group(1)) if found else default


def _models(folder):
    """Folder with the AlphaFold 3 model parameters, checked."""
    folder = _value(folder).rstrip("/")
    if not folder:
        drona_add_error("Select the folder with your AlphaFold 3 model parameters (af3.bin).")
        return ""
    if os.path.basename(folder) in MODEL_FILES and os.path.isfile(folder):
        folder = os.path.dirname(folder)
    if not any(os.path.isfile(os.path.join(folder, f)) for f in MODEL_FILES):
        drona_add_error("No af3.bin or af3.bin.zst in %s." % folder)
    if re.search("[,:]", folder):
        drona_add_error("The folder name %s has a comma or colon, which the container cannot use." % folder)
    return folder


def _uploaded(path):
    """A file from the user's own computer: only its name is known until the workflow is submitted."""
    return bool(path) and "/" not in path


def _read_inputs(source, fasta, target, folder):
    """(make_inputs.py arguments, inputs or None when they cannot be checked or have problems)"""
    problems = []
    if source == "json":
        if not folder:
            drona_add_error("Select the folder with your AlphaFold 3 JSON files.")
            return None, None
        args, files = ["--json", folder], [folder]
    else:
        if not fasta:
            drona_add_error("Select the FASTA file with the protein or proteins to predict.")
            return None, None
        args, files = ["--fasta", fasta], [fasta]
        if target:
            args += ["--target", target]
            files.append(target)
    if any(_uploaded(f) for f in files):
        drona_add_note("The inputs are uploaded and checked when you submit; nothing is queued if there is a problem.")
        return args, None
    try:
        inputs = make_inputs.check(folder, problems) if source == "json" else \
            make_inputs.from_fasta(fasta, target, problems)[0]
    except OSError as e:
        drona_add_error("Cannot read %s: %s." % (e.filename, e.strerror))
        return args, None
    if problems:
        shown = "; ".join(problems[:5]) + ("; and %d more" % (len(problems) - 5) if len(problems) > 5 else "")
        drona_add_error("%d problem%s in the inputs: %s." % (len(problems), "" if len(problems) == 1 else "s", shown))
        return args, None
    return args, inputs


def _hours(inputs, gpus):
    """(expected hours, hours to ask for)"""
    seconds, sizes = 0, set()
    for data in inputs:
        residues = make_inputs.residues(data)
        seconds += SECONDS_SMALLEST * prediction_cost(residues, len(data.get("modelSeeds") or [1]))
        sizes.add(next((b for b in BUCKETS if residues <= b), residues))
    parts = -(-len(inputs) // (gpus * PART))
    expected = (seconds / gpus + 60 * len(sizes) + 60 * SEARCH_MINUTES * parts) / 3600.0
    return expected, min(MAX_HOURS, max(2, int(2 * expected) + 1))


def _text_hours(hours):
    return "%d minutes" % max(10, 10 * round(hours * 6)) if hours < 1.5 else "%.0f hours" % hours


def _describe(inputs, gpu):
    sizes = sorted(make_inputs.residues(d) for d in inputs)
    proteins = {e["sequence"] for d in inputs for kind, e in make_inputs.polymers(d) if kind == "protein"}
    drona_add_note("%d prediction%s, %s residues, %d different protein sequence%s to search."
                   % (len(inputs), "" if len(inputs) == 1 else "s",
                      str(sizes[0]) if sizes[0] == sizes[-1] else "%d to %d" % (sizes[0], sizes[-1]),
                      len(proteins), "" if len(proteins) == 1 else "s"))
    if any(kind == "rna" for d in inputs for kind, _ in make_inputs.polymers(d)):
        drona_add_warning("Some inputs have RNA. It is searched on the CPU, one sequence at a time, while the GPU waits: "
                          "this can take much longer than everything else. Ask for a longer run time.")
    limit = GPU_LIMITS.get(gpu)
    large = [s for s in sizes if limit and s > limit]
    if large:
        drona_add_warning("%d input%s larger than about %d residues, what fits in the memory of %s: much slower, or "
                          "failing. Choose a larger GPU if there is one."
                          % (len(large), " is" if len(large) == 1 else "s are", limit, gpu.upper()))


def retrieve_batch(mode, name, source, fasta, screen, target, folder, models, seeds, recycles, template_date, gpu, numgpu,
                   walltime, account, extra):
    """Create: the job file with its settings. Returns the driver's make_inputs.py command."""
    if _value(mode) != "create":
        return ""
    site = _site()
    if not site:
        drona_add_error("AlphaFast is not set up on this cluster. (Administrators: AlphaFold-Batch/configuration/README.)")
        site = {"sif": "", "db": "", "mmseqs_db": ""}
    source = "json" if _value(source) == "json" else "fasta"
    screen = source == "fasta" and _checked(screen)
    target = _value(target) if screen else ""
    if screen and not target:
        drona_add_error("Select the FASTA file of the target, or turn off Screen against a target.")
    seeds = _number(seeds, 1, "Seeds")
    gpus = _number(numgpu, 1, "Number of GPUs")
    gpu = _value(gpu).lower() or "any"

    args, inputs = _read_inputs(source, _value(fasta), target, _value(folder).rstrip("/"))
    walltime = _value(walltime)
    if inputs:
        inputs = [make_inputs.with_seeds(d, seeds) for d in inputs]
        _describe(inputs, gpu)
        if gpus > len(inputs):
            drona_add_warning("More GPUs than predictions: the job asks for %d." % len(inputs))
            gpus = len(inputs)
        expected, ask = _hours(inputs, gpus)
        drona_add_note("Expected run time: about %s on %d GPU%s (a rough guess from tests on an A30)%s."
                       % (_text_hours(expected), gpus, "" if gpus == 1 else "s",
                          "" if walltime else "; the job asks for %d hours" % ask))
        if expected > MAX_HOURS:
            drona_add_warning("This is more than one job can do. Use more GPUs, or continue the batch on the Manage page "
                              "when the job ends; finished predictions are kept.")
        walltime = walltime or "%02d:00" % ask

    mem = _gb(site.get("mem"), MEM_FIRST_GPU) + _gb(site.get("mem_next"), MEM_NEXT_GPU) * (gpus - 1)
    cpus = int(site.get("cpus_per_gpu") or CPUS_PER_GPU) * gpus
    cpus = min(cpus, cluster_max_cores() or cpus)
    extra = " ".join(filter(None, (site.get("slurm"), _value(extra))))   # the user's options last: they win
    retrieve_slurm_params("1", "1", str(cpus), "%dG" % mem, gpu, str(gpus), walltime or "04:00", _value(account),
                          extra)

    template_date = _value(template_date) or str(date.today())
    try:
        date(*[int(part) for part in template_date.split("-")])
    except (TypeError, ValueError):
        drona_add_error("Max template date must look like 2021-09-30.")
    drona_add_mapping("AFB_JOBNAME", re.sub(r"[^A-Za-z0-9_.-]", "_", _value(name)) or "alphafold-batch")
    # Pyxis (.sqfs image) needs srun, which can come from a module that the job inherits
    drona_add_mapping("AFB_MODULES", "# The modules stay loaded: srun starts the container (Pyxis)"
                      if site["sif"].endswith(".sqfs") else "module purge")
    drona_add_mapping("AFAST_SIF", site["sif"])
    drona_add_mapping("AFAST_DB", site["db"])
    drona_add_mapping("AFAST_MMSEQS_DB", site["mmseqs_db"])
    drona_add_mapping("AFB_MODELS", shlex.quote(_models(models)))
    drona_add_mapping("AFB_RECYCLES", str(_number(recycles, DEFAULT_RECYCLES, "Recycles")))
    drona_add_mapping("AFB_TEMPLATE_DATE", shlex.quote(template_date))
    drona_add_additional_file(str(ENV_DIR / "jobscripts" / JOB_FILE), JOB_FILE, preview_order=1)
    drona_add_additional_file(str(ENV_DIR / "run_batch.py"), "run_batch.py", preview_order=-1, name=".drona/run_batch.py")
    if not args:
        return 'echo "No inputs selected." >&2; exit 1'
    command = ["python3", str(ENV_DIR / "make_inputs.py")] + args + [
        "--seeds", str(seeds), "--out", "inputs", "--info", ".drona/batch.json"]
    return " ".join(shlex.quote(c) for c in command) + " || exit 1"


# --------------------------------------------------------------------------- Manage

def _job_dir(value):
    """drona_job_dir is a path, or an HTML link around it."""
    value = _value(value)
    found = re.search(r">(/[^<]+)<", value)
    return (found.group(1) if found else value).strip()


def retrieve_continue(mode, go_on, job_dir, status, gpu, walltime):
    """Manage: submit the job again for what is not finished, with another GPU type or run time if asked."""
    if _value(mode) != "manage" or not _checked(go_on):
        return ""
    folder = _job_dir(job_dir)
    job_file = os.path.join(folder, JOB_FILE)
    if _value(status) != "DONE":
        drona_add_error("Continue: the job of this batch is still waiting or running.")
        return ""
    try:
        with open(job_file) as f:
            text = f.read()
    except OSError:
        drona_add_error("Continue: %s is not there." % job_file)
        return ""
    gpu, walltime = _value(gpu).lower(), _value(walltime)
    gpu = "" if gpu == "keep" else gpu
    edits = []
    if walltime or gpu:
        gres = re.search(r"--gres=gpu:(?:([A-Za-z]\w*):)?(\d+)", text)
        cpus = re.search(r"^#SBATCH --cpus-per-task=(\d+)", text, re.M)
        mem = re.search(r"^#SBATCH --mem=(\d+G)", text, re.M)
        if not (gres and cpus and mem):
            drona_add_error("Continue: cannot read the resources in %s." % job_file)
            return ""
        new = {}

        def keep(key, value):
            new[key] = value
            return value
        retrieve_slurm_params("1", "1", cpus.group(1), mem.group(1), gpu or gres.group(1) or "any", gres.group(2),
                              walltime or "04:00", "", "", mapping_filter=keep)
        if walltime:
            edits.append("s|^#SBATCH --time=.*|#SBATCH --time=%s|" % new["TIME"])
        if gpu:
            edits.append("s|^#SBATCH .*--gres=gpu.*|%s|" % new["PARTITION"])
    lines = ['echo "==> Continuing the batch"', "cd %s || exit 1" % shlex.quote(folder)]
    if edits:
        lines.append("sed -i " + " ".join("-e " + shlex.quote(e) for e in edits) + " " + JOB_FILE)
    lines.append("$DRONA_RUNTIME_DIR/schedulers/slurm/drona_wf_driver_sbatch " + JOB_FILE)
    drona_add_note("The job is submitted again. Finished predictions and searches are kept; failed ones are tried again.")
    return "\n".join(lines)


def retrieve_cleanup(mode, enable, job_dir, status):
    """Manage: remove the search results of the finished predictions."""
    if _value(mode) != "manage" or not _checked(enable):
        return ""
    if _value(status) != "DONE":
        drona_add_error("Free up space: the job of this batch is still waiting or running.")
        return ""
    folder = _job_dir(job_dir)
    if not os.path.isabs(folder):
        drona_add_error("Free up space: select a workflow first.")
        return ""
    try:
        found = clean_batch.targets(folder)
    except OSError as e:
        drona_add_error("Free up space: cannot read %s: %s." % (e.filename, e.strerror))
        return ""
    if not found:
        drona_add_error("Free up space: there are no search results of finished predictions to remove.")
        return ""
    names = [os.path.basename(path) for path, _ in found]
    drona_add_warning("Free up space: Run removes %d file%s, %.1f MB (%s%s). This cannot be undone. Structures, scores and "
                      "downloads are kept."
                      % (len(found), "" if len(found) == 1 else "s", sum(size for _, size in found) / 1e6,
                         ", ".join(names[:5]), ", and %d more" % (len(names) - 5) if len(names) > 5 else ""))
    return 'echo "==> Removing search results"\npython3 %s %s' % (
        shlex.quote(str(ENV_DIR / "clean_batch.py")), shlex.quote(folder))
