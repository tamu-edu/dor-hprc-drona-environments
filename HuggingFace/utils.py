"""HuggingFace environment: map.json functions.

The form has its own pages instead of Create/Manage (field drona_create_manage_mode, the name Drona's core knows):
download, finetune, inference, and manage for My runs. Inference has "How to run" (hf_how): once, session (the job
keeps the model loaded) or loaded (prompts for a running session, no new job). One job file (jobscripts/hf-job.slurm)
with the software in env.sh; the workflow's command comes from retrieve_hf_run.

Slurm checks, job cancel, workflow actions and CPU/GPU monitoring come from runtime_support
(drona_runtime_utils) through map.json.
"""
import json
import os
import re
import shlex
from pathlib import Path

from drona_utils import drona_add_additional_file, drona_add_error, drona_add_note, drona_add_warning

from site_config import (BIG_DOWNLOAD_GB, WORKFLOWS, default_folder, gpu_device, ipu_model_types, ipu_site, load_site,
                         login_download_gb, login_host, missing, modulair_venv_dir, packages, python_modules, torch_device,
                         DEVICE_NAMES, automatic_software, fits_device, software_name, software_options)

ENV_DIR = Path(__file__).resolve().parent
CPUS_PER_GPU = 8
CPUS_DOWNLOAD = 4
IDLE_MINUTES = 15  # inference session: the job ends after this long without a run
DEFAULT_HF_HOME = "$SCRATCH/.cache/huggingface"
DOWNLOAD_MEMORY = "8G"
DOWNLOAD_GB_PER_HOUR = 100   # careful guess, for the run time of a download job
DOWNLOAD_MAX_HOURS = 24
PIP_NAMES = {"huggingface_hub": "huggingface_hub"}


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


def _workflow(value):
    workflow = _value(value)
    return workflow if workflow in WORKFLOWS else ""


def _new_job(mode, how=""):
    """The workflow of a run that starts something new (download, finetune, inference); "" for My runs and for prompts
    to a loaded model."""
    workflow = _workflow(mode)
    return "" if workflow == "inference" and _value(how) == "loaded" else workflow


def _gpu(workflow, gpu):
    """Accelerator of the job: none for a download (the field is hidden then), else the form value."""
    return "none" if _workflow(workflow) == "download" else _value(gpu, "none")


def _on_ipu(workflow, gpu):
    """The run goes to an IPU node over ssh instead of to Slurm."""
    return _gpu(workflow, gpu) == "ipu"


# --------------------------------------------------------------------------- driver and job files

def retrieve_driver_contents(mode, how="", run_as="", repo_type="", model_id="", dataset_id="", revision="",
                             patterns="", gpu=""):
    if _value(mode) == "manage":
        return (ENV_DIR / "drivers" / "driver-manage.sh").read_text()
    if not _workflow(mode):
        return 'echo "Choose what to do at the top of the form." >&2\nexit 1\n'
    if not _new_job(mode, how):
        return (ENV_DIR / "drivers" / "driver-session.sh").read_text()
    if _on_ipu(mode, gpu):
        drona_add_additional_file("jobscripts/ipu-run.sh", "ipu-run.sh", preview_order=1)
        return (ENV_DIR / "drivers" / "driver-ipu.sh").read_text()
    login, message, level = _on_login_node(mode, run_as, repo_type, model_id, dataset_id, revision, patterns)
    if message:
        (drona_add_warning if level == "warning" else drona_add_note)(message)
    drona_add_additional_file("jobscripts/hf-job.slurm", "Job Script", preview_order=1)
    drona_add_additional_file("jobscripts/env.sh", "env.sh", preview_order=2)
    return (ENV_DIR / "drivers" / ("driver-download.sh" if login else "driver-create.sh")).read_text()


def retrieve_hf_download_run(mode, *fields):
    """Job command of the Download workflow ("" for the others): hf_download.py with a config.json."""
    return _download_run(*fields) if _workflow(mode) == "download" else ""


def retrieve_hf_inference_run(mode, how, *fields):
    """Job command of the Inference workflow ("" for the others), see _inference_run."""
    return _inference_run(_value(how, "once") == "session", *fields) if _new_job(mode, how) == "inference" else ""


def retrieve_hf_finetune_run(mode, *fields):
    """Job command of the Fine-tuning workflow ("" for the others), see _finetune_run."""
    return _finetune_run(*fields) if _workflow(mode) == "finetune" else ""


# --------------------------------------------------------------------------- download

REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*(/[\w.-]+)?$")


def _expand(path):
    return os.path.expanduser(os.path.expandvars(path))


def _policy_warning(repo):
    """Warning (not an error) when the site's policy names the repo's developer; see site file restricted_models."""
    from site_config import restricted
    site = load_site()
    hit = restricted(repo, site)
    if hit:
        developer, how = hit
        policy = site["restricted_models"]
        drona_add_warning("%s: %s %s. %s" % (
            policy.get("title", "Not allowed on this cluster"), repo,
            "is published by " + developer if how == "org" else "looks like a model by %s (or a copy of one)" % developer,
            policy.get("message", "")))


def _download_size(kind, repo, revision, allow):
    """Bytes a download fetches (all files, or those matching the patterns); 0 when the Hub does not tell."""
    import fnmatch
    import sys
    sys.path.insert(0, str(ENV_DIR / "retrievers"))
    try:
        from hf_hub import repo_info
        files = repo_info(kind, repo, revision).get("siblings") or []
    except Exception:   # noqa: BLE001  private repo, network, JSON: size unknown
        return 0
    allow = [p + "*" if p.endswith("/") else p for p in allow]   # like huggingface_hub
    files = [f for f in files if not allow or any(fnmatch.fnmatch(f.get("rfilename", ""), p) for p in allow)]
    if any(f.get("size") is None for f in files):
        return 0
    return sum(f["size"] for f in files)


def _download_walltime(size):
    """Run time (HH:MM) of a download job: 1 hour, plus 1 per DOWNLOAD_GB_PER_HOUR; 4 hours when the size is unknown."""
    hours = 1 + int(size / (DOWNLOAD_GB_PER_HOUR * 1024.0 ** 3)) if size else 4
    return "%02d:00" % min(hours, DOWNLOAD_MAX_HOURS)


def _patterns(patterns):
    return [p for p in re.split(r"[\s,]+", _value(patterns)) if p]


def retrieve_hf_login_host():
    """Login node for driver-download.sh."""
    return login_host()


def _on_login_node(workflow, run_as, repo_type, model_id, dataset_id, revision, patterns):
    """(True when the download runs on the login node, message for the preview, "note" or "warning").
    Run as: auto (by size), login or slurm. Without a login node (DRONA_LOGIN_HOST) every download is a Slurm job."""
    run_as = _value(run_as, "auto")
    if _workflow(workflow) != "download" or run_as == "slurm":
        return False, "", ""
    host, limit = login_host(), login_download_gb()
    if not host or limit <= 0:
        return False, ("No login node is set up for downloads on this cluster, so it runs as a Slurm job."
                       if run_as == "login" else ""), "warning"
    kind = "dataset" if _value(repo_type) == "dataset" else "model"
    repo = _value(dataset_id if kind == "dataset" else model_id)
    if not REPO_ID.match(repo):
        return False, "", ""   # _download_run reports the error
    size = _download_size(kind, repo, _value(revision), _patterns(patterns))
    small = 0 < size < limit * 1024 ** 3
    shown = _gb(size) if size else "size unknown"
    if small:
        return True, ("The download (%s) runs on login node %s, without a Slurm job. If that node cannot be reached, "
                      "a Slurm job is submitted." % (shown, host)), "note"
    if run_as == "login":
        return True, ("The download (%s) runs on login node %s, which everyone shares. From %g GB, Slurm job is the "
                      "better choice." % (shown, host, limit)), "warning"
    return False, "The download (%s) runs as a Slurm job%s." % (
        shown, "; the login node is for less than %g GB" % limit if size else ""), "note"


def _in_home(path):
    """True when the folder is really in the home directory (links followed: ~/x can be on scratch)."""
    home = os.path.realpath(os.path.expanduser("~"))
    return os.path.realpath(path).startswith(home.rstrip("/") + "/") or os.path.realpath(path) == home


def _other_repos(folder, kind, repo):
    """Repos other than this one that were downloaded into the folder, e.g. ["model org/name"]."""
    real = os.path.realpath(folder)
    return ["%s %s" % (k, i["repo_id"]) for k in ("model", "dataset") for i in _records(k)
            if i.get("path") and i.get("repo_id") and os.path.realpath(i["path"]) == real
            and (k, i["repo_id"].lower()) != (kind, repo.lower())]


def _download_run(repo_type, model_id, dataset_id, revision, patterns, download_dir, force=""):
    kind = "dataset" if _value(repo_type) == "dataset" else "model"
    repo = _value(dataset_id if kind == "dataset" else model_id)
    force = _value(force) == "yes"
    if not repo:
        drona_add_error("Pick the %s to download: search the Hub by name, or type its id (org/name)." % kind)
        return "# no %s selected" % kind
    if not REPO_ID.match(repo):
        drona_add_error("%s is not a Hub id; it looks like org/name, e.g. HuggingFaceTB/SmolLM2-360M-Instruct." % repo)
        return "# invalid repo id"
    _policy_warning(repo)
    revision = _value(revision)
    allow = _patterns(patterns)
    folder = _value(download_dir).rstrip("/")
    if not folder:
        folder = default_folder(kind, repo)
        drona_add_note("The %s goes to %s (no folder chosen)." % (kind, folder))
    real = _expand(folder)
    if _in_home(real):
        drona_add_warning("%s is in your home directory, which is small: the download can fill its quota. Choose a "
                          "folder on scratch, or leave Download folder empty for %s."
                          % (folder, default_folder(kind, repo)))
    others = _other_repos(real, kind, repo)
    if os.path.isdir(real) and os.listdir(real) and others:
        drona_add_warning("%s already has another download (%s). The files of %s would be mixed with it, and files "
                          "with the same name replaced. Choose another folder, or leave Download folder empty for %s."
                          % (folder, ", ".join(others), repo, default_folder(kind, repo)))
    elif force and os.path.isdir(real) and os.listdir(real):
        drona_add_note("All files are downloaded again into %s. An old file stays until its new copy is complete." % folder)
    elif os.path.isdir(real) and os.listdir(real):
        drona_add_note("%s is not empty: the download resumes there and only fetches missing or changed files."
                       % folder)
    elif os.path.exists(real) and not os.path.isdir(real):
        drona_add_error("%s exists and is not a folder." % folder)
    if allow:
        drona_add_note("Only files matching %s are downloaded." % " ".join(allow))
    config = {"repo_type": kind, "repo_id": repo, "revision": revision or "main", "local_dir": folder,
              "allow_patterns": allow}
    if force:
        config["force"] = True
    drona_add_additional_file(content=json.dumps(config, indent=2) + "\n", name="config.json",
                              preview_name="config.json", preview_order=3)
    drona_add_additional_file(str(ENV_DIR / "files" / "hf_download.py"), "hf_download.py", preview_order=4)
    return "python3 hf_download.py config.json"   # one command: driver-download.sh pipes it into a log


# --------------------------------------------------------------------------- inference

GENERATIVE = ("ForCausalLM", "LMHeadModel", "ForConditionalGeneration", "ForSeq2SeqLM")


def _float(value, default):
    try:
        return float(_value(value, default))
    except ValueError:
        return default


def _records(kind):
    path = os.path.join(os.path.expanduser("~"), ".drona", "huggingface", kind + "s.json")
    try:
        with open(path) as fh:
            return [i for i in json.load(fh).get("downloads", []) if isinstance(i, dict)]
    except (OSError, ValueError, AttributeError):
        return []


def _recorded(kind, repo=None, path=None):
    """The newest record of a download with this repo id or folder whose folder still has files, else None."""
    for item in sorted(_records(kind), key=lambda i: i.get("date", ""), reverse=True):
        folder = item.get("path", "")
        if (repo and item.get("repo_id") != repo) or (path and folder.rstrip("/") != path.rstrip("/")):
            continue
        if os.path.isdir(folder) and os.listdir(folder):
            return item
    return None


def _model_size(folder):
    """Bytes of the weight files in a model folder."""
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.endswith((".safetensors", ".bin", ".pt", ".pth")):
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    return total


def _check_model_folder(folder, what, purpose="inference"):
    """Errors/warnings for a local model folder; returns its weight size in bytes."""
    real = _expand(folder)
    if not os.path.isdir(real):
        drona_add_error("%s %s does not exist." % (what, folder))
        return 0
    if (os.path.isfile(os.path.join(real, "adapter_config.json"))
            and not os.path.isfile(os.path.join(real, "config.json"))):
        if purpose != "inference":
            drona_add_error("%s is a LoRA adapter alone (from a 4-bit LoRA run). Fine-tune its base model, or "
                            "a folder with a full model." % folder)
            return 0
        try:
            with open(os.path.join(real, "adapter_config.json")) as fh:
                base = json.load(fh).get("base_model_name_or_path", "")
        except (OSError, ValueError):
            base = ""
        if base and base.startswith("/") and not os.path.isdir(base):
            drona_add_error("%s is a LoRA adapter on %s, which no longer exists." % (folder, base))
        else:
            drona_add_note("%s is a LoRA adapter; the job loads it on its base model %s (needs peft)." % (folder, base))
        return _model_size(base) if base.startswith("/") else 0
    try:
        with open(os.path.join(real, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        drona_add_error("%s %s has no config.json, so it is not a Hugging Face model folder (pick the folder "
                        "that save_pretrained or the download wrote)." % (what, folder))
        return 0
    arch = cfg.get("architectures") or []
    if (purpose == "inference" and arch and not cfg.get("is_encoder_decoder")
            and not any(a.endswith(GENERATIVE) for a in arch)):
        drona_add_warning("%s is a %s model, which does not generate text; inference here works with "
                          "text-generation models (GPT-style or T5-style)." % (folder, ", ".join(arch)))
    return _model_size(real)


def _hub_download_plan(repo):
    """(ignore patterns, bytes to download, gated without login, error message, parameters) of a Hub model."""
    import sys
    sys.path.insert(0, str(ENV_DIR / "retrievers"))
    try:
        import urllib.error
        from hf_hub import repo_info, token_present
        from site_config import kept_size, skipped_weights
        info = repo_info("model", repo)
    except urllib.error.HTTPError as exc:
        return [], 0, False, "the Hub answered %s" % exc.code, 0
    except Exception as exc:   # noqa: BLE001  network, JSON: the job can still try
        return [], 0, False, str(exc), 0
    files = info.get("siblings") or []
    ignore = skipped_weights([f.get("rfilename", "") for f in files])
    gated = bool(info.get("gated")) and not token_present()
    params = int((info.get("safetensors") or {}).get("total") or 0)
    return ignore, kept_size(files, ignore), gated, "", params


def _gb(n):
    return "%.1f GB" % (n / 1024.0 ** 3) if n >= 1024 ** 3 else "%.0f MB" % (n / 1024.0 ** 2)


def _resolve_model(source, local_model, hub_model, model_folder, purpose):
    """The model of an inference or fine-tuning run: (folder for the job, weight bytes, parameters or 0,
    download config or None, message on failure). A Hub model not downloaded yet gets a download config: the job
    downloads it into the default folder first."""
    source = _value(source, "downloads")
    params = 0
    if source == "hub":
        repo = _value(hub_model)
        if not repo:
            return None, 0, 0, None, "Pick the model: search the Hub by name, or type its id (org/name)."
        if not REPO_ID.match(repo):
            return None, 0, 0, None, ("%s is not a Hub id; it looks like org/name, e.g. "
                                      "HuggingFaceTB/SmolLM2-360M-Instruct." % repo)
        _policy_warning(repo)
        done = _recorded("model", repo=repo)
        if done:
            model = done["path"]
            size = _check_model_folder(model, "The download of " + repo, purpose)
            drona_add_note("%s is already downloaded: the job uses %s." % (repo, model))
            return model, size, params, None, ""
        model = default_folder("model", repo)
        ignore, size, gated, problem, params = _hub_download_plan(repo)
        if problem:
            drona_add_warning("Could not look up %s on the Hub (%s); the job tries to download it anyway."
                              % (repo, problem))
        if gated:
            drona_add_warning("%s is gated: accept its terms on the Hub page and log in once on the cluster "
                              "with  hf auth login  before you run, or the download fails." % repo)
        if size > BIG_DOWNLOAD_GB * 1024 ** 3:
            drona_add_warning("The job first downloads %s (%s) on the GPU node, which takes a while and uses "
                              "GPU time. Run the Download workflow first (a small CPU job), then pick the "
                              "model under Your downloads." % (repo, _gb(size)))
        else:
            drona_add_note("The job first downloads %s%s into %s; later runs find it under Your downloads."
                           % (repo, " (%s)" % _gb(size) if size else "", model))
        return model, size, params, {"repo_type": "model", "repo_id": repo, "revision": "main",
                                     "local_dir": model, "allow_patterns": [], "ignore_patterns": ignore}, ""
    if source == "folder":
        model = _value(model_folder).rstrip("/")
        if not model:
            return None, 0, 0, None, "Pick the model folder."
        return model, _check_model_folder(model, "The model folder", purpose), params, None, ""
    model = _value(local_model)
    if not model:
        return None, 0, 0, None, ("Pick one of your downloaded models, or choose \"Search the Hub\" to "
                                  "download one.")
    size = _check_model_folder(model, "The downloaded model", purpose)
    record = _recorded("model", path=model)
    if record:
        _policy_warning(record.get("repo_id", ""))
    return model, size, params, None, ""


def _add_download(download):
    """Files and job lines that download a Hub model before the run."""
    drona_add_additional_file(content=json.dumps(download, indent=2) + "\n", name="download.json",
                              preview_name="download.json", preview_order=5)
    drona_add_additional_file(str(ENV_DIR / "files" / "hf_download.py"), "hf_download.py", preview_order=6)
    return ["# Download %s first (settings in download.json); later runs reuse it from your downloads"
            % download["repo_id"], "python3 hf_download.py download.json &&"]


def _typed_prompts(prompts, name):
    """The non-empty lines of a prompts field (a prompt may start with "$", so no _unset here)."""
    typed = "" if prompts is None or str(prompts).strip() == "$" + name else str(prompts)
    return [line.strip() for line in typed.splitlines() if line.strip()]


def _generation(max_new_tokens, decoding, temperature, top_p, top_k):
    greedy = _value(decoding, "sample") == "greedy"
    generation = {"max_new_tokens": max(_int(max_new_tokens, 256), 1), "do_sample": not greedy}
    if not greedy:
        generation.update({"temperature": _float(temperature, 0.7), "top_p": _float(top_p, 0.9),
                           "top_k": max(_int(top_k, 50), 0)})
        if generation["temperature"] <= 0:
            drona_add_error("Temperature must be above 0 for sampling; choose Greedy decoding for deterministic "
                            "answers.")
    return generation


def _inference_run(session, source="", local_model="", hub_model="", model_folder="", input_source="", prompts="",
                   local_dataset="", hub_dataset="", split="", column="", max_samples="", max_new_tokens="",
                   decoding="", temperature="", top_p="", top_k="", batch_size="", dtype="", chat="",
                   system_prompt="", seed="", gpu="", numgpu="", idle_minutes=""):
    model, size, params, download, problem = _resolve_model(source, local_model, hub_model, model_folder,
                                                             "inference")
    if problem:
        drona_add_error(problem)
        return "# " + problem.split(":")[0].split(";")[0]
    lines = []

    gpu = _value(gpu, "none")
    if gpu == "none" and size > 4 * 1024 ** 3:
        drona_add_warning("The model has %s of weights; on CPU only, generation is very slow. Pick a GPU." % _gb(size))

    # input
    input_source = _value(input_source, "text")
    if input_source == "text":
        texts = _typed_prompts(prompts, "hf_prompts")
        if not texts:
            drona_add_error("Type at least one prompt (one per line).")
        spec = {"type": "text", "prompts": texts}
    else:
        if input_source == "hub":
            dataset = _value(hub_dataset)
            if dataset and not REPO_ID.match(dataset):
                drona_add_error("%s is not a Hub dataset id (org/name)." % dataset)
        else:
            dataset = _value(local_dataset)
            if dataset and not os.path.isdir(_expand(dataset)):
                drona_add_error("The downloaded dataset %s no longer exists." % dataset)
        if not dataset:
            drona_add_error("Pick the dataset.")
        spec = {"type": "dataset", "dataset": dataset, "split": _value(split), "column": _value(column),
                "max_samples": max(_int(max_samples, 20), 0)}
        if spec["max_samples"] == 0:
            drona_add_note("Samples 0: the model answers every sample of the split, which can take long.")

    generation = _generation(max_new_tokens, decoding, temperature, top_p, top_k)
    dtype = _value(dtype, "auto")
    if dtype not in ("auto", "bfloat16", "float16", "float32"):
        dtype = "auto"
    if gpu == "none" and dtype in ("float16", "bfloat16"):
        drona_add_note("%s on CPU is slow or unsupported for some models; Automatic uses float32 on CPU." % dtype)
    chat = _value(chat, "auto")
    config = {"model": model, "input": spec, "chat": chat if chat in ("auto", "yes", "no") else "auto",
              "system_prompt": _value(system_prompt) if chat != "no" else "", "generation": generation,
              "batch_size": max(_int(batch_size, 4), 1), "dtype": dtype, "seed": _int(seed, 42),
              "device": gpu_device(gpu), "output_dir": "results"}
    if gpu == "ipu":
        _check_ipu(session, model, size, params, download, dtype, generation["max_new_tokens"])
        config["max_ipus"] = ipu_site().get("max_ipus", 8)
        drona_add_additional_file(str(ENV_DIR / "files" / "hf_ipu.py"), "hf_ipu.py", preview_order=7)
        drona_add_additional_file(str(ENV_DIR / "files" / "hf_ipu_run.py"), "hf_ipu_run.py", preview_order=8)
    elif session:
        idle = _int(idle_minutes, IDLE_MINUTES)
        if idle < 1:
            drona_add_error("The idle limit must be at least 1 minute.")
        config["session"] = {"idle_minutes": idle}
        drona_add_note("The model stays loaded after the first run: send more prompts with Run a model > Use a "
                       "loaded model. The job "
                       "ends after %d min without a run, or at its run time." % idle)
        if idle > 60:
            drona_add_warning("Idle limit %d min: the job keeps its resources%s, and is charged for them, while "
                              "it waits." % (idle, "" if gpu == "none" else " (GPU included)"))
    drona_add_additional_file(content=json.dumps(config, indent=2, ensure_ascii=False) + "\n", name="config.json",
                              preview_name="config.json", preview_order=3)
    drona_add_additional_file(str(ENV_DIR / "files" / "hf_infer.py"), "hf_infer.py", preview_order=4)
    if download:
        lines += _add_download(download)
    lines += ["# Generate text (settings in config.json), then wait for more prompts (Use a loaded model); "
              "results in results/run-001, run-002, ..." if session else
              "# Generate text (settings in config.json); results in results/results.json and results.txt",
              "python hf_infer.py config.json"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- IPU

IPU_MB = 450            # MB_PER_IPU of files/hf_ipu.py
IPU_LONG = 512          # tokens: longer answers get a warning


def retrieve_hf_ipu(what):
    """A site setting for ipu-run.sh and driver-ipu.sh ("" on a cluster without IPUs)."""
    return str(ipu_site().get(what, ""))


def retrieve_hf_ipu_hours(mode, gpu, walltime):
    """Time limit (hours) of an IPU run from the run time field; at most the site's max_hours."""
    if not _on_ipu(mode, gpu):
        return ""
    most = float(ipu_site().get("max_hours", 4))
    given = _value(walltime)
    if not given:
        drona_add_note("Run time not set: the run stops after 1 hour at the latest.")
        return "%g" % min(1.0, most)
    m = re.match(r"^(?:(\d+)-)?(\d+):(\d+)(?::\d+)?$", given)
    hours = (int(m.group(1) or 0) * 24 + int(m.group(2)) + int(m.group(3)) / 60.0) if m else 0
    if hours <= 0:
        drona_add_error("Run time %s: use hours:minutes, e.g. 01:00." % given)
    if hours > most:
        drona_add_error("An IPU run can take at most %g hours here, because everyone shares the IPUs." % most)
    return "%.4g" % hours


def retrieve_hf_ipu_stop(mode, stop, job_dir):
    """My runs: line that stops an IPU run ("" otherwise). hf_ipu_run.py looks for the file."""
    job_dir = _value(job_dir)
    if _value(mode) != "manage" or _unset(stop) or not os.path.isfile(os.path.join(job_dir, "ipu", "state.json")):
        return ""
    drona_add_note("The run on the IPU node stops within half a minute; answers it already wrote are kept.")
    flag = shlex.quote(os.path.join(job_dir, "ipu", "stop"))
    # Through the node: it can see a file made elsewhere a minute late
    return ("ssh -n -o BatchMode=yes -o ConnectTimeout=10 %s %s || touch %s\necho 'Stopping the IPU run.'"
            % (shlex.quote(ipu_site().get("host", "")), shlex.quote("touch " + flag), flag))


def _check_ipu(session, model, size, params, download, dtype, new_tokens):
    """Errors and warnings for a model on IPU, from its own config.json: no list of models."""
    site = ipu_site()
    if not site:
        drona_add_error("This cluster has no IPU node set up. Pick another accelerator.")
        return
    if session:
        drona_add_error("A model session is not available on IPU; choose Run once, or a GPU.")
    if dtype not in ("auto", "float16"):
        drona_add_note("On IPU the model always runs in 16 bits (float16).")
    folder, cfg = _expand(model), {}
    if os.path.isfile(os.path.join(folder, "adapter_config.json")) and not os.path.isfile(os.path.join(folder, "config.json")):
        drona_add_error("A LoRA adapter alone (from a 4-bit LoRA run) cannot run on IPU; choose a GPU.")
        return
    if download:
        drona_add_error("%s is not downloaded yet. For IPU, download it first on the page Models & data (the IPU node has "
                        "no access to your Hugging Face login and list of downloads)." % download["repo_id"])
        return
    try:
        with open(os.path.join(folder, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        pass                                         # _check_model_folder reports it
    if cfg.get("quantization_config"):
        drona_add_error("This model is stored in fewer bits (%s), which needs a GPU." %
                        cfg["quantization_config"].get("quant_method", "quantized"))
    kind, known = cfg.get("model_type", ""), ipu_model_types(retrieve_hf_home())
    if kind and known and kind not in known:
        drona_add_error("The software for IPU (transformers 4.46, from 2024) does not know this type of model (%s). "
                        "Choose a GPU." % kind)
    if any(k in cfg for k in ("num_local_experts", "num_experts", "n_routed_experts")):
        drona_add_warning("This is a mixture-of-experts model; these probably do not work on IPU.")
    stored = str(cfg.get("dtype") or cfg.get("torch_dtype") or "float32")
    params = params or size // (4 if stored == "float32" else 2)
    most = site["max_ipus"] * IPU_MB * 1e6 / 2
    if params > most:
        drona_add_error("The model has about %.1fB parameters, too large for IPU here (at most about %.1fB). Choose a GPU."
                        % (params / 1e9, most / 1e9))
    elif site["tested_params"] and params > site["tested_params"]:
        drona_add_warning("The model has about %.1fB parameters; on IPU, models up to %.1fB were tested here. It may not "
                          "fit." % (params / 1e9, site["tested_params"] / 1e9))
    if new_tokens > IPU_LONG:
        drona_add_warning("Max new tokens %d: long answers are slow on IPU and may not fit. Up to %d works best."
                          % (new_tokens, IPU_LONG))
    if not known:
        drona_add_note("Your first IPU run installs its software on the IPU node, which takes some extra minutes.")
    drona_add_note("The run starts on IPU node %s at once, without a queue, when enough IPUs are free. The model is compiled "
                   "first, which takes minutes." % site["host"])


def retrieve_hf_session_action(mode, how="", workflow_id="", end="", prompts="", max_new_tokens="", decoding="",
                               temperature="", top_p="", top_k="", batch_size="", chat="", system_prompt="", seed=""):
    """Use a loaded model: lines that send the prompts to the running session, or end it ("" for other runs)."""
    if _workflow(mode) != "inference" or _value(how) != "loaded":
        return ""
    import sys
    sys.path.insert(0, str(ENV_DIR / "retrievers"))
    from hf_sessions import find
    workflow_id = _value(workflow_id)
    session = find(workflow_id) if workflow_id else None
    if not session:
        drona_add_error("This session has ended; start a new one." if workflow_id else "Pick the loaded model.")
        return ""
    job, folder = session["job"], shlex.quote(session["dir"])
    send = "python3 %s" % shlex.quote(str(ENV_DIR / "files" / "hf_session_send.py"))
    if not _unset(end):
        drona_add_note("The session of %s (job %s) ends after the current answers; prompts still waiting are not "
                       "answered." % (session["model"], job))
        return "# End the model session of job %s\n%s end %s" % (job, send, folder)
    texts = _typed_prompts(prompts, "hf_prompts")
    if not texts:
        drona_add_error("Type at least one prompt (one per line).")
        return ""
    # The model and its precision stay those of the job's config.json
    chat = _value(chat, "auto")
    request = {"input": {"type": "text", "prompts": texts}, "chat": chat if chat in ("auto", "yes", "no") else "auto",
               "system_prompt": _value(system_prompt) if chat != "no" else "",
               "generation": _generation(max_new_tokens, decoding, temperature, top_p, top_k),
               "batch_size": max(_int(batch_size, 4), 1), "seed": _int(seed, 42)}
    drona_add_additional_file(content=json.dumps(request, indent=2, ensure_ascii=False) + "\n",
                              name="next_run.json", preview_name="next_run.json", preview_order=1)
    drona_add_note("%d prompt%s for %s, loaded in job %s; no new job is submitted."
                   % (len(texts), "" if len(texts) == 1 else "s", session["model"], job))
    return ("# Send next_run.json to the model loaded in job %s and show the answers\n"
            '%s run %s "$DRONA_RUN_DIR/next_run.json"' % (job, send, folder))


# --------------------------------------------------------------------------- fine-tuning

# GPU memory per card in GB, for the rough fit checks at Generate ("any": the smallest type of the cluster)
GPU_MEMORY_GB = {"h100": 80, "a100": 40, "a40": 48, "a30": 24, "a10": 24, "rtx": 24, "t4": 16, "pvc": 48, "any": 24}
FILE_TYPES = (".jsonl", ".json", ".csv", ".tsv", ".parquet", ".txt")


def _finetune_lists():
    """Column-name candidates of files/hf_finetune.py (imported for its constants only)."""
    import sys
    sys.path.insert(0, str(ENV_DIR / "files"))
    import hf_finetune
    return hf_finetune


def _file_columns(path):
    """Column names of a data file from its first row ([] when unknown)."""
    real = _expand(path)
    ext = os.path.splitext(real)[1].lower()
    try:
        with open(real, errors="replace") as fh:
            first = fh.readline().strip()
            if ext == ".jsonl" or (ext == ".json" and first.startswith("{")):
                return list(json.loads(first).keys())
            if ext == ".json":
                head = first + fh.read(65536)
                m = re.search(r"\{[^{}]*\}", head)
                return list(json.loads(m.group(0)).keys()) if m else []
            if ext in (".csv", ".tsv"):
                import csv
                return next(csv.reader([first], delimiter="\t" if ext == ".tsv" else ","))
            if ext == ".txt":
                return ["text"]
    except (OSError, ValueError, StopIteration):
        return []
    return []


def _hub_dataset_schema(repo):
    import sys
    sys.path.insert(0, str(ENV_DIR / "retrievers"))
    from hf_hub import dataset_schema
    return dataset_schema(repo)


def _check_columns(columns, wanted, lists):
    """Notes/errors for the chosen or automatic columns, given the dataset's column names."""
    found = {}
    for key, given, candidates, what in wanted:
        if given:
            if given not in columns:
                drona_add_error("The data has no %s column %s (columns: %s)." % (what, given, ", ".join(columns)))
            found[key] = given
        else:
            auto = next((c for c in candidates if c in columns), "")
            if not auto:
                drona_add_error("No %s column found automatically (columns: %s); type it in the %s field."
                                % (what, ", ".join(columns), what.capitalize() + " column"))
            found[key] = auto
    shown = ", ".join("%s: %s" % (k, v) for k, v in found.items() if v)
    if shown:
        drona_add_note("Columns used: %s." % shown)


def _check_context(columns, context, wanted, lists):
    """The optional context column: an error when the data lacks it or it is the prompt or response, a note when it is
    empty but the data has a column that looks like one."""
    used = [given or next((c for c in candidates if c in columns), "") for _key, given, candidates, _what in wanted]
    if context and context not in columns:
        drona_add_error("The data has no context column %s (columns: %s)." % (context, ", ".join(columns)))
    elif context and context in used:
        drona_add_error("The context column %s is already the prompt or response column; pick another one, or leave "
                        "Context column empty." % context)
    elif context:
        drona_add_note("The text of %s goes below the prompt, in rows that have any." % context)
    else:
        unused = next((c for c in lists.CONTEXT_COLUMNS if c in columns and c not in used), "")
        if unused:
            drona_add_note("The data also has a column %s, which is not used. If the prompts refer to it, type it in "
                           "Context column." % unused)


def _finetune_run(source="", local_model="", hub_model="", model_folder="", data_source="", local_dataset="",
                  hub_dataset="", data_file="", subset="", train_split="", eval_split="", eval_fraction="",
                  max_samples="", max_length="", task="", lm_format="", chat="", text_col="", prompt_col="",
                  context_col="", response_col="", label_col="", method="", epochs="", lr="", batch_size="", grad_accum="",
                  lora_r="", lora_alpha="", lora_dropout="", lora_targets="", quant="", max_steps="", warmup="",
                  weight_decay="", keep="", seed="", grad_ckpt="", wandb="", wandb_project="", gpu="", numgpu="",
                  nodes=""):
    model, size, params, download, problem = _resolve_model(source, local_model, hub_model, model_folder,
                                                            "finetune")
    if problem:
        drona_add_error(problem)
        return "# " + problem.split(":")[0].split(";")[0]
    params = params or size // 2          # weights are usually stored in 16 bits
    task = "classification" if _value(task) == "classification" else "causal_lm"
    method = "full" if _value(method) == "full" else "lora"
    quant = method == "lora" and _value(quant) == "yes"
    gpu = _value(gpu, "none")
    if gpu == "ipu":
        drona_add_error("Fine-tuning does not run on IPU here. Pick a GPU; a small model can run on IPU afterwards "
                        "(Run a model).")
    ngpu = max(_int(numgpu, 1), 1) if gpu != "none" else 0
    xpu = gpu_device(gpu) == "xpu"

    # resources
    if quant and xpu:
        drona_add_error("4-bit loading (QLoRA) is for NVIDIA GPUs here; untick it, or pick an NVIDIA GPU.")
    if quant and gpu == "none":
        drona_add_error("4-bit loading (QLoRA) needs an NVIDIA GPU; pick one, or untick the 4-bit option.")
    if gpu == "none" and params > 300e6:
        drona_add_warning("Fine-tuning a model of about %.1fB parameters on CPU only takes very long. Pick a GPU."
                          % (params / 1e9))
    mem = GPU_MEMORY_GB.get(gpu)
    if mem and params:
        need = params * (16 if method == "full" else 0.7 if quant else 2.4) / 1e9
        if need > mem * 0.9:
            drona_add_warning("%s of a ~%.1fB-parameter model needs roughly %.0f GB of GPU memory before "
                              "activations; one %s has %d GB. %s" % (
                                  "Full fine-tuning" if method == "full" else "LoRA", params / 1e9, need,
                                  gpu.upper(), mem,
                                  "Use LoRA instead." if method == "full" else
                                  "Tick 4-bit loading." if not quant and not xpu else "Pick a GPU with more memory."))
    if ngpu > 1 and xpu:
        drona_add_warning("Fine-tuning uses one Intel GPU for now; the other %d would be idle. Ask for 1 GPU."
                          % (ngpu - 1))
    elif ngpu > 1:
        drona_add_note("%d GPUs: for now the Trainer splits each batch over them in one process (DataParallel); "
                       "the faster launch with one process per GPU follows in the next build step." % ngpu)
        if quant:
            drona_add_warning("A 4-bit model trains on one GPU only; ask for 1 GPU.")
    if _int(nodes, 1) > 1:
        drona_add_warning("Training on more than one node follows in the next build step; for now only the first "
                          "node trains. Use Nodes = 1.")

    # data
    lists = _finetune_lists()
    data_source = _value(data_source, "hub")
    subset = _value(subset)
    columns = []
    if data_source == "file":
        src = _value(data_file)
        if not src:
            drona_add_error("Pick the data file.")
        elif not os.path.isfile(_expand(src)):
            drona_add_error("The data file %s does not exist." % src)
        elif not src.lower().endswith(FILE_TYPES):
            drona_add_error("%s: use a .jsonl, .json, .csv, .tsv, .parquet or .txt file." % src)
        else:
            columns = _file_columns(src)
        subset, train_split, eval_split = "", "train", ""
    else:
        if data_source == "downloads":
            src = _value(local_dataset)
            record = _recorded("dataset", path=src) if src else None
            repo = (record or {}).get("repo_id", "")
            if src and not os.path.isdir(_expand(src)):
                drona_add_error("The downloaded dataset %s no longer exists." % src)
        else:
            src = repo = _value(hub_dataset)
            if src and not REPO_ID.match(src):
                drona_add_error("%s is not a Hub dataset id (org/name)." % src)
        if not src:
            drona_add_error("Pick the training data.")
        schema = _hub_dataset_schema(repo) if repo else {}
        if schema:
            if subset and subset not in schema:
                drona_add_error("%s has no subset %s (subsets: %s)." % (repo, subset, ", ".join(schema)))
            elif not subset and len(schema) > 1 and "default" not in schema:
                drona_add_error("%s has several subsets (%s); type one in the Subset field."
                                % (repo, ", ".join(list(schema)[:12])))
            info = schema.get(subset) or schema.get("default") or (next(iter(schema.values()))
                                                                    if len(schema) == 1 else None)
            if info:
                columns = list(info["columns"])
                splits = info["splits"]
                for what, name in (("training", _value(train_split, "train")), ("evaluation", _value(eval_split))):
                    if name and name not in splits:
                        drona_add_error("%s has no %s split %s (splits: %s)." % (repo, what, name, ", ".join(splits)))
                rows = splits.get(_value(train_split, "train"), 0)
                if rows and not _int(max_samples, 0) and rows > 200000:
                    drona_add_note("The training split has %d samples; set Samples for a shorter run." % rows)
        elif repo:
            drona_add_note("The Hub has no column information for %s; the job finds the columns when it loads "
                           "the data." % repo)
    if columns:
        if task == "classification":
            wanted = [("text", _value(text_col), lists.TEXT_COLUMNS, "text"),
                      ("label", _value(label_col), lists.LABEL_COLUMNS, "label")]
        elif _value(lm_format, "pair") == "pair":
            wanted = [("prompt", _value(prompt_col), lists.PROMPT_COLUMNS, "prompt"),
                      ("response", _value(response_col), lists.RESPONSE_COLUMNS, "response")]
        else:
            wanted = [("text", _value(text_col), lists.TEXT_COLUMNS, "text")]
        _check_columns(columns, wanted, lists)
        if task == "causal_lm" and _value(lm_format, "pair") == "pair":
            _check_context(columns, _value(context_col), wanted, lists)

    # training
    try:
        rate = float(_value(lr)) if _value(lr) else (2e-4 if method == "lora" else 2e-5)
    except ValueError:
        drona_add_error("Learning rate %s is not a number (e.g. 2e-5)." % lr)
        rate = 2e-5
    if not _value(lr):
        drona_add_note("Learning rate not set: %g (%s)." % (rate, "LoRA" if method == "lora" else "full"))
    epochs_f = _float(epochs, 1.0)
    steps = max(_int(max_steps, 0), 0)
    if epochs_f <= 0 and not steps:
        drona_add_error("Set Epochs above 0 (or Max steps).")
    if _value(wandb) == "yes":
        netrc = os.path.join(os.path.expanduser("~"), ".netrc")
        try:
            logged_in = "api.wandb.ai" in open(netrc).read()
        except OSError:
            logged_in = False
        if not logged_in and not os.environ.get("WANDB_API_KEY"):
            drona_add_warning("Weights & Biases: no login found (~/.netrc). Run  wandb login  once on the cluster, "
                              "or the job stops when it starts logging.")
    config = {
        "model": model, "task": task,
        "data": {"source": src,
                 "subset": subset, "train_split": _value(train_split, "train"), "eval_split": _value(eval_split),
                 "eval_fraction": max(min(_float(eval_fraction, 0.1), 0.5), 0.0),
                 "max_samples": max(_int(max_samples, 0), 0), "max_length": max(_int(max_length, 512), 16)},
        "columns": {"format": _value(lm_format, "pair") if task == "causal_lm" else "text",
                    "text": _value(text_col), "prompt": _value(prompt_col),
                    "context": _value(context_col), "response": _value(response_col),
                    "label": _value(label_col)},
        "chat": _value(chat, "auto"),
        "method": method,
        "lora": {"r": max(_int(lora_r, 16), 1), "alpha": max(_int(lora_alpha, 32), 1),
                 "dropout": _float(lora_dropout, 0.05), "target_modules": _value(lora_targets, "all-linear"),
                 "load_in_4bit": quant},
        "training": {"epochs": epochs_f, "max_steps": steps, "learning_rate": rate,
                     "batch_size": max(_int(batch_size, 8), 1), "grad_accum": max(_int(grad_accum, 1), 1),
                     "warmup_ratio": _float(warmup, 0.03), "weight_decay": _float(weight_decay, 0.0),
                     "gradient_checkpointing": _value(grad_ckpt) == "yes", "save_total_limit": max(_int(keep, 2), 1),
                     "logging_steps": 10},
        "wandb": {"enabled": _value(wandb) == "yes", "project": _value(wandb_project, "drona-huggingface")},
        "seed": _int(seed, 42), "device": gpu_device(gpu), "output_dir": "results"}
    if method == "full":
        del config["lora"]
    drona_add_additional_file(content=json.dumps(config, indent=2) + "\n", name="config.json",
                              preview_name="config.json", preview_order=3)
    drona_add_additional_file(str(ENV_DIR / "files" / "hf_finetune.py"), "hf_finetune.py", preview_order=4)
    lines = _add_download(download) if download else []
    lines += ["# Fine-tune (settings in config.json); model in results/final_model, loss in results/trainer_state.json",
              "python hf_finetune.py config.json"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- resources

def retrieve_hf_slurm_params(mode, how, nodes, gpu, numgpu, cpus, mem, walltime, account, extra, run_as="",
                             repo_type="", model_id="", dataset_id="", revision="", patterns=""):
    """One Slurm task per node (the launcher), all of the node's CPUs for it. A download is a small 1-node CPU job
    without resource fields in the form; its run time follows from the size.
    The cluster profile checks the request and adds TIME/MEM/NODES/CPUS/PARTITION/EXTRA."""
    from drona_runtime_utils import retrieve_slurm_params

    workflow = _new_job(mode, how)
    if not workflow:
        return ""
    if workflow == "download":
        kind = "dataset" if _value(repo_type) == "dataset" else "model"
        repo = _value(dataset_id if kind == "dataset" else model_id)
        size = _download_size(kind, repo, _value(revision), _patterns(patterns)) if REPO_ID.match(repo) else 0
        return retrieve_slurm_params("1", "1", str(CPUS_DOWNLOAD), DOWNLOAD_MEMORY, "none", "",
                                     _download_walltime(size), "", "")
    gpu = _gpu(workflow, gpu)
    if gpu == "ipu":
        return ""
    nodenum = max(_int(nodes, 1), 1) if workflow == "finetune" else 1
    per_node = max(_int(numgpu, 1), 1) if gpu != "none" else 0
    cpunum = max(_int(cpus, CPUS_PER_GPU * max(per_node, 1)), 1)
    if _unset(cpus):
        if per_node:
            drona_add_note("CPUs per node not set: the job gets %d (%d per GPU)." % (cpunum, CPUS_PER_GPU))
        else:
            drona_add_note("CPUs per node not set: the job gets %d." % cpunum)
    if per_node and cpunum < 2 * per_node:
        drona_add_warning("%d CPUs for %d GPUs per node leaves little for data loading; the GPUs may wait "
                          "for data." % (cpunum, per_node))
    if workflow == "finetune" and nodenum > 1 and not per_node:
        drona_add_warning("Fine-tuning on %d nodes without GPUs is slow; pick a GPU or use one node." % nodenum)
    extra = _value(extra)
    # The site's "exclude_nodes" for this accelerator, unless the user chose nodes
    exclude = load_site().get("exclude_nodes", {}).get(gpu.lower(), "")
    if exclude and not re.search(r"(--exclude|--nodelist|-w\b|-x\b)", extra):
        extra = ("%s --exclude=%s" % (extra, exclude)).strip()
        drona_add_note("This cluster keeps %s jobs off nodes %s (a known problem with PyTorch there; set by the "
                       "site). Your own --exclude or --nodelist under Extra Slurm options replaces it."
                       % (gpu.upper(), exclude))
    return retrieve_slurm_params(str(nodenum), str(nodenum), str(cpunum), _value(mem), gpu,
                                 str(per_node or ""), _value(walltime), _value(account), extra)


# --------------------------------------------------------------------------- software

def retrieve_hf_home():
    """Default cache folder of the jobs (env.sh HF_HOME): the site's "hf_home", else scratch."""
    return load_site().get("hf_home") or DEFAULT_HF_HOME


def _check_software(where, venv_dir, workflow, own, extras=(), device="cpu"):
    """Errors for the packages of the workflow (plus extras: what the chosen options need) in a venv.
    own: the user can install into it. device: what the job runs on (cuda, xpu, cpu); the PyTorch build must fit."""
    found = packages(venv_dir)
    req, opt = missing(found, workflow)
    req += [p for p in extras if p not in found and p not in req]
    opt = {}
    if req:
        how = ("Install them into it:  pip install %s" % " ".join(PIP_NAMES.get(p, p) for p in req)
               if own else "Pick another environment, or ask your HPC support to add them.")
        drona_add_error("%s lacks %s, needed for this workflow. %s" % (where, ", ".join(req), how))
    for pkg, why in sorted(opt.items()):
        drona_add_note("%s has no %s (only needed for %s)." % (where, pkg, why))
    torch = found.get("torch")
    if torch and device != "cpu" and torch_device(torch) != device:
        drona_add_error("%s has PyTorch %s, built for %s, but the job asks for %s. Pick other software, or another "
                        "accelerator." % (where, torch, DEVICE_NAMES[torch_device(torch)], DEVICE_NAMES[device]))
    shown = ", ".join("%s %s" % (p, found[p]) for p in ("torch", "transformers", "datasets", "accelerate",
                                                          "peft", "huggingface_hub") if p in found)
    return shown


def _extras(workflow, input_source, method, quant, wandb, gpu, numgpu):
    """Packages the chosen options need on top of the workflow's."""
    extras = []
    if workflow == "inference" and _value(input_source, "text") != "text":
        extras.append("datasets")
    if workflow == "inference" and _gpu(workflow, gpu) != "none" and _int(numgpu, 1) > 1:
        extras.append("accelerate")   # spreads the model over the GPUs
    if workflow == "finetune":
        if _value(method, "lora") == "lora":
            extras.append("peft")
            if _value(quant) == "yes":
                extras.append("bitsandbytes")
        if _value(wandb) == "yes":
            extras.append("wandb")
    return extras


def _automatic_software(workflow, extras, device):
    """Software: Automatic. The first environment (shared ones first, then the user's own) with the packages the
    workflow and the options need and a PyTorch for the accelerator; a note names it. None, with an error, if none."""
    needed = list(missing({}, workflow)[0]) + [p for p in extras if p not in missing({}, workflow)[0]]
    options = software_options()
    pick = automatic_software(needed, device, options)
    if pick:
        drona_add_note("Software: Automatic picked %s %s. To use another, pick it under Software."
                       % ("the shared environment" if pick[0].startswith("site:") else "your environment",
                          software_name(pick[0])))
        return pick[0]
    # the closest one: right PyTorch, fewest packages missing
    near = sorted(((len([p for p in needed if p not in found]), value, shared, found)
                   for value, _label, found, shared in options if found is not None and fits_device(found, device)),
                  key=lambda t: t[0])
    hint = ""
    if near:
        count, value, shared, found = near[0]
        lacks = [p for p in needed if p not in found]
        if shared:
            hint = " The shared environment %s lacks %s." % (software_name(value), ", ".join(lacks))
        else:
            hint = (" Your environment %s lacks only %s: pip install %s into it, then Generate "
                    "again." % (software_name(value), ", ".join(lacks), " ".join(PIP_NAMES.get(p, p) for p in lacks)))
    drona_add_error("No environment fits this job: it needs %s with PyTorch for %s.%s Pick one under Software (your "
                    "own, or Other: a path), or ask your HPC support for a shared one."
                    % (", ".join(needed), DEVICE_NAMES.get(device, device), hint))
    return None


def setup_hf_env(mode, how, venv, venv_path, input_source="", method="", quant="", wandb="", gpu="",
                 numgpu=""):
    """Lines of env.sh that load the selected software; checks its Hugging Face packages for the workflow and
    the chosen options (dataset input, several GPUs, LoRA, 4-bit, W&B)."""
    workflow = _new_job(mode, how)
    if not workflow or _on_ipu(workflow, gpu):
        return ""
    if workflow == "download":
        return "# a download needs no software: hf_download.py runs with the system's python3"
    extras = _extras(workflow, input_source, method, quant, wandb, gpu, numgpu)
    device = gpu_device(_gpu(workflow, gpu))
    venv = _value(venv, "auto")
    if venv == "auto":
        venv = _automatic_software(workflow, extras, device)
        if not venv:
            return "# no software fits this job: pick one under Software"

    if venv.startswith("site:"):
        activate = venv[len("site:"):]
        entry = next((v for v in load_site().get("venvs", []) if v.get("activate") == activate), None)
        venv_dir = os.path.dirname(os.path.dirname(activate))
        if not os.path.isfile(activate):
            drona_add_error("The shared environment %s no longer exists; pick another one." % venv_dir)
            return "source " + shlex.quote(activate)
        shown = _check_software("The shared environment %s" % os.path.basename(venv_dir), venv_dir, workflow,
                                own=False, extras=extras, device=device)
        modules = (entry or {}).get("modules") or python_modules(venv_dir)[1]
        lines = ["# shared environment %s%s" % (os.path.basename(venv_dir), ": " + shown if shown else "")]
        if modules:
            lines.append("module load " + modules)
        lines.append("source " + shlex.quote(activate))
        return "\n".join(lines)

    if venv.startswith("modulair:"):
        name = venv[len("modulair:"):]
        venv_dir = modulair_venv_dir(name)
        shown = ""
        if venv_dir:
            shown = _check_software("Your environment %s" % name, venv_dir, workflow, own=True, extras=extras,
                                    device=device)
        else:
            drona_add_warning("Could not find where your environment %s is; its packages are not checked." % name)
        return ("# your ModuLair virtual environment %s (loads its Python modules)%s\nsource activate_venv %s"
                % (name, ": " + shown if shown else "", shlex.quote(name)))

    # path to a venv
    path = _value(venv_path).rstrip("/")
    if path.endswith("/bin/activate"):
        path = path[: -len("/bin/activate")]
    if not path:
        drona_add_error("Enter the path of the virtual environment.")
        return "# no virtual environment path"
    if not os.path.isfile(os.path.join(path, "bin", "activate")):
        drona_add_error("%s is not a virtual environment (no bin/activate)." % path)
        return "source " + shlex.quote(path + "/bin/activate")
    shown = _check_software("The environment %s" % path, path, workflow, own=True, extras=extras, device=device)
    modules = python_modules(path)[1]
    lines = ["# virtual environment %s%s" % (path, ": " + shown if shown else "")]
    if modules:
        lines.append("module load " + modules)
    else:
        drona_add_note("Could not tell which Python module %s was made with; env.sh loads none. Add a module "
                       "load line to env.sh in the preview if it needs one." % path)
    lines.append("source " + shlex.quote(path + "/bin/activate"))
    return "\n".join(lines)


# --------------------------------------------------------------------------- monitors

# The shared monitors. A field in a hidden card keeps its value, so a download (a CPU job) must not start one here.

def retrieve_hf_gpu_monitor_start(workflow, gpu, monitor):
    from drona_runtime_utils import retrieve_gpu_monitor_start_nvml
    gpu = _gpu(workflow, gpu)
    return retrieve_gpu_monitor_start_nvml(gpu, _value(monitor)) if gpu_device(gpu) == "cuda" else ""


def retrieve_hf_gpu_monitor_stop(workflow, gpu, monitor):
    from drona_runtime_utils import retrieve_gpu_monitor_stop
    gpu = _gpu(workflow, gpu)
    return retrieve_gpu_monitor_stop(gpu, _value(monitor)) if gpu_device(gpu) == "cuda" else ""


def retrieve_hf_pvc_monitor_start(workflow, gpu, monitor):
    from drona_runtime_utils import retrieve_pvc_monitor_start
    return retrieve_pvc_monitor_start(_gpu(workflow, gpu), _value(monitor))


def retrieve_hf_pvc_monitor_stop(workflow, gpu, monitor):
    from drona_runtime_utils import retrieve_pvc_monitor_stop
    return retrieve_pvc_monitor_stop(_gpu(workflow, gpu), _value(monitor))
