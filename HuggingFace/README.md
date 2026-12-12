# HuggingFace environment (0.1.0, in development)

Hugging Face models on the cluster. The form has four pages instead of Create/Manage:

- **Models & data**: your downloads, and search and download from the Hub; small ones without a job.
- **Fine-tune**: full or LoRA, text generation or classification, one or more GPUs/nodes.
- **Run a model** (preselected): run once, start a model session, or send prompts to a loaded model.
- **My runs**: jobs, logs, resources, results, cancel, rerun and delete of earlier runs.

The pages are the values download, finetune, inference and manage of the field drona_create_manage_mode, and the runs
table is drona_create_manage_allworkflows: Drona's core and the shared manage cards know these names (Open in Manage,
links to a run, Recreate). schema.json has the page buttons, schemas/create.schema.json the first three pages,
schemas/manage.schema.json My runs.

Status: build steps 0-5 done (form, resources, software check, job + manage files, download, inference,
fine-tuning on one GPU), plus the inference session and the Results card for inference. The multi-GPU/multi-node
launch and the Results card for fine-tuning follow.

## Download
Search the Hub in the DOWNLOAD FROM THE HUB card (retrievers/hf_hub.py: anonymous Hub API from the web node, most
downloaded first; a full org/name also works for private repos). The card below the search shows task, library,
license, downloads, likes, parameters, size, and whether the repo is gated. The job runs files/hf_download.py
with the generated config.json (system python3, standard library only: no modules or virtual
environment, so researchers need not pick software for it; checksums, resume, login token; default
$SCRATCH/huggingface/{models,datasets}/<org>/<name>, a site file can set "hf_downloads"), and records the
finished download in ~/.drona/huggingface/{models,datasets}.json. The card YOUR MODELS AND DATASETS lists those records.
Downloading again into the same folder resumes; "Download everything again" (hf_force, "force" in config.json) fetches
complete files too, and each old file stays until its new copy is complete and checked. The files go directly into a folder you pick (no org/name is added);
Generate warns when it has another download, or is in the home directory.

Run as:
- **Automatic** (default): on the login node when the files to download (after "Only these files") are under 5 GB, else a
  Slurm job; also a job when the Hub does not tell the size, e.g. for a private repo. Generate says which.
  LOGIN_DOWNLOAD_GB in site_config.py; a site file can set "login_download_gb" (0: always a job).
- **Login node**: drivers/driver-download.sh runs it over ssh on the login node of Drona's
  config.yml (login_host, from setup.sh; DRONA_LOGIN_HOST), 2 files at a time. It goes on when the browser is closed; output also in download.log. When ssh
  fails, the driver submits the Slurm job instead. Generate warns from 5 GB. Nothing is downloaded on the web node.
- **Slurm job**: 1 node, 4 CPUs, 8 GB memory, 1 hour plus 1 per 100 GB (at most 24; 4 when the size is unknown).
  Without a login_host every download is a job.

The page has no job name, location, resources or monitoring: the run gets Drona's automatic name and folder, and
My runs shows which model or dataset it was. A job that runs out of time resumes when the download is run again.

## Inference
Model from (card MODEL):
- **Your downloads** (default): a model fetched earlier; the job reads it from its folder.
- **Search the Hub**: any Hub model. Already downloaded: the job uses that copy. Otherwise the job first runs
  hf_download.py (download.json) into the default download folder and records it, so the next run finds it under
  Your downloads. When the repo has *.safetensors, other weight formats (.bin, .gguf, onnx/, original/ ...) are
  skipped. The repo card says how much is downloaded; above 20 GB (BIG_DOWNLOAD_GB in site_config.py) the card
  and Generate suggest Models & data first, because the download would use GPU time.
- **A folder**: any save_pretrained folder, e.g. the final_model of a fine-tuning run.

Input (card INPUT): typed prompts (one per line), a downloaded dataset or a Hub dataset (split, text column
found automatically, number of samples). Generation: max new tokens, sampling or greedy, temperature, top-p,
top-k, batch size, precision, chat template (automatic for models that have one), system prompt, seed.
The job runs files/hf_infer.py with the generated config.json (editable in the preview): causal LM or T5-style
models, results in results/results.json and results.txt.
One GPU works without the accelerate package (the model is loaded in memory, then moved to the GPU); with it,
device_map="auto" spreads the model over the job's GPUs.

### How to run
- **Run once** (default): the job answers the prompts or the dataset and ends.
- **Start a model session**: the job keeps the model loaded after the first answers, with an idle limit (15 min).
  While it waits in the queue the page says so.
- **Use a loaded model**: only offered while a session is running. Pick the model, type prompts, Send: no new job. The
  answers appear in the output window (it waits up to 2 minutes) and in the ANSWERS card, newest first; each run has
  its own folder, results/run-001, run-002, ... The model and its precision stay those of the job. Prompts are
  independent: the model does not see earlier ones.

A session ends after the idle limit, with **End session** (after the current answers; prompts still waiting are not
answered), or at its run time. A run that fails does not end it. My runs shows the answers too (RESULTS), also of a job
that ran once.
How: files in session/<job id>/ of the job folder (described in files/hf_infer.py), written by files/hf_session_send.py
from drivers/driver-session.sh. No port or server. retrievers/hf_sessions.py finds the sessions from Drona's workflow
records, session/<job id>/state.json and the job state; the picker (hf_loaded) is a workflowTarget, so Send runs in the
session's own workflow.

## Fine-tuning
Model: the same MODEL card as Inference (downloads, Hub with download-first, folder). Cards:
- **TRAINING DATA**: a downloaded dataset, a Hub dataset (the card lists subsets, splits and columns from the
  Hub's dataset viewer) or your own .jsonl/.json/.csv/.tsv/.parquet file; its first three rows
  (retrievers/hf_dataset_sample.py: from the Hub's viewer, also for a downloaded dataset, or the start of your file; not
  for Parquet files and private or gated datasets); subset, training split, evaluation
  split or a held-out fraction, number of samples, max length.
- **TASK**: generate text (prompt + response pairs with the loss on the response only, optionally in the
  model's chat template; or plain text) or classify text (text + label column; label names or numbers, classes
  found in the data). Empty column fields are found automatically; Generate checks them against the dataset's
  columns (Hub viewer, or the first row of your file) and names the ones it will use. The optional context column
  (alpaca: `input`) is never picked automatically; its text goes below the prompt, separated by an empty line.
- **TRAINING**: LoRA (default: rank, alpha, dropout, target modules, optional 4-bit QLoRA) or full fine-tuning;
  epochs, learning rate (empty: 2e-4 LoRA, 2e-5 full), batch size, accumulation; MORE: max steps, warmup, weight
  decay, checkpoints kept, seed, gradient checkpointing, Weights & Biases (login with `wandb login`).
The job runs files/hf_finetune.py with config.json (HF Trainer; bf16 mixed precision where supported, else
fp16; AdamW, cosine schedule; works with transformers 4.4x-5.x). Output in results/: checkpoints/ (per epoch),
final_model/ (LoRA merged in; 4-bit LoRA: the adapter only, which Inference loads on its base model),
adapter/ (LoRA), metrics.json, trainer_state.json. Generate warns when the model will not fit in GPU memory
(rough: 16 bytes/parameter full, ~2.4 LoRA, ~0.7 QLoRA; GPU_MEMORY_GB in utils.py), for gated models, CPU-only
runs of big models, and missing packages for the chosen options (datasets, peft, bitsandbytes, wandb).
More than one GPU: DataParallel in one process for now (NVIDIA only); more than one node: next build step.

## Intel GPUs (PVC)
Accelerator "Intel GPU Max (PVC)" needs software whose PyTorch is built for Intel GPUs (+xpu); on a cluster with both
kinds the Software list says which is which and shows only the ones for the chosen accelerator; Generate stops when
they do not match. Site file: "xpu_types" (accelerator values that are
Intel GPUs) and "exclude_nodes" (nodes to keep their jobs off; your own --exclude or --nodelist replaces it).
Fine-tuning uses one Intel GPU for now. Not on Intel GPUs: 4-bit LoRA.
config.json has the device the job asked for: the job stops when PyTorch does not find it, instead of running on the CPU.

## Graphcore IPUs
Run a model > Accelerator "Graphcore IPU" (only with "ipu" in the site file): experimental, for small models, without a
queue. The IPU node has no batch system: drivers/driver-ipu.sh starts the run over ssh, and files/hf_ipu_run.py keeps its
status, time limit and stop file (ipu/ in the run's folder); My runs shows it in the card IPU RUN, with Stop this run.
files/hf_ipu.py runs the model for hf_infer.py through PopTorch. It has no list of models: it divides the layers over
1, 2, 4, ... IPUs by size and compiles the model for one text length and batch size (about 1 to 6 minutes; compiled models are
kept in the site's "cache", which makes a similar run faster). Tested on ACES (poplar1): SmolLM2-360M, also fine-tuned on
PVC, T5-small and TinyLlama 1.1B.
Not on IPU: fine-tuning, model sessions, an adapter alone (4-bit LoRA), models that are not downloaded yet, and model types
newer than transformers 4.46 (the last version for the Python 3.8 of the IPU software). Generate checks these.
The first run installs the software in the site's "venv", on the IPU node's own disk (more than 10,000 files).
Users need access to the IPU nodes; the site's "access" says how to get it. An IPU node can see changes on scratch a minute late, so the driver sends the files
through ssh.

## Software
Software sits under RESOURCES, below Accelerator. Its default, Automatic, picks the first environment that has the packages
the job needs and a PyTorch for the accelerator: the cluster's shared ones first (site file, see configuration/README),
then your own and your groups' ModuLair venvs; the dropdown names its pick for the workflow, the preview the final pick
(the chosen options can need more packages). When none fits, Generate says what is missing and which environment comes
closest. Pick one yourself for a newer transformers, extra packages or the versions of an earlier run: the list shows
the environments for the chosen accelerator, complete ones first, the others say what they lack, or any venv by path. Generate checks the packages per workflow: inference torch, transformers (+ accelerate for several
GPUs, datasets for dataset input); fine-tuning
torch, transformers, datasets, accelerate (+ peft for LoRA, bitsandbytes for 4-bit, wandb for W&B); download needs
none and has no Software field. Only the packages the chosen options need are required.

## Cache and login
env.sh puts the Hugging Face cache (HF_HOME) on scratch, $SCRATCH/.cache/huggingface (a site can set another
default; a HF_HOME you set yourself is kept). Gated models: log in once with `hf auth login` on the cluster;
the jobs use that token file. No token is ever written into the workflow's files.

## Files
schemas/ (create + manage form), map.json, utils.py (map functions), site_config.py (site file, package
checks), jobscripts/ (hf-job.slurm, env.sh, ipu-run.sh), drivers/, retrievers/ (Software list), configuration/
(site-file generator). Credits: CREDITS.md.

## Site policy: restricted models
A site file can name developers whose models are not allowed on the cluster ("restricted_models" in
site/<cluster>.json: Hub organisations and repo-name keywords, mapped to the developer named in the policy,
plus title, message and links). Matching repos get "⛔ not allowed here" in the search, a red banner on the repo
card, and a warning (not an error) at Generate. site/aces.json carries the Texas A&M list (Texas prohibited
technologies / THECB list: Alibaba, Baichuan, Baidu, BAAI, ByteDance, DeepSeek, iFlytek, MiniMax, Moonshot AI,
SenseTime, StepFun, Tencent, Zhipu/Z.ai, Xiaomi). The Hub-organisation mapping is ours, not part of the policy;
have HPRC confirm it. Other TAMU clusters need the same block in their site files.

## Icon
icon.png is an original drawing (a GPU chip giving a hug), made with Pillow for this environment; it is not
the Hugging Face logo.
