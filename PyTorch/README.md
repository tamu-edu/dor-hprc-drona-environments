# PyTorch

Runs **your own PyTorch training script** on NVIDIA GPUs, Intel GPUs (PVC) or CPU, on one or more nodes.
(For guided training without your own code, use the PyTorch-Lightning environment.)

## Create page

- **Project folder** and **Entry point**: the folder with your code and the Python file that starts the
  training. At submit, Drona copies the project into the workflow directory (`code/`) and the job runs that
  copy. Data folders (`data`, `datasets`, `dataset`, `cache`), large files (> 20 MB) and big folders
  without Python files are linked instead of copied, so relative paths keep working. Output folders
  (`checkpoints`, `outputs`, `runs`, `logs`, `wandb`, `results`, ...) start empty, so each run keeps its own
  outputs. `code/.drona_snapshot.txt` lists what was copied, linked and left empty.
- **Arguments**: passed to the entry point.
- **Adapt my code to the accelerator** (on by default): on Intel GPUs and CPU, CUDA-specific calls
  (`.cuda()`, `torch.cuda.*`, `"cuda"`, `"nccl"`, `torch.cuda.amp`) are rewritten to device-neutral
  `drona_torch` calls in the run's copy. Every change is in the preview: the **Code changes** tab (a diff)
  and one tab per adapted file, which you can still edit. Your project folder is never changed. On NVIDIA
  GPUs nothing is rewritten.
- **PyTorch software**: the cluster's shared PyTorch environments for the selected accelerator (newest
  first), your own and your groups' ModuLair environments (`create_venv`, or `add_venv` for an existing one),
  and environments you used before by path. Only those with a PyTorch build for the accelerator are listed
  (CUDA for NVIDIA, xpu for Intel). **Other** takes the folder of any other virtual environment (not conda);
  Generate checks it, and after you submit a job with it, it is in the list. The environments you submitted
  jobs with (any kind) come first, last used first, and the last one is selected. They are kept in
  `~/.drona/pytorch/venvs.json`; remove a line there to forget one.
- **Resources**: accelerator type, accelerators per node, nodes, CPUs per node (default 8 per
  accelerator), memory, run time.

Generate also checks the code and says so when:
- more accelerators are requested but the code has no distributed training (no DDP/FSDP): the job then
  starts one process (one node), or refuses (more nodes);
- DDP is used without a `DistributedSampler`;
- no checkpoints are saved, a DataLoader has `num_workers=0`, CUDA-only packages are used on Intel GPUs,
  or the code uses PyTorch Lightning.

## How the job runs

`pytorch-job.slurm` starts one launcher per node (`srun`), `.drona/drona_torch_launch.sh`, which runs
`torchrun` with one process per accelerator on that node (one on CPU), so `RANK`, `LOCAL_RANK`,
`WORLD_SIZE` are set as usual. With more than one node, torchrun's rendezvous runs on the first node.
The launcher also sets:
- `OMP_NUM_THREADS` = the node's CPUs / processes (override: `DRONA_OMP_NUM_THREADS`);
- on Intel GPUs `CCL_WORKER_AFFINITY` = one of the job's own CPUs per process. Without it oneCCL pins its
  worker threads to CPUs outside the job and DDP fails (tested on ACES PVC, 2026-12-05).

`env.sh` loads the software and puts `.drona/` (with `drona_torch.py`) on `PYTHONPATH`; for an
interactive test on a compute node: `source env.sh && cd code && python <entry point>`.

## drona_torch

`.drona/drona_torch.py` can also be used directly: `drona_torch.setup()` (process group when started by
torchrun), `drona_torch.device()`, `drona_torch.device_type()`, `drona_torch.dist_backend()`,
`drona_torch.is_main()`. It works outside Drona too.

## Site configuration (administrators)

See `configuration/README`: the list of shared PyTorch environments per cluster (`site/<cluster>.json`).
The accelerator list is the cluster's GPU types from Drona's site files (see "Site files" in the Drona installation docs).
