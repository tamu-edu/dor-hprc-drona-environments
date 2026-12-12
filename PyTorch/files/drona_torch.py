"""drona_torch: device-neutral helpers for PyTorch on NVIDIA GPUs, Intel GPUs (PVC, "xpu") and CPU.

Drona's PyTorch environment copies this file into the run (.drona/drona_torch.py, on PYTHONPATH) and,
when "Adapt my code" is on, rewrites CUDA-specific calls in the run's copy of your code to these
functions, e.g. `.cuda()` -> `.to(drona_torch.device())`, `"nccl"` -> `drona_torch.dist_backend()`.

You can also use it directly in your own code:

    import drona_torch
    drona_torch.setup()                    # process group when started by torchrun with > 1 process
    dev = drona_torch.device()             # cuda:<local rank>, xpu:<local rank> or cpu
    model = model.to(dev)
    with torch.autocast(drona_torch.device_type(), dtype=torch.bfloat16): ...

Importing it selects the device of this process (LOCAL_RANK) when an accelerator is present, as most
DDP scripts do with torch.cuda.set_device(local_rank). Works outside Drona too (plain python, torchrun).
Only the standard library and torch are used.
"""
import os

import torch

__all__ = ["device_type", "device", "accelerator_available", "device_count", "set_device", "synchronize",
           "acc", "dist_backend", "local_rank", "rank", "world_size", "is_main", "setup", "cleanup"]

_FORCED = os.environ.get("DRONA_DEVICE", "").strip().lower()   # set by Drona's launcher: cuda, xpu or cpu


def _xpu_ok():
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def device_type():
    """'cuda', 'xpu' or 'cpu': the accelerator this process uses."""
    if _FORCED in ("cuda", "xpu", "cpu"):
        return _FORCED
    if torch.cuda.is_available():
        return "cuda"
    if _xpu_ok():
        return "xpu"
    return "cpu"


class _NoAccelerator:
    """Stands in for torch.cuda on CPU: calls such as empty_cache() or max_memory_allocated() do nothing
    and return 0, so adapted code that reports GPU memory still runs on CPU."""
    def __getattr__(self, name):
        return lambda *args, **kwargs: 0


def acc():
    """The torch module of the accelerator (torch.cuda or torch.xpu); a do-nothing stand-in on CPU."""
    t = device_type()
    return getattr(torch, t) if t != "cpu" else _NoAccelerator()


def accelerator_available():
    """Like torch.cuda.is_available(), for whichever accelerator the job has."""
    return device_type() != "cpu"


def device_count():
    """Like torch.cuda.device_count(): devices this process can see (0 on CPU)."""
    return acc().device_count() if device_type() != "cpu" else 0


def local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))


def rank():
    return int(os.environ.get("RANK", 0))


def world_size():
    return int(os.environ.get("WORLD_SIZE", 1))


def is_main():
    """True on the process that should print, save checkpoints and write logs (global rank 0)."""
    return rank() == 0


def device(index=None):
    """torch.device for this process: <type>:<local rank> (or index), or cpu."""
    t = device_type()
    if t == "cpu":
        return torch.device("cpu")
    return torch.device(t, local_rank() if index is None else int(index))


def set_device(index=None):
    """Like torch.cuda.set_device(); default: this process's local rank."""
    if device_type() != "cpu":
        acc().set_device(local_rank() if index is None else index)


def synchronize(*args):
    if device_type() != "cpu":
        acc().synchronize(*args)


def dist_backend():
    """Process-group backend for the device: nccl (NVIDIA), xccl (Intel GPU) or gloo (CPU)."""
    return {"cuda": "nccl", "xpu": "xccl"}.get(device_type(), "gloo")


def setup():
    """Start the process group when there is more than one process (torchrun sets the variables).
    Safe to call when it is already started or when running a single process. Returns the device."""
    import torch.distributed as dist
    dev = device()
    if world_size() > 1 and dist.is_available() and not dist.is_initialized():
        kwargs = {"backend": dist_backend()}
        if dev.type != "cpu":
            kwargs["device_id"] = dev
        dist.init_process_group(**kwargs)
    return dev


def cleanup():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# Select this process's device on import (no-op on CPU or with a single visible device and rank 0)
if device_type() != "cpu":
    try:
        if device_count() > local_rank():
            set_device(local_rank())
    except Exception:   # never fail an import over this
        pass
