#!/bin/bash
# Drona PyTorch launcher: started once per node (srun --ntasks-per-node=1); runs torchrun with one
# process per local accelerator (one process on CPU-only nodes).
#   usage: drona_torch_launch.sh <entry point.py> [arguments ...]
# Set by the job script: DRONA_DEVICE (cuda|xpu|cpu), MASTER_ADDR, MASTER_PORT.
# Accelerator setup learned from tests on ACES (md-files/pytorch-tests, t1-t4):
#   NVIDIA: nothing extra (NCCL picks P2P/NVLink itself).
#   Intel PVC: oneCCL pins its worker threads to CPUs outside the job's allowed set unless
#   CCL_WORKER_AFFINITY names allowed CPUs (one per local process); without it DDP fails.
#   Also CCL_ZE_IPC_EXCHANGE=sockets (older oneCCL otherwise fails in DDP, see below).
set -u
ENTRY=$1; shift

count_list() { local IFS=,; set -- $1; echo $#; }

case "${DRONA_DEVICE:-cpu}" in
    cuda) NPROC=$(count_list "${CUDA_VISIBLE_DEVICES:-}") ;;
    xpu)  NPROC=$(count_list "${ZE_AFFINITY_MASK:-}") ;;
    *)    NPROC=1 ;;
esac
[ "${NPROC:-0}" -ge 1 ] 2>/dev/null || NPROC=1
# Devices PyTorch can actually use. Some nodes give the job N GPUs but fewer are usable (ACES 8-PVC
# nodes ac024/ac068 with GPUs other than 0,1: torch sees 1 of 2, 2026-12-05 t5/t6). Starting N processes
# would then crash in DDP ("device index out of range", oneCCL "open failed"), so start as many as usable.
if [ "${DRONA_DEVICE:-cpu}" != cpu ]; then
    USABLE=$(python3 -c "import torch; print(getattr(torch, '${DRONA_DEVICE}').device_count())" 2>/dev/null | tail -n 1)
    if [ -n "$USABLE" ] && [ "$USABLE" -lt "$NPROC" ] 2>/dev/null; then
        echo "[drona] WARNING: $(hostname): Slurm allocated $NPROC accelerators but PyTorch can use only $USABLE" \
             "(GPU_DEVICE_ORDINAL=${GPU_DEVICE_ORDINAL:-unset}, SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset})." \
             "This is a node configuration problem; please report it to the cluster administrators." >&2
        if [ "$USABLE" -lt 1 ]; then
            echo "[drona] ERROR: no usable ${DRONA_DEVICE} device on $(hostname)." >&2
            exit 1
        fi
        NPROC=$USABLE
    fi
fi
# DRONA_NPROC (job script): fewer processes, e.g. 1 for code without distributed training
if [ -n "${DRONA_NPROC:-}" ] && [ "$DRONA_NPROC" -lt "$NPROC" ] 2>/dev/null; then NPROC=$DRONA_NPROC; fi

ALLOWED=($(python3 -c "import os; print(*sorted(os.sched_getaffinity(0)))"))
if [ "${DRONA_DEVICE:-}" = xpu ] && [ -z "${CCL_WORKER_AFFINITY:-}" ]; then
    # the last NPROC allowed CPUs, one oneCCL worker per process
    AFF=""
    for ((i = 1; i <= NPROC; i++)); do AFF+="${AFF:+,}${ALLOWED[-i]}"; done
    export CCL_WORKER_AFFINITY=$AFF
fi
if [ "${DRONA_DEVICE:-}" = xpu ]; then
    # GPU memory handles between processes: older oneCCL (2021.15, torch 2.8 venvs) falls back to
    # "drmfd" exchange here (kernel has no pidfd) and fails with "open failed ... Operation not
    # permitted" (job 2477995); sockets works with every version.
    export CCL_ZE_IPC_EXCHANGE=${CCL_ZE_IPC_EXCHANGE:-sockets}
fi
# Threads per process: the node's allowed CPUs shared by its processes. Always set: sites often export
# OMP_NUM_THREADS=1 for everyone (ACES does), which would leave CPU-side work single-threaded.
# Override with DRONA_OMP_NUM_THREADS (e.g. in env.sh).
export OMP_NUM_THREADS=${DRONA_OMP_NUM_THREADS:-$(( ${#ALLOWED[@]} / NPROC > 0 ? ${#ALLOWED[@]} / NPROC : 1 ))}

NNODES=${SLURM_NNODES:-1}
echo "[drona] visible devices: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-unset}" \
     "ZE_FLAT_DEVICE_HIERARCHY=${ZE_FLAT_DEVICE_HIERARCHY:-unset} SLURM_STEP_GPUS=${SLURM_STEP_GPUS:-unset}"
echo "[drona] $(hostname): node ${SLURM_NODEID:-0} of $NNODES, device ${DRONA_DEVICE:-cpu}, $NPROC process(es)," \
     "OMP_NUM_THREADS=$OMP_NUM_THREADS${CCL_WORKER_AFFINITY:+, CCL_WORKER_AFFINITY=$CCL_WORKER_AFFINITY}"

if [ "$NNODES" -gt 1 ]; then
    exec torchrun --nnodes="$NNODES" --nproc_per_node="$NPROC" --node_rank="${SLURM_NODEID:-0}" \
        --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv_id="${SLURM_JOB_ID:-drona}" \
        "$ENTRY" "$@"
else
    exec torchrun --standalone --nproc_per_node="$NPROC" "$ENTRY" "$@"
fi
