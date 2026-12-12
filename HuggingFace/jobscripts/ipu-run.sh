#!/bin/bash
# Runs on an IPU node (no batch system), started by the driver through hf_ipu_run.py. Output: ipu/run.log
[[ -n "$POPLAR_SDK_ENABLED" ]] || [IPU_SETUP]

# Software for IPU, yours, made once: PopTorch from the node, and the last transformers version for its Python 3.8
venv="[IPU_VENV]"
if [[ ! -f "$venv/ready" ]]; then
    mkdir -p "$(dirname "$venv")" || exit 1
    if mkdir "$venv.lock" 2>/dev/null; then
        trap 'rmdir "$venv.lock" 2>/dev/null' EXIT
        echo "Installing the IPU software in $venv (only the first time, some minutes)"
        virtualenv -q -p python3 --clear "$venv" && source "$venv/bin/activate" &&
            pip install -q "$POPLAR_SDK_ENABLED"/../poptorch-*-linux_x86_64.whl &&
            pip install -q --only-binary=:all: transformers==4.46.3 "datasets<2.15" "dill<0.3.8" "multiprocess<0.70.16" \
                "numpy<1.24" "pandas<2.1" "pyarrow<15" sentencepiece protobuf &&
            touch "$venv/ready" || { echo "The installation failed, see above."; exit 1; }
        rmdir "$venv.lock"
    else
        echo "Waiting: another run installs the IPU software (if none does, delete $venv.lock)"
        while [[ -d "$venv.lock" ]]; do sleep 5; done
        [[ -f "$venv/ready" ]] || { echo "That installation failed; run again."; exit 1; }
    fi
fi
source "$venv/bin/activate"

export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore POPTORCH_LOG_LEVEL=ERR
export HF_IPU_CACHE="[IPU_CACHE]"   # compiled models: a run with the same model type, length and batch size starts faster
if [[ -z "$HF_HOME" ]]; then
    export HF_HOME="[HF_HOME_DEFAULT]"
fi
if [[ ! -s "$HF_HOME/ipu_model_types.txt" ]]; then   # the form checks a model against this list
    mkdir -p "$HF_HOME"
    python -c "from transformers import CONFIG_MAPPING; print(*CONFIG_MAPPING.keys())" > "$HF_HOME/ipu_model_types.txt"
fi

[RUN_INFERENCE]
