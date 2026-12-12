#!/bin/bash
# "Software" dropdown: Automatic, then the site's shared venvs with Hugging Face libraries (site/<cluster>.json), the
# user's and their groups' ModuLair venvs, and "Other". Params: WORKFLOW (labels name what is missing; complete ones
# first), GPU (the accelerator: only environments with a fitting PyTorch are listed).
cd "$(dirname "$0")" || exit 1
python3 ./hf_venvs.py
