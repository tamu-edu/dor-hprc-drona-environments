#!/bin/bash
# "PyTorch software" dropdown: the site's shared PyTorch venvs for the selected accelerator
# (site/<cluster>.json), the user's and their groups' ModuLair
# venvs, venvs used before by path, and "Other". Param: GPU.
cd "$(dirname "$0")" || exit 1
python3 ./torch_venvs.py
