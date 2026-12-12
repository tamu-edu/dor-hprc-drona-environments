#!/bin/bash
# Dropdown of the user's downloaded datasets (value: folder): JSON
cd "$(dirname "$0")" || exit 1
python3 ./hf_hub.py options dataset
