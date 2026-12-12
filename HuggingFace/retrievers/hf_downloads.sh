#!/bin/bash
# The user's downloaded models and datasets: HTML
cd "$(dirname "$0")" || exit 1
python3 ./hf_hub.py downloads
