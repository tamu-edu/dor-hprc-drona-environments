#!/bin/bash
# Card of the chosen dataset (REPO): HTML
cd "$(dirname "$0")" || exit 1
python3 ./hf_hub.py card dataset
