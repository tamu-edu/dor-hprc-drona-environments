#!/bin/bash
# Hub search of the model field (SEARCH_QUERY): JSON options
cd "$(dirname "$0")" || exit 1
python3 ./hf_hub.py search model
