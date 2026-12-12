#!/bin/bash
# First three rows of the training data (SOURCE, LOCAL, REPO, FILE, SUBSET, SPLIT): HTML
cd "$(dirname "$0")" || exit 1
python3 ./hf_dataset_sample.py
