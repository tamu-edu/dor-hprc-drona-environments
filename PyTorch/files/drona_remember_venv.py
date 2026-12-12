#!/usr/bin/env python3
"""Remember the PyTorch software a job was submitted with, so the form's PyTorch software list shows it first
(and selects it) next time. Called by the driver at submit:

    python3 drona_remember_venv.py <venv dir> | site:<activate path> | modulair:<venv name>

The list is ~/.drona/pytorch/venvs.json: {"venvs": ["modulair:myenv", "/path/a", "site:/sw/.../bin/activate"]},
last used first; a plain path is a venv chosen through "Other: path". Only these names are kept; nothing is moved
or changed. Remove a line (or the file) to forget an environment.
Never fails the submit. Python 3.6+, standard library only.
"""
import json
import os
import sys

RECORD = os.path.join(os.path.expanduser("~"), ".drona", "pytorch", "venvs.json")
MAX_ENTRIES = 20


def remember(choice, record=RECORD):
    if not choice.startswith(("site:", "modulair:")):
        choice = os.path.abspath(choice)
        if not os.path.isfile(os.path.join(choice, "bin", "activate")):
            return
    known = []
    if os.path.isfile(record):
        with open(record) as fh:
            known = [p for p in json.load(fh)["venvs"] if isinstance(p, str)]
    os.makedirs(os.path.dirname(record), exist_ok=True)
    tmp = "%s.%d" % (record, os.getpid())
    with open(tmp, "w") as fh:
        json.dump({"venvs": ([choice] + [p for p in known if p != choice])[:MAX_ENTRIES]}, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, record)


if __name__ == "__main__":
    try:
        remember(sys.argv[1])
    except Exception as e:   # only a convenience: the job is submitted anyway
        print("Note: could not add the environment to your PyTorch software list: %r" % e, file=sys.stderr)
