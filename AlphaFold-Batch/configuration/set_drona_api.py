#!/usr/bin/env python3
"""Set which Drona this copy of the environment is for (admin task). TEMPORARY, see below.

  ./set_drona_api.py            show the setting
  ./set_drona_api.py 2.0        for a cluster where Drona is still on environment API 2.0
  ./set_drona_api.py 2.3        back to normal, after Drona is updated

The environment is written for API 2.3. With 2.0:
  - the GPU types and accounts come from drona-api-2.0/ (copied into the environment) instead of Drona
  - the Manage page has no job STATUS card (waiting: expected start; ended: how the job ended)
  - Rerun and Recreate are only at the bottom of the Manage page, where Drona 2.0 has them
  - manifest.yml asks for Drona >=2.0
Everything else is the same. The check is all or nothing: when a file does not look as expected, nothing is changed.

When no cluster is on 2.0 any more: set every copy to 2.3, then delete this script and drona-api-2.0/.
Python 3.6 compatible, stdlib only.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.dirname(HERE)
OLD_FILES = os.path.join(HERE, "drona-api-2.0")

# File -> [(text for 2.3, text for 2.0)]
CHANGES = {
    "manifest.yml": [('requires_drona: ">=2.3"', 'requires_drona: ">=2.0"')],
    "schemas/create.schema.json": [('"retriever": "drona_slurm_gpu_types.sh"',
                                     '"retriever": "retrievers/gpu_types_api20.sh"')],
    "retrievers/retrieve_rerun_gpus": [('"$DRONA_RUNTIME_DIR/schedulers/slurm/retrievers/drona_slurm_gpu_types.sh"',
                                        './gpu_types_api20.sh')],
    "schemas/manage.schema.json": [('''  "run_again": {
    "$ref": "$DRONA_RUNTIME_DIR/forms/drona_manage_actions.json#/drona_runAgainBar"
  },
  "slurmPanel": {''', '''  "slurmPanel": {'''), ('''  "job_pending": {
    "$ref": "$DRONA_RUNTIME_DIR/forms/drona_info_pending.json#/drona_pending_section"
  },
  "job_outcome": {
    "$ref": "$DRONA_RUNTIME_DIR/forms/drona_info_outcome.json#/drona_outcome_section"
  },
  "job_resources": {''', '''  "job_resources": {''')],
}
# Only with 2.0: file in drona-api-2.0/ -> place in the environment
COPIES = {"gpu_types_api20.sh": "retrievers/gpu_types_api20.sh", "list_accounts": "list_accounts"}


def read(path):
    with open(os.path.join(ENV, path)) as f:
        return f.read()


def setting():
    return "2.0" if CHANGES["manifest.yml"][0][1] in read("manifest.yml") else "2.3"


def main():
    now = setting()
    if len(sys.argv) == 1:
        print("This copy is set for Drona environment API %s" % now)
        return
    if len(sys.argv) != 2 or sys.argv[1] not in ("2.0", "2.3"):
        sys.exit(__doc__)
    want = sys.argv[1]
    if want == now:
        print("Already set for Drona environment API %s" % want)
        return
    texts = {}
    for path, changes in CHANGES.items():
        texts[path] = read(path)
        for new, old in changes:
            before, after = (new, old) if want == "2.0" else (old, new)
            if texts[path].count(before) != 1:
                sys.exit("error: %s does not look as expected; nothing is changed" % path)
            texts[path] = texts[path].replace(before, after)
    for name, place in COPIES.items():
        place = os.path.join(ENV, place)
        if want == "2.0":
            shutil.copy(os.path.join(OLD_FILES, name), place)
        elif os.path.exists(place):
            os.remove(place)
    for path, text in texts.items():
        with open(os.path.join(ENV, path), "w") as f:     # same file, so its permissions stay
            f.write(text)
    print("Set for Drona environment API %s (was %s)" % (want, now))


if __name__ == "__main__":
    main()
