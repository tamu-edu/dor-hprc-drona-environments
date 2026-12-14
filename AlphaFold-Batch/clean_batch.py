#!/usr/bin/env python3
"""Remove the search results of the finished predictions of a batch (Manage "FREE UP SPACE" card).

    clean_batch.py <workflow dir> [--list]

Removed: output/<name>/<name>_data.json (alignments and templates), only when the prediction is finished. Failed and
unfinished predictions keep theirs, so Continue does not search them again.
Kept: structures, scores, results.csv, results.zip, inputs and logs. The Manage page does not read the removed files.
.drona/batch_cleaned records the date and the space freed. --list prints what would be removed as JSON.
Python 3.6 compatible, standard library only.
"""
import json
import os
import sys
import time

MARKER = os.path.join(".drona", "batch_cleaned")
# What run_batch.py needs to see a prediction as finished (read_scores)
FINISHED = ("_model.cif", "_ranking_scores.csv", "_summary_confidences.json")


def targets(location):
    """[(path, bytes)] of the files to remove."""
    output = os.path.join(os.path.realpath(location), "output")
    found = []
    for name in sorted(os.listdir(output)) if os.path.isdir(output) else []:
        base = os.path.join(output, name, name)
        path = base + "_data.json"
        if os.path.islink(os.path.join(output, name)) or not os.path.isfile(path):
            continue
        if all(os.path.isfile(base + end) and os.path.getsize(base + end) for end in FINISHED):
            found.append((path, os.lstat(path).st_size))
    return found


def cleaned(location):
    """The marker of earlier clean-ups: {"date", "bytes"}, or {}."""
    try:
        with open(os.path.join(location, MARKER)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def main(argv):
    if len(argv) < 2:
        print("usage: clean_batch.py <workflow dir> [--list]")
        return 2
    location = argv[1]
    found = targets(location)
    if "--list" in argv:
        print(json.dumps({"files": [[os.path.relpath(p, os.path.realpath(location)), s] for p, s in found],
                          "bytes": sum(s for _, s in found)}))
        return 0
    if not found:
        print("Nothing to remove.")
        return 0
    freed = removed = 0
    for path, size in found:
        try:
            os.remove(path)
            freed, removed = freed + size, removed + 1
        except OSError as e:
            print("could not remove %s: %s" % (path, e.strerror or e))
    if removed:
        total = (cleaned(location).get("bytes") or 0) + freed
        os.makedirs(os.path.join(location, ".drona"), exist_ok=True)
        with open(os.path.join(location, MARKER), "w") as f:
            json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "bytes": total}, f)
    print("Removed the search results of %d predictions, %.1f MB" % (removed, freed / 1e6))
    return 0 if removed == len(found) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
