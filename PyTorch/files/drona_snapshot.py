#!/usr/bin/env python3
"""Copy a project folder into the run (<run>/code) at submit, so the job runs a fixed copy of the code.

    python3 drona_snapshot.py <project dir> <run>/code

- Files already in <run>/code are kept: these are the adapted files Drona wrote there from the preview.
- Skipped: version control, caches and virtual environments (.git, __pycache__, venv, .venv, ...).
- Linked instead of copied (the run still finds them at the same relative path, nothing is duplicated):
  large files (> 20 MB), data folders by name (data, datasets, dataset, cache), and folders without any
  .py file that are big (> 2000 entries or > 200 MB).
- Output folders by name (checkpoints, outputs, runs, logs, wandb, results, ...) start empty, so each
  run's outputs stay in its own workflow directory and the project is not written to.
- Writes <run>/code/.drona_snapshot.txt: what was copied, linked and skipped.
Python 3.6+, standard library only.
"""
import os
import shutil
import sys

SKIP_DIRS = {".git", ".hg", ".svn", "__pycache__", ".ipynb_checkpoints", ".mypy_cache", ".pytest_cache",
             ".tox", ".venv", "venv", "env", ".env", ".idea", ".vscode", "node_modules", ".drona"}
LINK_DIRS = {"data", "datasets", "dataset", "cache", ".cache"}           # inputs: linked, shared
OUTPUT_DIRS = {"checkpoints", "ckpt", "outputs", "output", "runs", "logs", "wandb", "mlruns",
               "lightning_logs", "results"}                              # outputs: empty in each run
BIG_FILE = 20 * 2**20
BIG_DIR_ENTRIES = 2000
BIG_DIR_BYTES = 200 * 2**20


def dir_is_data(path):
    """True for a folder without .py files that is big; stops counting early."""
    entries, size = 0, 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if f.endswith(".py"):
                return False
            entries += 1
            try:
                size += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
        entries += len(dirs)
        if entries > BIG_DIR_ENTRIES or size > BIG_DIR_BYTES:
            return True
    return False


def link(src, dst, log, why):
    if os.path.lexists(dst):
        return
    os.symlink(src, dst)
    log.append("linked  %s  (%s)" % (os.path.relpath(dst, DST_ROOT), why))


DST_ROOT = "."


def snapshot(src_root, dst_root):
    global DST_ROOT
    DST_ROOT = dst_root
    src_root = os.path.realpath(src_root)
    os.makedirs(dst_root, exist_ok=True)
    log, copied = [], 0
    for root, dirs, files in os.walk(src_root):
        rel = os.path.relpath(root, src_root)
        rel = "" if rel == "." else rel
        out = os.path.join(dst_root, rel) if rel else dst_root
        keep = []
        for d in sorted(dirs):
            s, t = os.path.join(root, d), os.path.join(out, d)
            if d in SKIP_DIRS:
                log.append("skipped %s/" % os.path.join(rel, d))
            elif os.path.islink(s):
                link(os.path.realpath(s), t, log, "symlink in project")
            elif d.lower() in LINK_DIRS:
                link(s, t, log, "data folder")
            elif d.lower() in OUTPUT_DIRS:
                os.makedirs(t, exist_ok=True)
                log.append("empty   %s/  (output folder: this run's outputs stay in the run)" % os.path.join(rel, d))
            elif dir_is_data(s):
                link(s, t, log, "large folder without .py files")
            else:
                keep.append(d)
        dirs[:] = keep
        os.makedirs(out, exist_ok=True)
        for f in sorted(files):
            s, t = os.path.join(root, f), os.path.join(out, f)
            if os.path.lexists(t):
                if not os.path.islink(t):
                    log.append("kept    %s  (adapted by Drona)" % os.path.join(rel, f))
                continue
            try:
                if os.path.islink(s) or os.path.getsize(s) > BIG_FILE:
                    link(os.path.realpath(s), t, log, "large file" if not os.path.islink(s) else "symlink in project")
                else:
                    shutil.copy2(s, t)
                    copied += 1
            except OSError as e:
                log.append("FAILED  %s  (%s)" % (os.path.join(rel, f), e))
    with open(os.path.join(dst_root, ".drona_snapshot.txt"), "w") as fh:
        fh.write("Snapshot of %s\n%d files copied\n" % (src_root, copied))
        fh.write("\n".join(log) + "\n")
    return copied, log


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: drona_snapshot.py <project dir> <run>/code")
    if not os.path.isdir(sys.argv[1]):
        sys.exit("drona_snapshot: project folder not found: " + sys.argv[1])
    n, log = snapshot(sys.argv[1], sys.argv[2])
    print("Code snapshot: %d files copied from %s, %d linked/skipped/kept (see code/.drona_snapshot.txt)"
          % (n, sys.argv[1], len(log)))
