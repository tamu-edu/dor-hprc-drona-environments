#!/usr/bin/env python3
"""Write the AlphaFast site file for this cluster (admin task).

AlphaFast is AlphaFold 3 with the MSA search on the GPU (MMseqs2-GPU). The environment only works
on clusters with a site file:

    ../alphafast/<cluster>.json
    {"sif": ".../alphafast_2026.05.04.sif",          pinned image (symlink resolved); .sif runs with
                                                      Singularity, .sqfs with srun and the Pyxis plugin
     "db": ".../2026.03.23",                           pinned database directory
     "mmseqs_db": ".../2026.03.23/mmseqs",              MMseqs2 GPU databases
     "sif_dir": "...", "db_dir": "...",                where they were found (for a re-run)
     "mem": "240G",                                    optional: memory for the first GPU (default 128G)
     "mem_next": "64G",                                optional: memory for every next GPU (default 64G)
     "cpus_per_gpu": 16,                               optional: CPU cores per GPU (default 16)
     "slurm": "--qos=standard",                        optional: sbatch options every job needs here
     "generated": "2026-12-04"}

First run on a cluster (the two directories where AlphaFast is installed):

    ./generate_alphafast_site.py --sif-dir /path/to/containers/alphafast --db-dir /path/to/alphafast

--sif-dir: a "alphafast.sif" or "alphafast.sqfs" symlink is followed to its dated image; without it
the newest alphafast*.sif or .sqfs is taken. --db-dir: a "db" or "latest" symlink is followed;
without it the newest directory with an mmseqs/ subdirectory. Or give exact paths with --sif / --db.

Later runs (after a new image or database is installed) need no options: the directories are
read from the existing file. The new paths are pinned, so running workflows are not affected
until the file is rewritten. -n prints the result and writes nothing.

--mem, --mem-next, --cpus-per-gpu and --slurm set the optional keys; they are kept on later runs, and
the value "default" removes one. A value that starts with "-" needs "=": --slurm=--qos=standard.

Cluster name: --cluster, else DRONA_CLUSTER; it must match cluster_name in Drona's config.yml.
Python 3.6 compatible, stdlib only.
"""
import argparse
import re
import datetime
import glob
import json
import os
import sys
import tempfile

# Optional keys: pattern of the value, example
OPTIONAL = {"mem": (r"[0-9]+G", "240G"), "mem_next": (r"[0-9]+G", "64G"), "cpus_per_gpu": (r"[1-9][0-9]*", "16"),
            "slurm": (r"--[\w.,:=/ -]+", "--qos=standard")}

HERE = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.join(os.path.dirname(HERE), "alphafast")


def fail(msg):
    sys.exit("error: " + msg)


def cluster_name(arg):
    """--cluster, else DRONA_CLUSTER: the cluster_name in Drona's config.yml (the file name the form looks up)."""
    name = (arg or os.environ.get("DRONA_CLUSTER", "")).strip()
    if not name:
        fail("cluster name unknown: give --cluster NAME (cluster_name in Drona's config.yml) or set DRONA_CLUSTER")
    return name.lower()


def newest(paths):
    return max(paths, key=os.path.getmtime) if paths else None


def find_sif(sif_dir):
    for name in ("alphafast.sif", "alphafast.sqfs"):
        link = os.path.join(sif_dir, name)
        if os.path.exists(link):
            return os.path.realpath(link)
    found = newest([p for end in ("sif", "sqfs") for p in glob.glob(os.path.join(sif_dir, "alphafast*." + end))
                    if os.path.isfile(p)])
    return os.path.realpath(found) if found else None


def find_db(db_dir):
    for name in ("db", "latest"):
        link = os.path.join(db_dir, name)
        if os.path.exists(link):
            return os.path.realpath(link)
    found = newest([d for d in glob.glob(os.path.join(db_dir, "*")) if os.path.isdir(os.path.join(d, "mmseqs"))])
    return os.path.realpath(found) if found else None


def main():
    ap = argparse.ArgumentParser(description="Write ../alphafast/<cluster>.json (AlphaFast image + databases).")
    ap.add_argument("--sif-dir", help="directory with the AlphaFast image(s)")
    ap.add_argument("--db-dir", help="directory with the AlphaFast database version(s)")
    ap.add_argument("--sif", help="exact image file (instead of --sif-dir)")
    ap.add_argument("--db", help="exact database directory (instead of --db-dir)")
    ap.add_argument("--cluster", help="cluster_name in Drona's config.yml (default: DRONA_CLUSTER)")
    ap.add_argument("--mem", help="memory for the first GPU, e.g. 240G (default 128G)")
    ap.add_argument("--mem-next", help="memory for every next GPU of a job (default 64G)")
    ap.add_argument("--cpus-per-gpu", help="CPU cores per GPU (default 16)")
    ap.add_argument("--slurm", help="sbatch options every job needs here, e.g. --slurm=--qos=standard")
    ap.add_argument("-n", "--dry-run", action="store_true", help="print the result, write nothing")
    a = ap.parse_args()

    cluster = cluster_name(a.cluster)
    target = os.path.join(SITE_DIR, cluster + ".json")
    old = {}
    if os.path.isfile(target):
        try:
            with open(target) as f:
                old = json.load(f)
        except ValueError:
            print("warning: %s is not valid JSON; it will be replaced" % target)

    sif_dir = a.sif_dir or old.get("sif_dir")
    db_dir = a.db_dir or old.get("db_dir")
    sif = os.path.realpath(a.sif) if a.sif else (find_sif(sif_dir) if sif_dir else None)
    db = os.path.realpath(a.db) if a.db else (find_db(db_dir) if db_dir else None)
    if not sif:
        fail("no AlphaFast image found (give --sif-dir or --sif)")
    if not db:
        fail("no AlphaFast database directory found (give --db-dir or --db)")
    if not os.path.isfile(sif):
        fail("image not found: " + sif)
    mmseqs = os.path.join(db, "mmseqs")
    if not os.path.isdir(mmseqs):
        fail("no mmseqs/ directory in " + db + " (MMseqs2 GPU databases)")
    if not glob.glob(os.path.join(db, "mmcif_files")):
        print("warning: no mmcif_files/ in %s (template search needs it)" % db)

    new = {"sif": sif, "db": db, "mmseqs_db": mmseqs,
           "sif_dir": os.path.realpath(sif_dir) if sif_dir else os.path.dirname(sif),
           "db_dir": os.path.realpath(db_dir) if db_dir else os.path.dirname(db),
           "generated": datetime.date.today().isoformat()}
    for key, (pattern, example) in OPTIONAL.items():
        given = getattr(a, key)
        value = str(given if given is not None else old.get(key) or "").strip()
        if value and value.lower() != "default":
            value = value.upper() if key.startswith("mem") else value
            if not re.match(pattern + "$", value):
                fail("%s: expected a value such as %s, got %s" % (key, example, value))
            new[key] = int(value) if key == "cpus_per_gpu" else value
        if old.get(key) != new.get(key):
            print("%s: %s -> %s" % (key, old.get(key) or "default", new.get(key) or "default"))
    for key in ("sif", "db"):
        if old.get(key) and old[key] != new[key]:
            print("%s: %s -> %s" % (key, old[key], new[key]))
        elif old.get(key):
            print("%s: unchanged (%s)" % (key, new[key]))
    text = json.dumps(new, indent=2) + "\n"
    if a.dry_run:
        print("would write %s:\n%s" % (target, text), end="")
        return
    os.makedirs(SITE_DIR, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=SITE_DIR, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, target)
    print("wrote %s" % target)


if __name__ == "__main__":
    main()
