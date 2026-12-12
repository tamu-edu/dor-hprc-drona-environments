#!/usr/bin/env python3
"""Write the AlphaFast site file for this cluster (admin task).

AlphaFast is AlphaFold 3 with the MSA search on the GPU (MMseqs2-GPU). The form's
"MSA search: Fast (GPU)" option only works on clusters with a site file:

    ../alphafast/<cluster>.json
    {"sif": ".../alphafast_2026.05.04.sif",          pinned image (symlink resolved)
     "db": ".../2026.03.23",                           pinned database directory
     "mmseqs_db": ".../2026.03.23/mmseqs",              MMseqs2 GPU databases
     "sif_dir": "...", "db_dir": "...",                where they were found (for a re-run)
     "mem": "240G",                                    optional: memory of the Fast GPU job (default 128G)
     "generated": "2026-12-04"}

First run on a cluster (the two directories where AlphaFast is installed):

    ./generate_alphafast_site.py --sif-dir /path/to/containers/alphafast --db-dir /path/to/alphafast

--sif-dir: a "alphafast.sif" symlink is followed to its dated image; without it the newest
alphafast*.sif is taken. --db-dir: a "db" symlink is followed; without it the newest
directory with an mmseqs/ subdirectory. Or give exact paths with --sif / --db.

Later runs (after a new image or database is installed) need no options: the directories are
read from the existing file. The new paths are pinned, so running workflows are not affected
until the file is rewritten. -n prints the result and writes nothing.

--mem sets the memory of the Fast GPU job on this cluster (e.g. 240G); kept on later runs;
--mem default removes it (back to 128G).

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
    link = os.path.join(sif_dir, "alphafast.sif")
    if os.path.exists(link):
        return os.path.realpath(link)
    found = newest([p for p in glob.glob(os.path.join(sif_dir, "alphafast*.sif")) if os.path.isfile(p)])
    return os.path.realpath(found) if found else None


def find_db(db_dir):
    link = os.path.join(db_dir, "db")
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
    ap.add_argument("--mem", help="memory of the Fast GPU job here, e.g. 240G (default 128G); 'default' removes it")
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
    mem = (a.mem if a.mem is not None else old.get("mem") or "").strip().upper()
    if mem and mem != "DEFAULT":
        if not re.match(r"^[0-9]+[KMGT]?$", mem):
            fail("--mem: expected a Slurm memory size such as 240G, got " + mem)
        new["mem"] = mem
    if old.get("mem", "") != new.get("mem", ""):
        print("mem: %s -> %s" % (old.get("mem") or "default (128G)", new.get("mem") or "default (128G)"))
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
