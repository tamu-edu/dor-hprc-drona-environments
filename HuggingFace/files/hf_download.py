#!/usr/bin/env python3
"""Download a model or dataset from the Hugging Face Hub into a folder (Python 3.6+, standard library only, so it
needs no virtual environment or modules).

Reads config.json next to the job script:
    {"repo_type": "model" | "dataset", "repo_id": "org/name", "revision": "main",
     "local_dir": "$SCRATCH/huggingface/models/org/name", "allow_patterns": ["*.json", ...] or [],
     "ignore_patterns": ["*.bin", ...] or [],   optional: files to skip (Inference skips duplicate weight formats)
     "force": true}                             optional: fetch every file again, also the complete ones
Environment variables in local_dir are expanded. Gated and private repos use HF_TOKEN or the token saved by
`hf auth login`; it is sent to the Hub only. When the download is complete, it is recorded in
~/.drona/huggingface/{models,datasets}.json, which the forms read to list your downloads.

Every file is checked against the Hub's checksum. Running it again resumes: complete files are kept, a partly
downloaded file goes on where it stopped. Partial files and the list of checked files are in <local_dir>/.cache/drona.
With "force", an old file stays in place until its new copy is complete and checked. A forced download that stopped goes
on where it was when it is run again (force.json in the same folder lists the files it has fetched).
"""
import concurrent.futures
import datetime
import fnmatch
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HUB = "https://huggingface.co"
RECORDS_DIR = os.path.join(os.path.expanduser("~"), ".drona", "huggingface")
CHUNK = 4 * 1024 * 1024
TIMEOUT = 60        # seconds without any data
TRIES = 6           # per file, in a row without progress
PROGRESS = 5        # seconds between progress lines


def say(text):
    print(text)
    sys.stdout.flush()


def human(n):
    return "%.2f GB" % (n / 1024.0 ** 3) if n >= 1024 ** 3 else "%.1f MB" % (n / 1024.0 ** 2)


def folder_size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def record(cfg, local_dir, size):
    """Add or replace the entry for this folder in the records file (atomic write)."""
    os.makedirs(RECORDS_DIR, exist_ok=True)
    path = os.path.join(RECORDS_DIR, "models.json" if cfg["repo_type"] == "model" else "datasets.json")
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        data = {}
    items = [i for i in data.get("downloads", []) if i.get("path") != local_dir]
    items.append({
        "repo_id": cfg["repo_id"],
        "revision": cfg.get("revision") or "main",
        "path": local_dir,
        "size": size,
        "patterns": cfg.get("allow_patterns") or [],
        "skipped": cfg.get("ignore_patterns") or [],
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "job_dir": os.getcwd(),
        "job_id": os.environ.get("SLURM_JOB_ID", ""),
    })
    fd, tmp = tempfile.mkstemp(dir=RECORDS_DIR, prefix=".tmp-")
    with os.fdopen(fd, "w") as fh:
        json.dump({"downloads": items}, fh, indent=1)
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------- the Hub

def token():
    """HF_TOKEN, or the token file of `hf auth login`; "" for none."""
    if os.environ.get("HF_TOKEN", "").strip():
        return os.environ["HF_TOKEN"].strip()
    default = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "token")
    for path in (os.environ.get("HF_TOKEN_PATH"), os.path.join(os.environ.get("HF_HOME") or "", "token"), default):
        try:
            with open(path or "") as fh:
                return fh.read().strip()
        except OSError:
            continue
    return ""


class Redirect(urllib.request.HTTPRedirectHandler):
    """Keeps the token on redirects within the Hub (renamed repos), never sends it to the file servers."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        auth = req.unredirected_hdrs.get("Authorization")
        if new is not None and auth and newurl.startswith(HUB + "/"):
            new.add_unredirected_header("Authorization", auth)
        return new


OPENER = urllib.request.build_opener(Redirect)


def hub_open(path, start=0):
    req = urllib.request.Request(HUB + path, headers={"User-Agent": "drona-huggingface-env"})
    if start:
        req.add_header("Range", "bytes=%d-" % start)
    if token():
        req.add_unredirected_header("Authorization", "Bearer " + token())
    return OPENER.open(req, timeout=TIMEOUT)


def repo_files(cfg):
    """(commit, files to download) of the repo."""
    path = "/api/%ss/%s/revision/%s?blobs=true" % (
        cfg["repo_type"], urllib.parse.quote(cfg["repo_id"], safe="/"),
        urllib.parse.quote(cfg.get("revision") or "main", safe=""))
    for attempt in range(1, 4):
        try:
            with hub_open(path) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                sys.exit("The Hub gives no access to %s %s, revision %s (%s). Check the name; for a gated or private "
                         "repo, accept its terms on the Hub page and log in (%s)."
                         % (cfg["repo_type"], cfg["repo_id"], cfg.get("revision") or "main", exc.code,
                            "your saved login was used" if token() else "no login was found"))
            problem = exc
        except (OSError, ValueError) as exc:
            problem = exc
        if attempt == 3:
            sys.exit("Could not reach the Hub: %s" % problem)
        time.sleep(3 * attempt)

    def matches(name, patterns):
        return any(fnmatch.fnmatch(name, p + "*" if p.endswith("/") else p) for p in patterns)

    files = []
    for f in info.get("siblings") or []:
        name = f["rfilename"]
        if name.startswith("/") or ".." in name.split("/"):
            sys.exit("The repo has a file with an unsafe name: %r" % name)
        if cfg.get("allow_patterns") and not matches(name, cfg["allow_patterns"]):
            continue
        if matches(name, cfg.get("ignore_patterns") or []):
            continue
        files.append(f)
    return info["sha"], files


# --------------------------------------------------------------------------- files

def checksum(f):
    """The Hub's checksum of a file: sha256 of large (LFS) files, the git id (sha1) of the others."""
    return (f.get("lfs") or {}).get("sha256") or f["blobId"]


def is_correct(path, f):
    size = os.path.getsize(path)
    if size != f["size"]:
        return False
    digest = hashlib.sha256() if f.get("lfs") else hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest() == checksum(f)


class Download:
    def __init__(self, cfg, local_dir, commit, files):
        self.base = "/%s%s/resolve/%s/" % ("datasets/" if cfg["repo_type"] == "dataset" else "",
                                            urllib.parse.quote(cfg["repo_id"], safe="/"), commit)
        self.dir, self.files, self.commit = local_dir, files, commit
        self.cache = os.path.join(local_dir, ".cache", "drona")
        os.makedirs(self.cache, exist_ok=True)
        self.total = sum(f["size"] for f in files)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.got = self.have = 0                     # bytes fetched now, bytes that were there
        self.checked_file = os.path.join(self.cache, "checked.json")
        try:
            with open(self.checked_file) as fh:
                self.checked = json.load(fh)         # name -> [checksum, size, mtime]
        except (OSError, ValueError):
            self.checked = {}
        self.force_file = os.path.join(self.cache, "force.json")
        self.forced = self.start_force() if cfg.get("force") else None   # None: keep complete files

    def start_force(self):
        """Names that this forced download has fetched already: those of an earlier try that stopped, else none."""
        try:
            with open(self.force_file) as fh:
                state = json.load(fh)
            if state["commit"] == self.commit:
                say("  going on with the forced download that stopped; %d files are done" % len(state["done"]))
                return set(state["done"])
        except (OSError, ValueError, KeyError):
            pass
        for f in self.files:                         # parts of an earlier, normal download
            if os.path.exists(self.part(f)):
                os.remove(self.part(f))
        self.save_force([])
        return set()

    def save_force(self, done):
        tmp = self.force_file + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"commit": self.commit, "done": sorted(done)}, fh)
        os.replace(tmp, self.force_file)

    def part(self, f):
        # the name is part of it: two files of a repo can have the same content
        return os.path.join(self.cache, "%s-%s.part" % (
            checksum(f)[:40], hashlib.sha1(f["rfilename"].encode("utf-8")).hexdigest()[:8]))

    def mark(self, f, path):
        st = os.stat(path)
        with self.lock:
            self.checked[f["rfilename"]] = [checksum(f), st.st_size, int(st.st_mtime)]
            tmp = self.checked_file + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(self.checked, fh)
            os.replace(tmp, self.checked_file)
            if self.forced is not None:
                self.forced.add(f["rfilename"])
                self.save_force(self.forced)

    def complete(self, f, path):
        """The file is there and is the Hub's version. Checked before and unchanged: not read again."""
        if not os.path.isfile(path) or (self.forced is not None and f["rfilename"] not in self.forced):
            return False
        st = os.stat(path)
        if self.checked.get(f["rfilename"]) == [checksum(f), st.st_size, int(st.st_mtime)]:
            return True
        if is_correct(path, f):
            self.mark(f, path)
            return True
        return False

    def fetch(self, f):
        """Download one file (or keep it)."""
        if self.stop.is_set():
            return
        name = f["rfilename"]
        target = os.path.join(self.dir, name)
        if self.complete(f, target):
            with self.lock:
                self.have += f["size"]
            return
        part = self.part(f)
        start = os.path.getsize(part) if os.path.exists(part) else 0
        if start > f["size"]:
            os.remove(part)
            start = 0
        with self.lock:
            self.have += start
        tries = corrupt = 0
        while True:
            try:
                if start < f["size"] or not os.path.exists(part):
                    self.read(f, part, start)
                if os.path.getsize(part) < f["size"]:
                    raise OSError("the connection was closed early")
                if is_correct(part, f):
                    break
                corrupt += 1
                os.remove(part)
                if corrupt > 1:
                    raise RuntimeError("%s: the checksum is wrong, twice" % name)
                say("  %s: wrong checksum, downloading it again" % name)
                self.count(-f["size"])
                start = 0
                continue
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 404):
                    raise RuntimeError("%s: the Hub answered %s (gated repo: accept its terms on the Hub page and "
                                       "log in)" % (name, exc.code))
                problem = exc
            except OSError as exc:                   # network; a full disk is not worth another try
                if exc.errno in (28, 122):
                    raise RuntimeError("%s: no space left (disk or quota)" % name)
                problem = exc
            except Exception as exc:                 # noqa: BLE001  http.client errors
                if isinstance(exc, RuntimeError):
                    raise
                problem = exc
            if self.stop.is_set():
                return
            now = os.path.getsize(part) if os.path.exists(part) else 0
            tries = 1 if now > start else tries + 1
            start = now
            if tries >= TRIES:
                raise RuntimeError("%s: %s" % (name, problem))
            self.stop.wait(min(2 ** tries, 30))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        os.replace(part, target)
        self.mark(f, target)

    def count(self, n):
        with self.lock:
            self.got += n

    def read(self, f, part, start):
        with hub_open(self.base + urllib.parse.quote(f["rfilename"], safe="/"), start) as resp:
            if start and resp.getcode() != 206:      # the server sends the whole file
                self.count(-start)
                start = 0
            with open(part, "ab" if start else "wb") as out:
                while not self.stop.is_set():
                    block = resp.read(CHUNK)
                    if not block:
                        break
                    out.write(block)
                    self.count(len(block))

    def progress(self, t0):
        while not self.stop.wait(PROGRESS):
            done = self.have + self.got
            say("  %s of %s (%d%%), %.0f MB/s" % (human(done), human(self.total), 100 * done // max(self.total, 1),
                                                  self.got / 1024.0 ** 2 / max(time.time() - t0, 1)))

    def run(self, workers):
        t0 = time.time()
        threading.Thread(target=self.progress, args=(t0,), daemon=True).start()
        pool = concurrent.futures.ThreadPoolExecutor(workers)
        problem = None
        try:
            for done in concurrent.futures.as_completed([pool.submit(self.fetch, f) for f in self.files]):
                try:
                    done.result()
                except Exception as exc:             # noqa: BLE001  the first problem stops the others
                    problem = problem or exc
                    self.stop.set()
        finally:
            self.stop.set()
            pool.shutdown()
        if problem:
            sys.exit("The download failed: %s" % problem)
        if os.path.exists(self.force_file):
            os.remove(self.force_file)
        say("Fetched %s in %.0f s; the rest was already there." % (human(self.got), time.time() - t0)
            if self.have else "Fetched %s in %.0f s." % (human(self.got), time.time() - t0))


def main():
    with open(sys.argv[1] if len(sys.argv) > 1 else "config.json") as fh:
        cfg = json.load(fh)
    local_dir = os.path.expanduser(os.path.expandvars(cfg["local_dir"]))
    if "$" in local_dir:
        sys.exit("local_dir in the config has a variable that is not set on this node: %s" % local_dir)
    local_dir = os.path.abspath(local_dir)

    say("Downloading %s %s (revision %s)" % (cfg["repo_type"], cfg["repo_id"], cfg.get("revision") or "main"))
    say("  into  %s" % local_dir)
    if cfg.get("allow_patterns"):
        say("  only  %s" % " ".join(cfg["allow_patterns"]))
    if cfg.get("ignore_patterns"):
        say("  skip  %s" % " ".join(cfg["ignore_patterns"]))
    if cfg.get("force"):
        say("  everything again, also files that are complete")
    commit, files = repo_files(cfg)
    if not files:
        sys.exit("The repo has no files%s." % (" that match" if cfg.get("allow_patterns") else ""))
    say("  %d files, %s" % (len(files), human(sum(f["size"] for f in files))))
    os.makedirs(local_dir, exist_ok=True)
    # without a job it runs on a shared node: 2 files at a time
    Download(cfg, local_dir, commit, files).run(min(max(int(os.environ.get("SLURM_CPUS_PER_TASK") or 2), 1), 8))
    size = folder_size(local_dir)
    path = record(cfg, local_dir, size)
    say("Done: %s in %s" % (human(size), local_dir))
    say("Recorded in %s; Inference and Fine-tune list it under your downloads." % path)


if __name__ == "__main__":
    main()
