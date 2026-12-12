#!/usr/bin/env python3
"""Run a folder of AlphaFold 3 inputs with AlphaFast on all GPUs of this job. Called by alphafold-batch.job.

Every GPU gets its own share of the inputs and works through it in parts of --part inputs: one search for all
different sequences of the part, then its predictions. So finished predictions are there early, and a job that runs out
of time loses at most the search of one part. What is finished is skipped: submit the job again to go on.

  <output>/<name>/            AlphaFold 3's files of one prediction (<name>_model.cif is the best model)
  results.csv                 the scores, best first
  results.zip                 results.csv with the best model and scores of every prediction (at the end)
  .drona/batch_status.json    state of every input, for the Manage page
  logs/<job>-gpu<N>-<part>-search.log, ...-predict.log    AlphaFast's own output

AlphaFast skips a prediction that fails. When the program itself stops, the prediction it was working on is marked
failed and the others go on. Exit 0: at least one prediction is there. Python 3.6 compatible, standard library only.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile

STATUS = ".drona/batch_status.json"
TIMINGS = "inference_timing.jsonl"
BUCKETS = (256, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)   # AlphaFold 3's sizes
POLL = 10
LIBS = "/.singularity.d/libs:/usr/local/cuda-12/targets/x86_64-linux/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"


def say(text):
    print("%s  %s" % (time.strftime("%H:%M:%S"), text), flush=True)


def output_name(name):
    """The folder name AlphaFold 3 makes of an input's name (as in make_inputs.py)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "", name.replace(" ", "_"))


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_text(path, text):
    """Write at once, so the Manage page never reads half a file."""
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def prediction_cost(residues, seeds):
    """Relative time of a prediction: it grows with AlphaFold's size step, a bit less than squared."""
    size = next((b for b in BUCKETS if residues <= b), residues)
    return seeds * (size / 256.0) ** 1.8


class Item:
    """One input: state is waiting, searching, predicting, done or failed."""

    def __init__(self, path):
        data = read_json(path) or {}
        self.path, self.title = path, str(data.get("name", ""))
        self.name = output_name(self.title)
        self.state, self.error, self.seconds, self.scores = "waiting", "", None, {}
        self.seeds = len(data.get("modelSeeds") or [1])
        self.residues, self.chains = 0, []
        for entry in data.get("sequences") or []:
            for value in entry.values():
                ids = value.get("id")
                ids = ids if isinstance(ids, list) else [ids]
                self.chains += ids
                self.residues += len(ids) * len(value.get("sequence") or "")
        self.cost = prediction_cost(self.residues, self.seeds)


class Batch:
    def __init__(self, args):
        self.a = args
        self.root = os.path.realpath(os.getcwd())
        self.output = os.path.join(self.root, args.output)
        self.job = os.environ.get("SLURM_JOB_ID", "0")
        info = read_json(os.path.join(self.root, ".drona", "batch.json")) or {}
        self.target, self.binds = info.get("target_chains") or [], info.get("binds") or []
        folder = os.path.join(self.root, args.inputs)
        self.gpus = []
        self.items = [Item(os.path.join(folder, f)) for f in sorted(os.listdir(folder)) if f.endswith(".json")]
        self.by_name = {i.name: i for i in self.items}
        self.lock = threading.RLock()
        self.started = time.time()
        self.timing_at = 0
        self.problem = ""
        for d in (self.output, os.path.join(self.root, "logs"), os.path.join(self.root, ".drona"), args.tmp):
            os.makedirs(d, exist_ok=True)

    # ---------------------------------------------------------------- results

    def data_json(self, item):
        return os.path.join(self.output, item.name, item.name + "_data.json")

    def read_scores(self, item):
        """Scores of the best model, {} when the prediction is not finished."""
        base = os.path.join(self.output, item.name, item.name)
        if not (os.path.isfile(base + "_model.cif") and os.path.isfile(base + "_ranking_scores.csv")):
            return {}
        data = read_json(base + "_summary_confidences.json")
        if not data:
            return {}
        out = {k: data.get(k) for k in ("iptm", "ptm", "ranking_score", "fraction_disordered", "has_clash")}
        pairs = data.get("chain_pair_iptm") or []
        if self.target and len(pairs) == len(item.chains):   # chains in the order of the input
            a = [i for i, c in enumerate(item.chains) if c in self.target]
            b = [i for i, c in enumerate(item.chains) if c not in self.target]
            values = [pairs[i][j] for i in a for j in b if pairs[i][j] is not None]
            out["target_iptm"] = max(values) if values else None
        return out

    def ranked(self):
        key = "target_iptm" if self.target else "ranking_score"
        done = [i for i in self.items if i.state == "done"]
        return sorted(done, key=lambda i: (-(i.scores.get(key) if i.scores.get(key) is not None else -1e9),
                                           -(i.scores.get("ranking_score") or 0), i.name))

    def save(self):
        """batch_status.json and results.csv"""
        with self.lock:
            ranked = self.ranked()
            rest = [i for i in self.items if i.state != "done"]
            write_text(os.path.join(self.root, STATUS), json.dumps({
                "job": self.job, "started": self.started, "updated": time.time(), "target": self.target,
                "gpus": len(self.gpus), "problem": self.problem, "total": len(self.items),
                "items": [dict(i.scores, name=i.name, state=i.state, residues=i.residues, seeds=i.seeds,
                               cost=round(i.cost, 3), seconds=i.seconds, error=i.error) for i in ranked + rest]}))
            columns = (["target_iptm"] if self.target else []) + ["iptm", "ptm", "ranking_score", "fraction_disordered",
                                                                  "has_clash"]
            path = os.path.join(self.root, "results.csv")
            with open(path + ".tmp", "w", newline="") as f:
                out = csv.writer(f)
                out.writerow(["rank", "name"] + columns + ["residues", "seeds", "model"])
                for rank, i in enumerate(ranked, 1):
                    out.writerow([rank, i.name] + [i.scores.get(c) for c in columns]
                                 + [i.residues, i.seeds, "%s/%s/%s_model.cif" % (self.a.output, i.name, i.name)])
            os.replace(path + ".tmp", path)

    def finish(self, item, seconds=None):
        """Take over the result of a prediction that AlphaFast reports as finished."""
        item.scores = self.read_scores(item)
        item.state = "done" if item.scores else "failed"
        item.error = "" if item.scores else "the result files are not complete"
        item.seconds = seconds

    def read_timings(self):
        """New lines of AlphaFast's list of finished and failed predictions."""
        with self.lock:
            try:
                with open(os.path.join(self.output, TIMINGS), "rb") as f:
                    f.seek(self.timing_at)
                    new = f.read()
            except OSError:
                return
            new = new[:new.rfind(b"\n") + 1]
            self.timing_at += len(new)
            changed = False
            for line in new.decode("utf-8", "replace").splitlines():
                try:
                    record = json.loads(line)
                    item = self.by_name[output_name(record["name"])]
                except (ValueError, KeyError, TypeError):
                    continue
                if record.get("status") == "success":
                    self.finish(item, record.get("inference_seconds"))
                else:
                    item.state, item.error = "failed", "the prediction failed"
                changed = True
                done = sum(i.state == "done" for i in self.items)
                say("%-24s %s   (%d of %d done)" % (item.name, "ipTM %s  pTM %s  score %s" % tuple(
                    item.scores.get(k) for k in ("iptm", "ptm", "ranking_score")) if item.state == "done"
                    else "FAILED", done, len(self.items)))
            if changed:
                self.save()

    # ---------------------------------------------------------------- AlphaFast

    def call(self, gpu, program_args, log):
        """Run run_alphafold.py on one GPU; its output goes to a log file. Returns the exit status."""
        a = self.a
        tmp = os.path.join(a.tmp, "gpu%s" % self.gpus.index(gpu))
        os.makedirs(tmp, exist_ok=True)
        os.makedirs(os.path.join(a.tmp, "jax"), exist_ok=True)
        binds = [a.tmp, self.root, a.db + ":/data/public_databases", a.mmseqs_db + ":/data/mmseqs_databases",
                 a.models + ":/data/models"] + self.binds
        settings = ["XLA_PYTHON_CLIENT_PREALLOCATE=false", "TF_FORCE_UNIFIED_MEMORY=true", "XLA_CLIENT_MEM_FRACTION=3.2",
                    "XLA_FLAGS=" + a.xla_flags, "TMPDIR=" + tmp, "CUDA_VISIBLE_DEVICES=" + gpu]
        if a.image.endswith(".sqfs"):
            # Pyxis: a job step in the container. The steps of several GPUs run side by side, so every step may use all
            # cores of the job: with a share each, Slurm can give them the same cores. The settings are set inside the
            # container, because srun sets CUDA_VISIBLE_DEVICES itself and variables of the image go before ours.
            cmd = [a.container or "srun", "--overlap", "--nodes=1", "--ntasks=1", "--cpus-per-task=%d" % a.cpus,
                   "--cpu-bind=none", "--mpi=none", "--input=none", "--container-image=" + a.image,
                   "--container-mounts=" + ",".join(b if ":" in b else b + ":" + b for b in binds),
                   "--container-workdir=" + self.root, "env"] + settings
        else:
            cmd = [a.container or "singularity", "exec", "--nv"]
            for setting in ["LD_LIBRARY_PATH=" + LIBS] + settings:
                cmd += ["--env", setting]
            for bind in binds:
                cmd += ["--bind", bind]
            cmd.append(a.image)
        cmd += ["python", "/app/alphafold/run_alphafold.py", "--output_dir=" + self.output,
                "--max_template_date=" + a.template_date] + program_args
        with open(log, "w") as f:
            f.write(" ".join(cmd) + "\n\n")
            f.flush()
            return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=self.root,
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))

    def folder(self, label, paths):
        """A folder with links to these input files, numbered: AlphaFast takes them in the order of their names."""
        folder = os.path.join(self.root, ".drona", "batch", label)
        os.makedirs(folder)
        for number, path in enumerate(paths):
            os.symlink(path, os.path.join(folder, "%05d.json" % number))
        return folder

    def label(self, gpu, part, step, attempt):
        return "%s-gpu%d-%d-%s%s" % (self.job, self.gpus.index(gpu), part, step, "-%d" % attempt if attempt > 1 else "")

    def search(self, gpu, part, items):
        attempt = 0
        while items:
            attempt += 1
            label = self.label(gpu, part, "search", attempt)
            folder = self.folder(label, [i.path for i in items])
            log = os.path.join(self.root, "logs", label + ".log")
            self.set_state(items, "searching")
            say("GPU %d: search for %d inputs (logs/%s.log)" % (self.gpus.index(gpu), len(items), label))
            start = time.time()
            status = self.call(gpu, [
                "--input_dir=" + folder, "--norun_inference", "--db_dir=/data/public_databases",
                "--mmseqs_db_dir=/data/mmseqs_databases", "--use_mmseqs_gpu",
                "--mmseqs_n_threads=%d" % max(1, self.a.cpus // len(self.gpus)), "--batch_size=512",
                "--nhmmer_binary_path=/hmmer/bin/nhmmer", "--hmmalign_binary_path=/hmmer/bin/hmmalign",
                "--hmmbuild_binary_path=/hmmer/bin/hmmbuild"], log)
            missing = [i for i in items if not read_json(self.data_json(i))]
            if status == 0 and not missing:
                say("GPU %d: search finished in %.0f min" % (self.gpus.index(gpu), (time.time() - start) / 60))
                return
            # An input AlphaFast cannot read stops all: leave it out and search the others
            text = tail(log)
            bad = re.findall(r"Failed to load (?:input|fold job \d+) from \S*/(\d{5})\.json(.*)", text)
            if bad:
                number, why = bad[-1]
                item = items[int(number)]
                self.fail([item], "AlphaFold cannot read the input" + re.sub(r"^ *\([^)]*\)", "", why)[:300])
                items = [i for i in items if i is not item]
                continue
            self.fail(missing, "the search failed, see logs/%s.log%s" % (label, reason(text)))
            return

    def predict(self, gpu, part, items):
        """Predict; when the program stops, go on after the prediction that stopped it."""
        items = sorted(items, key=lambda i: (i.cost, i.name))   # small ones first: results early
        attempt = stops_at_start = 0
        while items:
            attempt += 1
            label = self.label(gpu, part, "predict", attempt)
            folder = self.folder(label, [self.data_json(i) for i in items])
            log = os.path.join(self.root, "logs", label + ".log")
            self.set_state(items, "predicting")
            say("GPU %d: %d predictions (logs/%s.log)" % (self.gpus.index(gpu), len(items), label))
            status = self.call(gpu, [
                "--input_dir=" + folder, "--norun_data_pipeline", "--model_dir=/data/models",
                "--num_recycles=%d" % self.a.recycles, "--write_timing_json",
                "--jax_compilation_cache_dir=" + os.path.join(self.a.tmp, "jax"),
                "--flash_attention_implementation=" + self.a.attention], log)
            self.read_timings()
            text = tail(log, 4000000)
            with self.lock:
                for item in items:
                    found = re.search(r"ERROR: Fold job %s failed: (.*)" % re.escape(item.title), text)
                    if item.state == "failed" and found:
                        item.error = found.group(1)[:300] or item.error
            left = [i for i in items if i.state == "predicting"]
            if not left:
                break
            if len(left) == len(items):
                stops_at_start += 1
                # Not one prediction, twice: it is not the input but the setup (model parameters, GPU)
                if stops_at_start == 2 or "Running model inference" not in text and "Model loaded" not in text:
                    self.fail(left, "AlphaFast stopped (exit status %d), see logs/%s.log%s"
                              % (status, label, reason(text)))
                    break
            else:
                stops_at_start = 0
            self.fail(left[:1], "AlphaFast stopped during this prediction (exit status %d)%s" % (status, reason(text)))
            items = left[1:]
        self.save()

    def set_state(self, items, state):
        with self.lock:
            for item in items:
                item.state, item.error = state, ""
            self.save()

    def fail(self, items, why):
        with self.lock:
            for item in items:
                item.state, item.error = "failed", why
                say("%-24s FAILED: %s" % (item.name, why))
            self.save()

    def work(self, gpu, items):
        try:
            for part, start in enumerate(range(0, len(items), self.a.part), 1):
                todo = items[start:start + self.a.part]
                self.search(gpu, part, [i for i in todo if not read_json(self.data_json(i))])
                self.predict(gpu, part, [i for i in todo if i.state != "failed"])
        except Exception as e:     # noqa: BLE001  the other GPUs go on
            with self.lock:
                self.problem = "GPU %d stopped: %s" % (self.gpus.index(gpu), e)
                self.fail([i for i in items if i.state not in ("done", "failed")], self.problem)

    # ---------------------------------------------------------------- the job

    def run(self):
        self.gpus = gpu_list()
        for item in self.items:
            item.scores = self.read_scores(item)
            if item.scores:
                item.state = "done"
        try:
            self.timing_at = os.path.getsize(os.path.join(self.output, TIMINGS))
        except OSError:
            pass
        todo = [i for i in self.items if i.state != "done"]
        say("%d predictions%s, %d GPU%s" % (len(self.items), ", %d already done" % (len(self.items) - len(todo))
                                            if len(todo) < len(self.items) else "",
                                            len(self.gpus), "" if len(self.gpus) == 1 else "s"))
        self.save()
        # Shares with about the same amount of work: largest first, each to the GPU with the least so far
        shares = [[] for _ in self.gpus]
        for item in sorted(todo, key=lambda i: -i.cost):
            min(shares, key=lambda s: sum(i.cost for i in s)).append(item)
        threads = []
        for gpu, share in zip(self.gpus, shares):
            if share:
                threads.append(threading.Thread(target=self.work, args=(gpu, sorted(share, key=lambda i: i.name))))
                threads[-1].start()
        while any(t.is_alive() for t in threads):
            self.read_timings()
            time.sleep(self.a.poll)
        self.save()
        done, failed = self.ranked(), [i for i in self.items if i.state == "failed"]
        if done:
            self.bundle(done)
        say("Finished in %.0f min: %d done, %d failed" % ((time.time() - self.started) / 60, len(done), len(failed)))
        for rank, i in enumerate(done[:10], 1):
            say("%3d. %-24s %sipTM %s  pTM %s  score %s" % (
                rank, i.name, "target ipTM %s  " % i.scores.get("target_iptm") if self.target else "",
                i.scores.get("iptm"), i.scores.get("ptm"), i.scores.get("ranking_score")))
        return 0 if done else 1

    def bundle(self, done):
        path = os.path.join(self.root, "results.zip")
        with zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            z.write(os.path.join(self.root, "results.csv"), "results/results.csv")
            for i in done:
                for end in ("_model.cif", "_summary_confidences.json"):
                    z.write(os.path.join(self.output, i.name, i.name + end), "results/models/" + i.name + end)
            terms = os.path.join(self.output, done[0].name, "TERMS_OF_USE.md")
            if os.path.isfile(terms):
                z.write(terms, "results/TERMS_OF_USE.md")
        os.replace(path + ".tmp", path)


def tail(path, size=200000):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - size))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def reason(text):
    """The last error line of a log, as ": ...", or nothing."""
    found = re.findall(r"^(?:[\w.]*(?:Error|Exception)\b.*|.*\b(?:RESOURCE_EXHAUSTED|Out of memory)\b.*"
                       r"|slurmstepd: error: pyxis: .*|srun: (?:unrecognized option|fatal).*)$", text, re.M)
    return ": " + found[-1].strip()[:250] if found else ""


def gpu_list():
    """The GPUs of this job, as values for CUDA_VISIBLE_DEVICES."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        return [g.strip() for g in visible.split(",") if g.strip()]
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                      universal_newlines=True)
    except (OSError, subprocess.CalledProcessError):
        out = ""
    gpus = out.split()
    if not gpus:
        sys.exit("ERROR: no GPU in this job")
    return gpus


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default="inputs")
    ap.add_argument("--output", default="output")
    ap.add_argument("--image", required=True, help=".sif: run with Singularity; .sqfs: with srun and the Pyxis plugin")
    ap.add_argument("--db", required=True)
    ap.add_argument("--mmseqs-db", required=True)
    ap.add_argument("--models", required=True, help="folder with af3.bin")
    ap.add_argument("--tmp", required=True, help="folder on the node's own disk")
    ap.add_argument("--template-date", required=True)
    ap.add_argument("--recycles", type=int, default=10)
    ap.add_argument("--cpus", type=int, default=16, help="CPU cores of the job, shared by its GPUs")
    ap.add_argument("--attention", default="triton")
    ap.add_argument("--xla-flags", default="")
    ap.add_argument("--part", type=int, default=200, help="inputs per search")
    ap.add_argument("--container", help="program that starts the container (default: singularity or srun)")
    ap.add_argument("--poll", type=float, default=POLL, help=argparse.SUPPRESS)
    return Batch(ap.parse_args()).run()


if __name__ == "__main__":
    sys.exit(main())
