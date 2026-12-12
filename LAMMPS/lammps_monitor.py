import re
import sys
import os
import argparse
import json
import math
import bisect
from collections import deque

# ---------------------------------------------------------------------------
# Thermo parser used by --chart-data and --get-opts.
#
# LAMMPS writes every YAML thermo row from one place (Thermo::compute() in
# src/thermo.cpp) as "  - [" + one printf-formatted number per keyword + ", " each
# + "]", on rank 0 only. So rows are split on "," instead of being parsed as YAML,
# which is ~30x faster and keeps memory bounded. Only the "keywords:" header goes
# through YAML (with a fallback, since LAMMPS does not escape quotes in colnames).
#
# Rows are validated, because user input can break the structure (verified with
# test runs, see lammps-monitoring-costs.md in the composer repo):
#   - value count must equal the keyword count: a `thermo_modify format` with a
#     comma, or `print`/`fix print` output that looks like a row, is rejected
#     instead of shifting columns or adding fake points;
#   - the x value (first column) must be numeric and must not go backwards
#     within a run;
#   - values that are not finite numbers ("3 K", nan, inf) are left out of that row.
# ---------------------------------------------------------------------------

_QUOTED_KW_RE = re.compile(r"'(.*?)'(?=\s*,|\s*$)")


def _parse_keywords(line):
    """Keyword names from a "keywords: ['Step', 'Temp', ]" header line."""
    try:
        kws = yaml.load(line, Loader=Loader)["keywords"]
        if isinstance(kws, list):
            return [str(k) for k in kws]
    except Exception:
        pass
    # e.g. colname "it's PE" is written unescaped as 'it's PE' (invalid YAML)
    body = line[line.find("[") + 1:line.rfind("]")]
    return _QUOTED_KW_RE.findall(body)


def _to_number(tok):
    t = tok.strip()
    if t.lstrip("+-").isdigit():
        return int(t)
    try:
        v = float(t)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


class _RunCounter:
    """
    Numbers the runs (`run`, `minimize`, ...) in an output file the same way as the
    Run Report card (lammps_run_report.py), which also counts runs without YAML
    thermo output: so "Run 2" is the same run in both places.
    """

    def __init__(self):
        self.n, self.finished, self.last_block = 0, False, 0

    def line(self, line):
        if line.startswith("Setting up ") and line.rstrip().endswith("run ..."):
            self.n, self.finished = self.n + 1, False
        elif line.startswith("Loop time of "):
            if self.n == 0 or self.finished:      # `run N pre no` prints no "Setting up"
                self.n += 1
            self.finished = True

    def block(self):
        """Run number of the thermo block that starts here (always increasing)."""
        n = self.n + 1 if self.n == 0 or self.finished else self.n
        self.last_block = max(n, self.last_block + 1)
        return self.last_block


def scan_runs(filepath):
    """
    The runs with YAML thermo rows: [{"run", "keywords", "first", "last"}, ...], first
    and last being x values. Only the rows at both ends of a run are parsed, so this is
    much cheaper than iter_thermo on large files.
    """
    runs, cur, tail = [], None, deque(maxlen=8)
    counter = _RunCounter()

    def row_x(raw):
        body = raw.decode("utf-8", "replace").rstrip("\n")
        if not body.endswith("]"):
            return None
        toks = body[5:-1].split(",")
        if toks and not toks[-1].strip():
            toks.pop()
        return _to_number(toks[0]) if len(toks) == len(cur["keywords"]) else None

    def close():
        if cur and cur["first"] is not None:
            xs = [x for x in map(row_x, tail) if x is not None]
            cur["last"] = xs[-1] if xs else cur["first"]
            runs.append(cur)
        tail.clear()

    with open(filepath, "rb") as f:
        for raw in f:
            if raw.startswith(b"  - ["):
                if cur:
                    if cur["first"] is None:
                        cur["first"] = row_x(raw)
                    tail.append(raw)
            elif raw.startswith(b"keywords:"):
                close()
                kws = _parse_keywords(raw.decode("utf-8", "replace").rstrip("\n"))
                cur = None
                if len(kws) >= 2:
                    cur = {"run": counter.block(), "keywords": kws, "first": None, "last": None}
            elif raw.startswith(b"..."):
                close()
                cur = None
            elif raw.startswith((b"Setting up ", b"Loop time of ")):
                counter.line(raw.decode("utf-8", "replace"))
    close()
    return runs


def run_options(runs):
    """
    Options of the "Run" dropdown. The labels never change while the job runs, because
    the form keeps the label of the selected option. The value holds the first step too,
    so that "Run 2" of one job is not kept for another job where it is a different run
    (the form then goes back to Latest run). "All runs" needs one increasing x
    axis, so it is left out when a run starts at a lower step (reset_timestep).
    """
    opts = [{"value": "latest", "label": "Latest run"}]
    if len(runs) > 1:
        opts += [{"value": "%d@%s" % (r["run"], r["first"]),
                  "label": "Run %d (from %s %s)" % (r["run"], r["keywords"][0].lower(), r["first"])}
                 for r in runs]
        if all(b["first"] >= a["last"] for a, b in zip(runs, runs[1:])):
            opts.append({"value": "all", "label": "All runs (joined)"})
    return opts


def keyword_options(runs, run):
    """Options of the "Show only" checkboxes: the thermo keywords of the selected run(s)."""
    if run == "latest":
        runs = runs[-1:]
    elif run != "all":
        runs = [r for r in runs if r["run"] == run]
    names = []
    for r in runs:
        names += [kw for kw in r["keywords"][1:] if kw not in names]
    return [{"name": kw, "value": kw} for kw in names]


def parse_run(text):
    """--run value: "latest", "all" or a run number ("2" or "2@<first step>"); else latest."""
    t = (text or "").strip().strip("\"'").lower().split("@")[0]
    if t == "all":
        return t
    return int(t) if t.isdigit() else "latest"


def iter_thermo(filepath, stats):
    """
    Streams a LAMMPS output file. Yields ("keywords", names, run number) at the start of
    each YAML thermo block and ("row", x, tokens) for each valid data row, where tokens
    are the raw value strings (one per keyword) and x is the parsed first value.
    Values are only converted when a row is actually used (see build_chart_rows),
    which keeps large files fast. Invalid rows are counted in stats["rejected"].
    """
    nkw = None
    counter = _RunCounter()
    with open(filepath, "r", errors="replace") as f:
        for line in f:
            if line.startswith("  - ["):
                if not nkw:
                    continue                   # row-like text outside a thermo block
                body = line.rstrip("\n")
                if not body.endswith("]"):     # e.g. a partially written last line
                    stats["rejected"] += 1
                    continue
                toks = body[5:-1].split(",")
                if toks and not toks[-1].strip():
                    toks.pop()                 # LAMMPS ends every row with ", ]"
                if len(toks) != nkw:
                    stats["rejected"] += 1
                    continue
                x = _to_number(toks[0])
                if x is None:
                    stats["rejected"] += 1
                    continue
                yield ("row", x, toks)
            elif line.startswith("keywords:"):
                kws = _parse_keywords(line.rstrip("\n"))
                nkw = len(kws) if len(kws) >= 2 else None
                if nkw:
                    yield ("keywords", kws, counter.block())
            elif line.startswith("..."):
                nkw = None
            else:
                counter.line(line)


class _Decimator:
    """
    Bounded-memory, evenly strided sample of a stream of rows: take() says whether
    the next row is kept (every `stride`-th row); when 4*max_points rows are held,
    every other one is dropped and the stride doubles. rows() then picks the rows
    nearest to max_points evenly spaced x values; the first and the most recent row
    are always included. max_points <= 0 keeps every row.
    """

    def __init__(self, max_points):
        self.max = max_points if max_points and max_points > 0 else 0
        self.reset()

    def reset(self):
        self.kept, self.stride, self.count = [], 1, 0

    def take(self):
        keep = (not self.max) or self.count % self.stride == 0
        self.count += 1
        return keep

    def keep(self, row):
        self.kept.append(row)
        if self.max and len(self.kept) >= 4 * self.max:
            self.kept = self.kept[::2]
            self.stride *= 2

    def rows(self, xkey, last):
        rows = list(self.kept)
        if last is not None and (not rows or rows[-1] is not last):
            rows.append(last)
        n = len(rows)
        if not self.max or n <= self.max:
            return rows
        if self.max == 1:
            return [rows[-1]]
        xs = [r[xkey] for r in rows]          # increasing (enforced by the caller)
        x0, x1 = xs[0], xs[-1]
        picked = []
        for i in range(self.max):
            t = x0 + (x1 - x0) * i / (self.max - 1)
            j = bisect.bisect_left(xs, t)
            if j > 0 and (j == n or t - xs[j - 1] <= xs[j] - t):
                j -= 1
            if not picked or picked[-1] != j:
                picked.append(j)
        return [rows[j] for j in picked]


def build_chart_rows(filepath, filter_list=None, max_points=400, keep_constant=False, stats=None,
                     run="all"):
    """
    Row objects for the chart element: [{"Step": 0, "Temp": 3.0, ...}, ...]

    - run: a run number or "latest" (the last run that has rows) returns the rows of
      that run only. "all" concatenates the runs, with the two rules below.
    - LAMMPS repeats the last step of one run as the first step of the next; such rows
      are merged.
    - If a new run starts at a lower step (reset_timestep), only rows from that run
      on are returned, so the x axis stays increasing (counted in stats["restarts"]).
      Within a run, a row whose step goes backwards is rejected.
    - The x key is the first keyword of the (first) block, normally Step.
    - filter_list: only these keywords are emitted. A single run that has none of them
      (another thermo_style) is returned unfiltered. Without a filter, keywords whose
      printed value never changes (e.g. E_bond=0 in an LJ melt) are dropped unless
      keep_constant.
    - max_points > 0: at most max_points rows, evenly spaced, first and last kept.
    """
    if stats is None:
        stats = {}
    stats.setdefault("rejected", 0)
    stats.setdefault("restarts", 0)
    dec = _Decimator(max_points)
    xkey = None
    cols = []            # (index, keyword) emitted for the current block
    cand = []            # (index, keyword) not yet seen to vary
    track_constant = False
    pending = None       # keywords of a block whose first row has not been read yet
    skip = False         # inside a run that was not asked for
    first_seen, varying, nrows = {}, set(), 0
    last_x, last_obj, last_toks = None, None, None   # most recent row; built lazily

    def make(x, toks):
        obj = {xkey: x}
        for j, kw in cols:
            v = _to_number(toks[j])
            if v is not None:
                obj[kw] = v
        return obj

    for kind, x, toks in iter_thermo(filepath, stats):
        if kind == "keywords":
            if isinstance(run, int):
                if toks > run:
                    break
                skip = toks != run
            pending = x
            continue
        if skip:
            continue

        new_block = pending is not None
        if new_block:
            restart = last_x is not None and x < last_x
            if run != "all" or restart:
                dec.reset()
                first_seen, varying, nrows = {}, set(), 0
                last_x, last_obj, last_toks = None, None, None
            if run == "all" and restart:
                stats["restarts"] += 1
            if run != "all" or xkey is None:
                xkey = pending[0]
            wanted = filter_list
            if wanted and run != "all" and not any(kw in wanted for kw in pending[1:]):
                wanted = None
            track_constant = not wanted and not keep_constant
            # the row before this block may still have to be built with its own columns
            if last_x is not None and last_obj is None:
                last_obj = make(last_x, last_toks)
            cols = [(j, kw) for j, kw in enumerate(pending) if j > 0 and kw != xkey
                    and (not wanted or kw in wanted)]
            cand = [(j, kw) for j, kw in cols if kw not in varying] if track_constant else []
            pending = None
        elif last_x is not None and x < last_x:
            stats["rejected"] += 1
            continue

        if cand:
            changed = False
            for j, kw in cand:
                tok = toks[j].strip()
                if first_seen.setdefault(kw, tok) != tok:
                    varying.add(kw)
                    changed = True
            if changed:
                cand = [c for c in cand if c[1] not in varying]

        if last_x is not None and x == last_x:
            # same step repeated at a run boundary: merge into the previous row
            if last_obj is None:
                last_obj = make(last_x, last_toks)
            last_obj.update(make(x, toks))
            continue

        nrows += 1
        last_x = x
        if dec.take():
            last_obj, last_toks = make(x, toks), None
            dec.keep(last_obj)
        else:
            last_obj, last_toks = None, toks

    if last_x is not None and last_obj is None:
        last_obj = make(last_x, last_toks)
    rows = dec.rows(xkey, last_obj)
    if track_constant and nrows > 1:
        constant = set(first_seen) - varying
        if constant:
            rows = [{k: v for k, v in obj.items() if k not in constant} for obj in rows]
    return rows


def main():
    parser = argparse.ArgumentParser(description="LAMMPS thermo output reader for the Manage page")
    parser.add_argument("jobdir", help="Directory containing the job output")
    parser.add_argument("jobid", help="The job ID")
    
    # Optional filter argument
    parser.add_argument("--filter", type=str, help="JSON encoded list of strings to filter y-labels by (e.g., '[\"temp\", \"press\"]')")
    
    # Require exactly one of these action flags
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--get-opts", action="store_true", help="Output plot options as a JSON array")
    group.add_argument("--get-runs", action="store_true", help="Output the runs as options for a dropdown")
    group.add_argument("--chart-data", action="store_true", help="Output thermo rows as a JSON array for the chart element")

    parser.add_argument("--run", type=parse_run, default="latest",
                        help="--chart-data, --get-opts: a run number, latest (default) or all")
    parser.add_argument("--max-points", type=int, default=400,
                        help="--chart-data: downsample to at most N rows (0 = all rows)")
    parser.add_argument("--keep-constant", action="store_true",
                        help="--chart-data: keep keywords whose value never changes")

    args = parser.parse_args()

    # Parse the filter list if provided
    filter_list = None
    if args.filter:
        try:
            # Replace single quotes with double quotes to ensure valid JSON parsing
            filter_str = args.filter.replace("'", '"')
            filter_list = json.loads(filter_str)
            if not isinstance(filter_list, list):
                raise ValueError("Parsed JSON is not a list")
        except Exception as e:
            print("[]")
            print(f"Error parsing --filter JSON: {str(e)}", file=sys.stderr)
            return

    filepath = os.path.join(args.jobdir, f"out.{args.jobid}")

    if not os.path.exists(filepath):
        print(json.dumps(run_options([])) if args.get_runs else "[]")
        return

    # Options for the "Run" dropdown and the "Show only" checkboxes
    if args.get_runs or args.get_opts:
        runs = []
        try:
            runs = scan_runs(filepath)
        except Exception as e:
            print(f"Error reading thermo output: {str(e)}", file=sys.stderr)
        print(json.dumps(run_options(runs) if args.get_runs else keyword_options(runs, args.run)))
        return

    # Rows for the chart element
    if args.chart_data:
        stats = {}
        try:
            rows = build_chart_rows(filepath, filter_list=filter_list,
                                    max_points=args.max_points,
                                    keep_constant=args.keep_constant, stats=stats,
                                    run=args.run)
        except Exception as e:
            print("[]")
            print(f"Error reading thermo output: {str(e)}", file=sys.stderr)
            return
        if stats.get("rejected") or stats.get("restarts"):
            print(f"thermo: {stats['rejected']} invalid rows skipped, "
                  f"{stats['restarts']} step resets", file=sys.stderr)
        print(json.dumps(rows, separators=(",", ":")))
        return


if __name__ == "__main__":
    main()