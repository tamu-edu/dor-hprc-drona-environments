#!/bin/bash
# AlphaFold 3 pipeline timeline.
# Phase 1: CPU data pipeline (MSA + template search)
# Phase 2: GPU structure prediction (per-seed progress + ranking scores)
# Fast runs (.drona/af_pipeline = alphafast): one GPU job does both phases (AlphaFast MSA search on the GPU).

PYTHONPATH="$(dirname "$(readlink -f "$0")")${PYTHONPATH:+:$PYTHONPATH}" python3 << 'PYEOF'
import os, re, glob, json, subprocess
import sys
from af_results import af3_prediction_dir, af3_ranking_csv, af3_sample_file
sys.path.insert(0, os.path.join(os.environ.get('DRONA_RUNTIME_DIR', ''), 'db_access'))
from drona_workflow import workflow_job_ids  # Drona >= 2.3

LOCATION = os.environ.get('LOCATION', '').strip()


def read_jobids():
    """Slurm job IDs of the run, in submit order: from the workflow's database record
    (written by the shared sbatch driver), else from slurm_jobids.txt (older runs)."""
    wf_id = os.environ.get('DRONA_ID', '').strip()
    if wf_id and not wf_id.startswith('$'):
        try:
            ids = workflow_job_ids(wf_id)
            if ids:
                return ids
        except Exception:
            pass
    try:
        with open(os.path.join(LOCATION, 'slurm_jobids.txt')) as f:
            return [l.strip() for l in f if l.strip()]
    except Exception:
        return []
if not LOCATION:
    print("<div class='text-muted' style='font-size:0.85em;padding:8px'>No location available.</div>")
    raise SystemExit(0)

# ── Job IDs ───────────────────────────────────────────────────────────────────
def read_pipeline():
    try:
        with open(os.path.join(LOCATION, '.drona', 'af_pipeline')) as f:
            return f.readline().strip()
    except Exception:
        return ''

FAST = read_pipeline() == 'alphafast'

cpu_jobid = gpu_jobid = None
ids = read_jobids()
if FAST:
    if ids:      gpu_jobid = ids[0]
else:
    if ids:          cpu_jobid = ids[0]
    if len(ids) > 1: gpu_jobid = ids[1]

# ── SLURM helpers ─────────────────────────────────────────────────────────────
def job_state_elapsed(jobid):
    """Returns (state, elapsed_str) or (None, None)."""
    if not jobid:
        return None, None
    r = subprocess.run(['squeue', '-j', jobid, '-h', '-o', '%T|%M'],
                       capture_output=True, text=True)
    line = r.stdout.strip()
    if line:
        parts = line.split('|')
        return parts[0], (parts[1] if len(parts) > 1 else None)
    r = subprocess.run(['sacct', '-j', jobid, '--noheader',
                        '--format=State,Elapsed', '--parsable2'],
                       capture_output=True, text=True)
    line = (r.stdout.strip().split('\n')[0] if r.stdout.strip() else '')
    if line:
        parts = line.split('|')
        return parts[0].strip(), (parts[1].strip() if len(parts) > 1 else None)
    return None, None

def parse_elapsed(s):
    """SLURM elapsed string → seconds (int) or None."""
    if not s:
        return None
    try:
        days = 0
        if '-' in s:
            d, s = s.split('-', 1)
            days = int(d)
        parts = list(map(int, s.split(':')))
        if len(parts) == 2: return days * 86400 + parts[0] * 60 + parts[1]
        if len(parts) == 3: return days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]
    except Exception:
        pass
    return None

def fmt_dur(s):
    if s is None: return '—'
    if s < 60:    return f'{s:.0f}s'
    if s < 3600:  return f'{s/60:.1f}m'
    return f'{s/3600:.1f}h'

FAILED_STATES = {'FAILED', 'CANCELLED', 'TIMEOUT', 'NODE_FAIL', 'OUT_OF_MEMORY'}

cpu_state, cpu_elapsed_str = job_state_elapsed(cpu_jobid)
gpu_state, gpu_elapsed_str = job_state_elapsed(gpu_jobid)

cpu_done   = cpu_state == 'COMPLETED'
cpu_failed = cpu_state in FAILED_STATES if cpu_state else False
gpu_running = gpu_state == 'RUNNING'
gpu_done    = gpu_state == 'COMPLETED'
gpu_failed  = gpu_state in FAILED_STATES if gpu_state else False
any_failed  = cpu_failed or gpu_failed

cpu_elapsed_s = parse_elapsed(cpu_elapsed_str)
gpu_elapsed_s = parse_elapsed(gpu_elapsed_str)

# ── Output directory evidence ─────────────────────────────────────────────────
# CPU job writes the exact output path to af3_output_dir.txt; use it if present
output_dirs = []
af3_out_file = os.path.join(LOCATION, 'af3_output_dir.txt')
try:
    with open(af3_out_file) as f:
        af3_out = f.read().strip()
    if af3_out and os.path.isdir(af3_out):
        output_dirs = [af3_out]
except Exception:
    pass
if not output_dirs:
    output_dirs = sorted(glob.glob(os.path.join(LOCATION, 'output_*')))

# CPU done: plain {name}/ subdir with *_data.json exists (distinct from timestamped GPU subdir), or the
# intermediate files were removed after the run finished (.drona/af_cleaned, Manage "FREE UP SPACE")
msa_done = any(
    glob.glob(os.path.join(od, '*', '*_data.json'))
    for od in output_dirs
) or os.path.exists(os.path.join(LOCATION, '.drona', 'af_cleaned'))

# GPU output lives in a timestamped subdir: {name}_{YYYYMMDD_HHMMSS}/ (AlphaFast: <NAME>/, the same directory as
# the MSA). The newest one, as in the summary: a re-run writes its own directory next to the first.
newest = af3_prediction_dir(LOCATION)
timestamped_dirs = [newest] if newest else []

# Ranking scores from CSV: seed,sample,ranking_score
ranking_scores = {}   # (seed, sample) -> float
for td in timestamped_dirs:
    try:
        with open(af3_ranking_csv(td)) as f:
            next(f)  # skip header
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 3:
                    ranking_scores[(int(parts[0]), int(parts[1]))] = float(parts[2])
    except Exception:
        pass

# Each completed sample is a subdir: seed-N_sample-M/
sample_dirs   = {}   # (seed, sample) -> path
sample_scores = {}   # (seed, sample) -> {ranking_score, ptm, iptm}
for td in timestamped_dirs:
    try:
        for entry in sorted(os.listdir(td)):
            m = re.match(r'seed-(\d+)_sample-(\d+)$', entry)
            if m:
                key  = (int(m.group(1)), int(m.group(2)))
                path = os.path.join(td, entry)
                sample_dirs[key] = path
                try:
                    with open(af3_sample_file(path, 'summary_confidences.json')) as f:
                        d = json.load(f)
                    sample_scores[key] = {
                        'ranking_score': ranking_scores.get(key, d.get('ranking_score')),
                        'ptm':  d.get('ptm'),
                        'iptm': d.get('iptm'),
                    }
                except Exception:
                    pass
    except Exception:
        pass

# Seeds of the run: from the results, before that from the job file (--num_seeds)
seeds = sorted({seed for seed, _ in sample_dirs})
num_seeds = len(seeds)
if not seeds:
    try:
        with open(os.path.join(LOCATION, 'alphafast.job' if FAST else 'alphafold3-gpu.job')) as f:
            m = re.search(r'--num_seeds=(\d+)', f.read())
        num_seeds = int(m.group(1)) if m else 1
    except Exception:
        num_seeds = 1

best_sample = None
def score(key):
    return sample_scores[key].get('ranking_score') or 0

if sample_scores:
    best_sample = max(sample_scores, key=score)

# Rows of phase 2: (label, sample or None when there is no result yet). One seed: its samples. Several seeds:
# one row per seed with its best sample.
if num_seeds > 1:
    rows = []
    for i in range(num_seeds):
        mine = [k for k in sample_scores if seeds and k[0] == seeds[i]]
        best = max(mine, key=score) if mine else None
        rows.append((f'Seed {seeds[i]}, best of {len(mine)}' if best else f'Seed {seeds[i] if seeds else i + 1}', best))
else:
    found = sorted(sample_dirs)
    rows = [(f'Sample {i + 1}', found[i] if i < len(found) else None) for i in range(max(5, len(found)))]

# ── HTML helpers ──────────────────────────────────────────────────────────────
BAR_COLORS = ['#51cf66', '#94d82d', '#ffd43b', '#ff922b', '#f06595']

section_hdr = lambda title: (
    f'<div style="font-size:0.83em;font-weight:600;color:#495057;margin-bottom:8px;'
    f'padding:3px 8px;background:#f8f9fa;border-radius:4px;border-left:3px solid #adb5bd">'
    f'{title}</div>'
)

def bar_row(label, pct, color, suffix=''):
    """pct: 0–100."""
    inner = f'<span style="padding-left:6px;font-size:0.8em;color:white;font-weight:500">{pct:.0f}%</span>'
    return (
        f'<div style="display:flex;align-items:center;margin-bottom:6px;font-size:0.82em">'
        f'  <div style="width:170px;min-width:170px;text-align:right;padding-right:10px;'
        f'       color:#555;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{label}</div>'
        f'  <div style="flex:1;background:#e9ecef;border-radius:3px;height:20px;overflow:hidden">'
        f'    <div style="width:{pct:.1f}%;height:100%;background:{color};border-radius:3px;'
        f'         display:flex;align-items:center">{inner}</div>'
        f'  </div>'
        f'  <div style="margin-left:8px;white-space:nowrap">{suffix}</div>'
        f'</div>'
    )

def elapsed_bar(label, elapsed_str, color, suffix=''):
    """Single full-width bar just for showing an elapsed time."""
    inner = f'<span style="padding-left:6px;font-size:0.8em;color:white;font-weight:500">{elapsed_str or "—"}</span>'
    return (
        f'<div style="display:flex;align-items:center;margin-bottom:6px;font-size:0.82em">'
        f'  <div style="width:170px;min-width:170px;text-align:right;padding-right:10px;'
        f'       color:#555;white-space:nowrap">{label}</div>'
        f'  <div style="flex:1;background:#e9ecef;border-radius:3px;height:20px;overflow:hidden">'
        f'    <div style="width:100%;height:100%;background:{color};border-radius:3px;'
        f'         display:flex;align-items:center">{inner}</div>'
        f'  </div>'
        f'  <div style="margin-left:8px;white-space:nowrap">{suffix}</div>'
        f'</div>'
    )

def running_row(label):
    if any_failed:
        indicator = '<span style="font-style:italic;color:#dc3545">failed</span>'
    else:
        indicator = '<span style="font-style:italic;color:#6c757d">running&hellip;</span>'
    return (
        f'<div style="display:flex;align-items:center;margin-bottom:6px;font-size:0.82em">'
        f'  <div style="width:170px;min-width:170px;text-align:right;padding-right:10px;'
        f'       color:#555">{label}</div>'
        f'  {indicator}'
        f'</div>'
    )

def pending_row(label):
    return (
        f'<div style="display:flex;align-items:center;margin-bottom:6px;font-size:0.82em">'
        f'  <div style="width:170px;min-width:170px;text-align:right;padding-right:10px;'
        f'       color:#adb5bd">{label}</div>'
        f'  <span style="font-style:italic;color:#adb5bd;font-size:0.9em">pending</span>'
        f'</div>'
    )

# ── Output ────────────────────────────────────────────────────────────────────
out = ['<div style="font-family:var(--drona-font-sans, system-ui, sans-serif)">']

# ── Phase 1: CPU (Fast: the first part of the one GPU job) ────────────────────
out.append('<div style="margin-bottom:16px">')
out.append(section_hdr('Phase 1 &mdash; MSA Search (GPU, AlphaFast)' if FAST else 'Phase 1 &mdash; Data Pipeline (CPU)'))

if FAST:
    # One job: no separate time for the search; it is done once <name>_data.json exists
    if msa_done:
        out.append(elapsed_bar('MSA &amp; Template Search', 'done', '#4dabf7'))
    elif gpu_running or gpu_failed:
        out.append(running_row('MSA &amp; Template Search'))
    elif gpu_state == 'PENDING':
        out.append(pending_row('MSA &amp; Template Search'))
    else:
        out.append('<div style="color:#6c757d;font-size:0.85em;padding:4px 8px">'
                   'Waiting for job to start&hellip;</div>')
elif msa_done or cpu_done:
    out.append(elapsed_bar('MSA &amp; Template Search', cpu_elapsed_str, '#4dabf7'))
elif cpu_state == 'RUNNING':
    out.append(running_row('MSA &amp; Template Search'))
elif cpu_state == 'PENDING':
    out.append(pending_row('MSA &amp; Template Search'))
elif cpu_failed:
    out.append(running_row('MSA &amp; Template Search'))  # running_row shows "failed" when any_failed
else:
    out.append(
        '<div style="color:#6c757d;font-size:0.85em;padding:4px 8px">'
        'Waiting for job to start&hellip;</div>'
    )

out.append('</div>')

# ── Phase 2: GPU ──────────────────────────────────────────────────────────────
out.append('<div style="margin-bottom:16px">')
out.append(section_hdr('Phase 2 &mdash; Structure Prediction (GPU)'))

if not msa_done and not sample_dirs and (FAST or (not gpu_running and not gpu_done)):
    out.append(
        '<div style="color:#6c757d;font-size:0.85em;padding:4px 8px">'
        + ('Waiting for MSA search&hellip;' if FAST else 'Waiting for data pipeline&hellip;') + '</div>'
    )
else:
    for i, (label, key) in enumerate(rows):
        color = BAR_COLORS[i % len(BAR_COLORS)]

        if key in sample_scores:
            sc = sample_scores[key]
            rs = sc.get('ranking_score')

            suffix_parts = []
            if rs is not None:
                bg = '#d3f9d8' if key == best_sample else '#dee2e6'
                fg = '#2f9e44' if key == best_sample else '#495057'
                suffix_parts.append(
                    f'<span style="font-size:0.75em;padding:1px 6px;border-radius:10px;'
                    f'background:{bg};color:{fg};margin-left:4px">'
                    f'Score {rs:.3f}</span>'
                )
            if sc.get('ptm') is not None:
                suffix_parts.append(
                    f'<span style="font-size:0.75em;padding:1px 6px;border-radius:10px;'
                    f'background:#fff9db;color:#e67700;margin-left:4px">'
                    f'pTM {sc["ptm"]:.3f}</span>'
                )
            if sc.get('iptm') is not None:
                suffix_parts.append(
                    f'<span style="font-size:0.75em;padding:1px 6px;border-radius:10px;'
                    f'background:#fff0f6;color:#c2255c;margin-left:4px">'
                    f'ipTM {sc["iptm"]:.3f}</span>'
                )
            out.append(elapsed_bar(label, gpu_elapsed_str, color, suffix=''.join(suffix_parts)))

        elif key in sample_dirs:
            out.append(running_row(label))
        elif gpu_running:
            if i == len(sample_dirs):
                out.append(running_row(label))
            else:
                out.append(pending_row(label))
        elif gpu_state == 'PENDING':
            # GPU job still waiting in the queue: nothing is running yet
            out.append(pending_row(label))
        elif gpu_failed:
            out.append(running_row(label))

out.append('</div>')
out.append('</div>')
print('\n'.join(out))
PYEOF
