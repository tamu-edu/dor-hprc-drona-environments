#!/bin/bash
# AlphaFold 3 combined retriever: PAE matrix + ranked CIF structures + per-residue pLDDT.
# Uses stdlib Python only (no numpy needed — AF3 confidence data is plain JSON).

PYTHONPATH="$(dirname "$(readlink -f "$0")")${PYTHONPATH:+:$PYTHONPATH}" python3 << 'PYEOF'
import os, glob, json, re
from af_results import af3_output_base, af3_prediction_dirs, af3_ranking_csv, af3_sample_file, shrink_matrix

LOCATION = os.environ.get('LOCATION', '').strip()
if not LOCATION:
    print(json.dumps({"error": "LOCATION not set"}))
    raise SystemExit(0)

# ── Find the newest prediction directory (a GPU re-run adds a new <name>_<timestamp>/) ──
output_base = af3_output_base(LOCATION)
if not output_base:
    print(json.dumps({"error": "No AlphaFold 3 output directory found"}))
    raise SystemExit(0)
preds = af3_prediction_dirs(output_base)
if not preds:
    print(json.dumps({"error": "AlphaFold 3 GPU output not ready yet"}))
    raise SystemExit(0)
timestamped_dir = preds[0]

# ── Read ranking scores ────────────────────────────────────────────────────────
ranking_scores = {}   # (seed, sample) -> float
try:
    with open(af3_ranking_csv(timestamped_dir)) as f:
        next(f)
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                ranking_scores[(int(parts[0]), int(parts[1]))] = float(parts[2])
except Exception:
    pass

# ── Enumerate sample directories in order ────────────────────────────────────
sample_keys = []
try:
    for entry in sorted(os.listdir(timestamped_dir)):
        m = re.match(r'seed-(\d+)_sample-(\d+)$', entry)
        if m:
            sample_keys.append((int(m.group(1)), int(m.group(2))))
except Exception:
    pass

if not sample_keys:
    print(json.dumps({"error": "No sample directories found in output"}))
    raise SystemExit(0)

# ── CIF parser: per-residue pLDDT from CA B-factors ───────────────────────────
def parse_cif_ca_plddts(cif_text):
    """Extract per-residue pLDDT by reading CA B-factors from mmCIF."""
    cols = []
    atom_col = bfac_col = chain_col = seq_col = None
    plddts = []
    seen = set()
    for line in cif_text.splitlines():
        s = line.strip()
        if s == 'loop_':
            cols = []; atom_col = bfac_col = chain_col = seq_col = None; seen = set()
            continue
        if s.startswith('_atom_site.'):
            cols.append(s.split('.', 1)[1])
            continue
        if cols and atom_col is None and (s.startswith('ATOM') or s.startswith('HETATM')):
            try:
                atom_col  = cols.index('label_atom_id')
                bfac_col  = cols.index('B_iso_or_equiv')
                chain_col = cols.index('label_asym_id')
                seq_col   = cols.index('label_seq_id')
            except ValueError:
                continue
        if atom_col is not None and (s.startswith('ATOM') or s.startswith('HETATM')):
            parts = s.split()
            if len(parts) > max(atom_col, bfac_col, chain_col, seq_col):
                if parts[atom_col] == 'CA' and parts[seq_col] not in ('.', '?'):
                    key = (parts[chain_col], parts[seq_col])
                    if key not in seen:
                        seen.add(key)
                        try:
                            plddts.append(round(float(parts[bfac_col]), 2))
                        except ValueError:
                            pass
    return plddts

# ── Process each sample ────────────────────────────────────────────────────────
cifs    = {}   # "sample_N" -> CIF text (structure_encoding: text)
samples = []

for i, key in enumerate(sample_keys):
    seed, sample_idx = key
    path = os.path.join(timestamped_dir, f'seed-{seed}_sample-{sample_idx}')

    cif_text = None
    try:
        with open(af3_sample_file(path, 'model.cif'), errors='replace') as f:
            cif_text = f.read()
    except Exception:
        pass

    if cif_text:
        cifs[f'sample_{i}'] = cif_text

    plddt = parse_cif_ca_plddts(cif_text) if cif_text else []

    sc = {}
    try:
        with open(af3_sample_file(path, 'summary_confidences.json')) as f:
            sc = json.load(f)
    except Exception:
        pass

    rs = ranking_scores.get(key, sc.get('ranking_score'))
    samples.append({
        'idx':           i,
        'label':         f'Sample {i + 1}',
        'ranking_score': round(rs, 4) if rs is not None else None,
        'ptm':           round(sc['ptm'],  4) if sc.get('ptm')  is not None else None,
        'iptm':          round(sc['iptm'], 4) if sc.get('iptm') is not None else None,
        'plddt':         plddt,
    })

# ── Best sample ────────────────────────────────────────────────────────────────
best_idx = max(range(len(samples)), key=lambda i: samples[i].get('ranking_score') or 0)
best_key = sample_keys[best_idx]

# ── PAE matrix from best sample's confidences.json ───────────────────────────
matrix = []
matrix_axis = None
matrix_step = 1
n_residues = 0
matrix_max = 31.75

seed, sample_idx = best_key
conf_path = af3_sample_file(os.path.join(timestamped_dir, f'seed-{seed}_sample-{sample_idx}'), 'confidences.json')
try:
    with open(conf_path) as f:
        conf = json.load(f)
    pae = conf.get('pae', [])
    n_tokens = len(conf.get('token_res_ids', []))
    # AF3 pae is a nested list (N x N) — handle both nested and flat
    if pae and isinstance(pae[0], list):
        n_residues = len(pae)
        matrix_max = round(max(max(row) for row in pae), 1) if pae else 31.75
        matrix, matrix_axis, matrix_step = shrink_matrix(pae)
    elif n_tokens and len(pae) == n_tokens * n_tokens:
        n_residues = n_tokens
        matrix_max = round(max(pae), 1) if pae else 31.75
        matrix, matrix_axis, matrix_step = shrink_matrix(
            [pae[r * n_tokens:(r + 1) * n_tokens] for r in range(n_tokens)])
except Exception:
    pass

if n_residues == 0:
    n_residues = len(samples[best_idx].get('plddt', []))

best = samples[best_idx]

print(json.dumps({
    "data_type":      "pae",
    "matrix_label":   "Predicted Aligned Error (Å)",
    "matrix_max":     matrix_max,
    "matrix":         matrix,
    "matrix_axis":    matrix_axis,      # residue numbers of the cells when shrunk, else None
    "matrix_step":    matrix_step,      # residues per cell (1 = full matrix)
    "structure_encoding": "text",
    "best_sample":    best_idx,
    "n_residues":     n_residues,
    "cifs":           cifs,
    "samples":        samples,
    "ranking_score":  best.get('ranking_score'),
    "ptm":            best.get('ptm'),
    "iptm":           best.get('iptm'),
}))
PYEOF
