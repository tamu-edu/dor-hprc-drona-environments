"""The cluster's accelerator list and the shared look of the LAMMPS create-page cards. Used by
gputable.py, strategy_table.py, lammps_report.py and utils.py.

The GPU types come from Drona's site file, <site_dir>/<cluster>/slurm_gpu_types.json (written when
Drona is set up; see "Site files" in Drona's installation docs), with CPU added. Standalone: must not import Drona modules, because
retrievers run it as a plain script."""
import html
import json
import os

# GPU vendors LAMMPS has builds for (KOKKOS/GPU packages); other types (e.g. NEC VE) are left out
VENDORS = ("nvidia", "intel", "amd")
CPU = {"value": "cpu", "label": "CPU", "vendor": "cpu"}


def cluster_name():
    """Cluster name from Drona (cluster_name in config.yml, DRONA_CLUSTER), lowercased."""
    return os.environ.get("DRONA_CLUSTER", "").strip().lower()


def site_file():
    """Path of the site file, or "" when DRONA_SITE_DIR (site_dir in config.yml) or the cluster is not set."""
    site, cluster = os.environ.get("DRONA_SITE_DIR", "").strip(), cluster_name()
    return os.path.join(os.path.expanduser(site), cluster, "slurm_gpu_types.json") if site and cluster else ""


def validator_dir():
    """Directory of lammps-validator, the input checker behind the strategy list and the acceleration
    report: LAMMPS_VALIDATOR_DIR, else "validator_dir" in this environment's site file
    site/<cluster>.json (see configuration/README); "" when neither is set (no strategies, no report)."""
    path = os.environ.get("LAMMPS_VALIDATOR_DIR", "").strip()
    if not path and cluster_name():
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "site", cluster_name() + ".json")) as f:
                path = str(json.load(f).get("validator_dir", "")).strip()
        except (OSError, ValueError, AttributeError):
            path = ""
    return os.path.expandvars(os.path.expanduser(path)) if path else ""


def load_accelerators():
    """List of {"value", "label", "vendor", "constraints", "counts", ...}: the GPU types in the site
    file's order, then CPU; [] without a site file (the page is then CPU-only and warns)."""
    path = site_file()
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError, TypeError):
        return []
    gpus = [o for o in data if isinstance(o, dict) and o.get("value")
            and str(o.get("vendor", "")).lower() in VENDORS] if isinstance(data, list) else []
    return gpus + [dict(CPU)]


def parse_list(raw):
    """A list-valued retriever param: the app passes "['h100', 'pvc']" (Python text); JSON and a
    comma-separated string work too."""
    import ast
    raw = (raw or "").strip()
    if not raw:
        return []
    try:
        v = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        v = raw.split(",")
    v = v if isinstance(v, (list, tuple)) else [v]
    return [x.strip().lower() for x in v if isinstance(x, str) and x.strip()]


def e(text):
    return html.escape(str(text), quote=True)


# Same palette as the app's cards (choiceStyles.js, workdir/status strips) and the --drona-* type
# scale (website/docs/environments/styling.md); the value after each comma is a fallback.
CSS = """
<style>
.dc-lmp-create { color:#1e293b; font-size:var(--drona-text-data, 13px); }
.dc-lmp-create .muted { color:#64748b; font-size:var(--drona-text-caption, 12px); }
.dc-lmp-create .chips { display:flex; flex-wrap:wrap; gap:4px; margin-top:6px; }
.dc-lmp-create .chip { display:inline-block; font-size:var(--drona-text-caption, 12px); padding:1px 8px;
  border-radius:999px; border:1px solid #e2e8f0; background:#f1f5f9; color:#334155; white-space:nowrap; }
.dc-lmp-create .chip.accent { border-color:#d9b8b8; background:#fdf8f8; color:#500000;
  font-weight:var(--drona-weight-strong, 600); }
.dc-lmp-create .mono { font-family:var(--drona-font-mono, monospace); font-size:var(--drona-text-caption, 12px); }
.dc-lmp-create .line { display:flex; flex-wrap:wrap; align-items:center; gap:6px; }
.dc-lmp-create .foot { margin-top:8px; }
.dc-lmp-create table.avail { border-collapse:separate; border-spacing:0; min-width:360px; max-width:560px;
  border:1px solid #e2e8f0; border-radius:8px; overflow:hidden; background:#ffffff; }
.dc-lmp-create .avail th { text-align:left; font-size:var(--drona-text-caption, 12px); font-weight:var(--drona-weight-strong, 600);
  color:#64748b; background:#f8fafc; padding:6px 12px; border-bottom:1px solid #e2e8f0; }
.dc-lmp-create .avail td { font-size:var(--drona-text-data, 13px); padding:5px 12px; vertical-align:top; }
.dc-lmp-create .avail tr.start td { border-top:1px solid #e2e8f0; }
.dc-lmp-create .avail tr.inner td { border-top:1px solid #f1f5f9; }
.dc-lmp-create .avail td.type { font-weight:var(--drona-weight-strong, 600); }
.dc-lmp-create .avail td.type .muted { font-weight:var(--drona-weight-normal, 400); }
.dc-lmp-create .avail .num { text-align:right; }
.dc-lmp-create .avail td b { color:#500000; font-weight:var(--drona-weight-strong, 600); }
.dc-lmp-create .avail tr.off td { opacity:.45; }
.dc-lmp-create .intro { background:#ffffff; border:1px solid #e2e8f0; border-left:3px solid #500000;
  border-radius:8px; padding:10px 14px; margin-bottom:10px; }
.dc-lmp-create .intro p { margin:0; }
.dc-lmp-create .warn { background:#fffbeb; border:1px solid #fde68a; border-left:3px solid #d97706;
  border-radius:8px; padding:8px 14px; margin-top:8px; color:#78350f; }
.dc-lmp-create code { font-family:var(--drona-font-mono, monospace); font-size:var(--drona-text-caption, 12px);
  background:#f1f5f9; border:1px solid #e2e8f0; border-radius:4px; padding:0 4px; white-space:nowrap; }
</style>
"""


NO_FILE_WARNING = (
    "<div class='warn'><b>GPU options are not set up for this cluster yet</b>, so only CPU strategies "
    "are offered. Administrators: see \"Site files\" in Drona's installation docs (the GPU types "
    "are written when Drona is set up).</div>"
)


def card(body):
    return "<div class='dc-lmp-create'>" + CSS + body + "</div>"
