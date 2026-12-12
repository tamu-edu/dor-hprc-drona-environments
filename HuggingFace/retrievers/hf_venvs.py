"""Options for the Software dropdown (see retrieve_hf_venvs.sh). Values:
auto | site:<activate path> | modulair:<venv name> | path   (resolved by utils.setup_hf_env).
Only environments whose PyTorch suits the accelerator are listed."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from site_config import (WORKFLOWS, automatic_software, fits_device, gpu_device, load_site, missing,  # noqa: E402
                         software_name, software_options, torch_device)

workflow = os.environ.get("WORKFLOW", "").strip()
if workflow not in WORKFLOWS:
    workflow = "inference"
device = gpu_device(os.environ.get("GPU", ""))
XPU = bool(load_site().get("xpu_types"))

options = software_options()
complete, partial = [], []
for value, label, found, _shared in options:
    if found is not None and not fits_device(found, device):
        continue   # built for the other kind of GPU
    lacks = "" if found is None else ", ".join(missing(found, workflow)[0])
    if lacks:
        label += " (lacks %s)" % lacks
    elif XPU and found and torch_device(found.get("torch")) != "cpu":   # a cluster with both kinds: say which
        label += " (for %s)" % ("Intel GPUs" if torch_device(found["torch"]) == "xpu" else "NVIDIA GPUs")
    (partial if lacks or found is None else complete).append({"value": value, "label": label})

pick = automatic_software(missing({}, workflow)[0], device, options)
auto = "Automatic: " + software_name(pick[0]) if pick else "Automatic: none fits, pick one below"
print(json.dumps([{"value": "auto", "label": auto}] + complete + partial
                 + [{"value": "path", "label": "Other: path to a virtual environment"}]))
