import math
import os
import importlib
import subprocess
import sys
from pathlib import Path
from drona_utils import drona_add_error, drona_add_warning

def retrieve_loaded_modules(modules=""):
    if modules == "":
        return f""
    else:

        return f"" +modules  


def retrieve_driver_contents(mode, cancel_jobs=""):
    base = Path(__file__).resolve().parent
    
    # No mode selected arrives as "" (None / "$drona_create_manage_mode" on older Drona)
    if mode is None or mode == "$drona_create_manage_mode" or mode == "":
        return 'echo "No workflow mode selected: choose Create or Manage." >&2\nexit 1\n'
    elif mode == "create":
        file_path = base / "drivers/driver-create.sh"
        drona_add_additional_file("jobscripts/generic-job.slurm", "Job Script", preview_order=1)
    else:
        file_path = base / "drivers/driver-manage.sh"
    
    with open(file_path, 'r') as file:
        return file.read()


def import_slurm_script(importscript):
    if importscript == "" or importscript == "$drona_importscript":
        return ""

    try:
        with open(importscript, 'r', encoding='utf-8') as f:
            content = f.read()
    except (OSError, UnicodeDecodeError) as e:
        drona_add_error(f"Cannot read the imported script {importscript} ({e.__class__.__name__}). "
                        "Check that it exists on the cluster and is a text file.")
        return ""

    # Slurm only reads #SBATCH lines before the first command; in the job body they do nothing
    sbatch = [line.strip() for line in content.splitlines() if line.lstrip().startswith("#SBATCH")]
    if sbatch:
        drona_add_warning(f"The imported script has {len(sbatch)} #SBATCH line(s), e.g. \"{sbatch[0]}\". "
                          "They end up inside the job, where Slurm ignores them: set these in the RESOURCES card "
                          "(or under Additional Slurm parameters) instead.")

    prefix = "# START OF IMPORTED FILE ---\n"
    suffix = "\n# END OF IMPORTED FILE ---\n\n"

    return f"{prefix}{content}{suffix}"
