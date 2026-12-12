import os
import re
import shlex
from pathlib import Path

from drona_utils import drona_add_error, drona_add_note, drona_add_warning

# Slurm checks (retrieve_slurm_params), job cancel, workflow actions and CPU/GPU monitoring come from
# runtime_support/drona_runtime_utils through the map.json "$include" entries.


def retrieve_driver_contents(mode, cancel_jobs=""):
    base = Path(__file__).resolve().parent

    # No mode selected arrives as "" (None / "$drona_create_manage_mode" on older Drona)
    if mode is None or mode == "$drona_create_manage_mode" or mode == "":
        return 'echo "No workflow mode selected: choose Create or Manage." >&2\nexit 1\n'
    elif mode == "create":
        file_path = base / "drivers/driver-create.sh"
        drona_add_additional_file("jobscripts/python-job.slurm", "Job Script", preview_order=1)
    else:
        file_path = base / "drivers/driver-manage.sh"

    with open(file_path, 'r') as file:
        return file.read()


# Run when no main script is selected: prints the Python version, so a first job runs as-is
EXAMPLE_SCRIPT = '-c "import platform; print(\'Python\', platform.python_version(), \'on\', platform.node())"'

VENV_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def _unset(value, name):
    """True for an empty form value (or its unreplaced $placeholder)."""
    return value is None or str(value).strip() in ("", "$" + name)


def python_main_script(mainscript):
    """The argument for `python3` in the job script, with checks at generate time."""
    if _unset(mainscript, "mainscript"):
        drona_add_note("No main Python script selected: the job prints the Python version instead. "
                       "Pick your script under Main Python script, or edit the job script.")
        return EXAMPLE_SCRIPT
    script = str(mainscript).strip()
    if not script.endswith(".py"):
        drona_add_warning(f"{script} doesn't end in .py. Python runs it anyway; check that it's the right file.")
    # An uploaded file is a bare name in the job directory; only cluster paths can be checked here
    if os.path.isabs(script) and not os.path.isfile(script):
        drona_add_warning(f"Cannot find {script} on the cluster. Check the path, or upload the file.")
    return shlex.quote(script)


def setup_python_env(penv, pythonVersionDropdown, createEnvName, currentEnvDropdown, sharedEnvDropdown):
    if penv == "private" and _unset(currentEnvDropdown, "currentEnvDropdown"):
        drona_add_error("Pick one of your virtual environments, or choose another Python environment.")
    elif penv == "shared" and _unset(sharedEnvDropdown, "sharedEnvDropdown"):
        drona_add_error("Pick a shared virtual environment, or choose another Python environment.")
    elif penv == "create":
        if _unset(createEnvName, "createEnvName"):
            drona_add_error("Enter a name for the new virtual environment.")
        elif not VENV_NAME.match(str(createEnvName).strip()):
            drona_add_error(f"\"{createEnvName}\" can't be used as a virtual environment name: "
                            "use only letters, numbers, hyphens and underscores.")
    if penv == "module":
        # defined statically, not a good solution  TODO retrieve modules dynamically
        return f"# Load latest Python module\nmodule load GCCcore/13.3.0 Python/3.12.3 "
    elif penv == "private":
        return f"#Setup private virtual environment\n"+currentEnvDropdown
    elif penv == "create":
        if createEnvName=="":
            return f""
        else:
            return f"#Create new virtual env\n"+pythonVersionDropdown+"\ncreate_venv " + createEnvName + f"\nsource activate_venv " + createEnvName
    elif penv == "shared":
        return f"#Setup shared virtual environment\n"+sharedEnvDropdown
    else:
        return f""
