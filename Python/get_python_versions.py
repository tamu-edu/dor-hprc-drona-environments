import os
import json
import re
import sys

# Define the mappings for Python versions to GCCcore versions
python_to_gcccore = {
    "Python/3.12.3": "GCCcore/13.3.0",
    "Python/3.11.5": "GCCcore/13.2.0",
    "Python/3.11.3": "GCCcore/12.3.0",
    "Python/3.10.8": "GCCcore/12.2.0",
    "Python/3.10.4": "GCCcore/11.3.0",
    "Python/3.9.6": "GCCcore/11.2.0",
    "Python/3.9.5": "GCCcore/10.3.0",
    "Python/3.8.6": "GCCcore/10.2.0",
    "Python/3.8.2": "GCCcore/9.3.0",
    "Python/3.7.4": "GCCcore/8.3.0",
    "Python/3.7.0": "GCCcore/7.3.0"
}

def shared_venvs_dir():
    """Shared (site-wide) Python virtual environments: <base>/<Python|intelpython>/<version>/<env>.
    PYTHON_SHARED_VENVS_DIR, else "shared_venvs_dir" in this environment's site file site/<cluster>.json
    (cluster = DRONA_CLUSTER, lowercased); "" when neither is set: the list then has no shared environments."""
    path = os.environ.get("PYTHON_SHARED_VENVS_DIR", "").strip()
    cluster = os.environ.get("DRONA_CLUSTER", "").strip().lower()
    if not path and cluster:
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "site", cluster + ".json")) as f:
                path = str(json.load(f).get("shared_venvs_dir", "")).strip()
        except (OSError, ValueError, AttributeError):
            path = ""
    return os.path.expandvars(os.path.expanduser(path)) if path else ""


base_path = shared_venvs_dir()

def venv_modules(env_path, tool, version):
    """Modules to load before activating a venv. From pyvenv.cfg "home" when it is an EasyBuild Python
    (.../Python/3.12.3-GCCcore-13.3.0/bin -> "GCCcore/13.3.0 Python/3.12.3"), else <tool>/<version> from the
    directory layout, with the GCCcore of the table above for a Python module."""
    try:
        with open(os.path.join(env_path, "pyvenv.cfg")) as fh:
            home = next((l.split("=", 1)[1].strip() for l in fh if l.split("=", 1)[0].strip() == "home"), "")
    except OSError:
        home = ""
    m = re.search(r"/Python/(\d+\.\d+\.\d+)-GCCcore-([\d.]+)/", home + "/")
    if m:
        return "GCCcore/%s Python/%s" % (m.group(2), m.group(1))
    module = "%s/%s" % (tool, version)
    return ("%s %s" % (python_to_gcccore.get(module, ""), module)).strip()


# TODO use modulair to get shared envs
def get_python_environments(base_path):
    """Shared venvs (a directory with bin/activate) in either layout:
    <base>/<version>/<env> (Python) or <base>/<tool>/<version>/<env> (tool: Python, intelpython, ...)."""
    environments = []

    def subdirs(path):
        try:
            return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))
        except OSError:
            return []

    def add(tool, version, version_path):
        for env_name in subdirs(version_path):
            env_path = os.path.join(version_path, env_name)
            activate_path = os.path.join(env_path, "bin", "activate")
            if os.path.isfile(activate_path):
                environments.append({
                    "label": "%s (%s/%s)" % (env_name, tool, version),
                    "value": ("module load %s; \nsource %s" % (venv_modules(env_path, tool, version), activate_path)).strip()
                })

    try:
        for top in subdirs(base_path):
            top_path = os.path.join(base_path, top)
            if re.match(r"\d+(\.\d+)*$", top):        # <base>/<version>/<env>
                add("Python", top, top_path)
            else:                                        # <base>/<tool>/<version>/<env>
                for version in subdirs(top_path):
                    add(top, version, os.path.join(top_path, version))
    except Exception as e:
        print("Unexpected error: %s" % e, file=sys.stderr)
    return environments

# Generate and output the JSON
config = get_python_environments(base_path) if base_path and os.path.isdir(base_path) else []
print(json.dumps(config, indent=2))
