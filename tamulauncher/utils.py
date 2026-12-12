import math
import shlex
from pathlib import Path

from drona_utils import drona_add_additional_file, drona_add_mapping, drona_add_message
from drona_runtime_utils import cluster_max_cores, retrieve_slurm_params


def _value(v):
    """Field value, or "" when the field is unset (None, "" or the unmapped "$name")."""
    if v is None:
        return ""
    v = str(v).strip()
    return "" if v.startswith("$") else v


def _int(v, default):
    v = _value(v)
    return int(v) if v.isdigit() else default


def retrieve_driver_contents(mode, cancel_jobs=""):
    """Create mode submits jobscripts/tamulauncher-job.slurm with the shared sbatch driver,
    manage mode runs the cancel/delete actions."""
    base = Path(__file__).resolve().parent

    if _value(mode) == "":
        return 'echo "No workflow mode selected: choose Create or Manage." >&2\nexit 1\n'
    if mode == "create":
        file_path = base / "drivers/driver-create.sh"
        drona_add_additional_file("jobscripts/tamulauncher-job.slurm", "Job Script", preview_order=1)
    else:
        file_path = base / "drivers/driver-manage.sh"

    with open(file_path, 'r') as file:
        return file.read()


def _plan(nodes, commandspernode, threads, warn=True):
    """(nodes, commands per node, threads per command) as the job will run them.

    Commands per node defaults to as many as fit on a node. Threads are capped at the cores per node,
    and reduced when commands x threads does not fit; with warn, each change is reported."""
    say = (lambda text: drona_add_message(text, "warning")) if warn else (lambda text: None)
    n = max(_int(nodes, 1), 1)
    t = max(_int(threads, 1), 1)
    c = _int(commandspernode, 0)

    maxcores = cluster_max_cores()
    if maxcores:
        if t > maxcores:
            say(f"Threads per command reduced from {t} to {maxcores} (cores per node).")
            t = maxcores
        if c > maxcores:
            say(f"Commands per node reduced from {c} to {maxcores} (cores per node).")
            c = maxcores
        if c == 0:
            c = maxcores // t
        elif c * t > maxcores:
            newt = max(maxcores // c, 1)
            say(f"commands per node x threads per command cannot exceed {maxcores} cores per node. "
                f"Reducing #threads per command from {t} to {newt}.")
            t = newt
    elif c == 0:
        say("Cores per node unknown on this cluster: running 1 command per node. "
            "Set #commands per node to run more.")
        c = 1
    return n, max(c, 1), t


def retrieve_tamulauncher_slurm_params(nodes, commandspernode, threads, memory, walltime, account, extra):
    """One launcher task per node with commands-per-node x threads-per-command cores (see _plan).
    Adds CPN/CPUPT for the job script; the shared cluster checks add TASKS/NODES/CPUS/MEM/TIME/PARTITION."""
    n, c, t = _plan(nodes, commandspernode, threads)

    drona_add_mapping("CPN", str(c))
    drona_add_mapping("CPUPT", str(t))

    return retrieve_slurm_params(str(n), str(n), str(c * t), _value(memory), "", "", _value(walltime),
                                 _value(account), _value(extra))


def _lines_note(numbers):
    """'line 3' / 'lines 3, 8 and 12' / 'lines 3, 8, 12, … (7 in all)'"""
    shown = [str(n) for n in numbers[:3]]
    if len(numbers) == 1:
        return f"line {shown[0]}"
    if len(numbers) <= 3:
        return f"lines {', '.join(shown[:-1])} and {shown[-1]}"
    return f"lines {', '.join(shown)}, … ({len(numbers)} in all)"


def _check_commands(cfile, text, nodes, commandspernode, threads, src=None):
    """Checks on the commands' content and on how they fit the requested nodes / slots.
    src names them in messages (default "Commands file <cfile>")."""
    src = src or f"Commands file {cfile}"
    lines = text.split("\n")
    commands = [(i + 1, line.rstrip("\r")) for i, line in enumerate(lines) if line.strip()]
    if not commands:
        drona_add_message(f"{src} is empty.", "error")
        return

    # Windows line endings: every command would end in an invisible \r
    if "\r\n" in text:
        drona_add_message(f"{src} has Windows line endings (CRLF): each command would end in an "
                          f"invisible \\r and usually fail (e.g. \"command not found\"). Convert it with "
                          f"dos2unix {shlex.quote(cfile)}.", "warning")

    # A job script instead of a list of commands
    first = commands[0][1].lstrip()
    sbatch = [n for n, line in commands if line.lstrip().startswith("#SBATCH")]
    if first.startswith("#!") or sbatch:
        what = "starts with #!" if first.startswith("#!") else f"has #SBATCH lines ({_lines_note(sbatch)})"
        drona_add_message(f"{src} {what}: it looks like a job script, not a list of commands. "
                          "tamulauncher runs every line as a separate command.", "warning")

    # Commands sent to the background finish at once for tamulauncher
    background = [n for n, line in commands if line.rstrip().endswith("&") and not line.rstrip().endswith("&&")]
    if background:
        drona_add_message(f"{src}: {_lines_note(background)} end in '&'. A command sent to the "
                          "background counts as finished right away, so the job can end before it does. "
                          "Remove the '&'.", "warning")

    # How the commands fit the slots (nodes x commands per node)
    n, c, _ = _plan(nodes, commandspernode, threads, warn=False)
    ncmd, slots = len(commands), n * c
    if n > ncmd:
        drona_add_message(f"{n} nodes for {ncmd} command{'s' if ncmd != 1 else ''}: "
                          f"{n - ncmd} node{'s' if n - ncmd != 1 else ''} would get nothing to run. "
                          f"Use {ncmd} node{'s' if ncmd != 1 else ''} or fewer.", "warning")
    elif ncmd * 2 <= slots:
        per_node = math.ceil(ncmd / n)
        if _value(commandspernode):
            hint = "Use fewer nodes or fewer commands per node."
        else:
            hint = (f"Commands per node is empty, so it is as many as fit ({c}); set it to {per_node} to request "
                    "only the cores the commands use.")
        drona_add_message(f"{ncmd} commands, but {n} node{'s' if n != 1 else ''} x {c} at a time = {slots} slots: "
                          f"most of the requested cores would stay idle. {hint}", "warning")
    elif ncmd > slots:
        rounds = math.ceil(ncmd / slots)
        drona_add_message(f"{ncmd} commands on {n} node{'s' if n != 1 else ''} x {c} at a time: about {rounds} "
                          f"rounds. Set the run time to about {rounds} x the time one command needs, plus some "
                          "margin.", "note")


INLINE_COMMANDS_FILE = "commands.txt"


def _inline_commands(commands, nodes, commandspernode, threads):
    """The commands box, written to commands.txt in the workflow directory (empty lines and # lines dropped)."""
    lines = [line.rstrip() for line in commands.replace("\r\n", "\n").split("\n")]
    lines = [line for line in lines if line.strip() and not line.lstrip().startswith("#")]
    text = "\n".join(lines) + "\n" if lines else ""
    _check_commands(INLINE_COMMANDS_FILE, text, nodes, commandspernode, threads, src="The commands box")
    drona_add_additional_file(content=text, name=INLINE_COMMANDS_FILE,
                              preview_name="Commands (%d)" % len(lines), preview_order=2)
    return INLINE_COMMANDS_FILE


def retrieve_commandsfile(cfile="", mode="", nodes="", commandspernode="", threads="", commands=""):
    """Commands file path for tamulauncher (quoted), with checks on the commands and on how they
    fit the requested nodes. A selected file wins; otherwise the commands box is written to
    commands.txt. Manage mode has no commands, so nothing is checked there."""
    if _value(mode) == "manage":
        return ""
    cfile = _value(cfile)
    commands = "" if commands is None or str(commands).startswith("$") else str(commands)
    if cfile == "":
        if commands.strip():
            return _inline_commands(commands, nodes, commandspernode, threads)
        drona_add_message("No commands: type them in the commands box or select a commands file.", "error")
        return ""
    if commands.strip():
        drona_add_message(f"Commands file {cfile} is selected, so the commands box is not used.", "note")
    try:
        with open(cfile, "rb") as f:
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        drona_add_message(f"Cannot read commands file {cfile}. Check that it exists on the cluster.", "warning")
        return shlex.quote(cfile)
    _check_commands(cfile, text, nodes, commandspernode, threads)
    return shlex.quote(cfile)


def retrieve_norestart(norestart=""):
    return "--norestart" if _value(norestart) else ""


def retrieve_module_lines(modules=""):
    """The job script's module load line: WebProxy plus the modules picked in the form.

    The picker's list starts with the chosen toolchain, if any (e.g.
    "foss/2024a OpenMPI/4.1.6"), so one `module load` loads them as one stack."""
    return " ".join(["module load WebProxy"] + _value(modules).split())
