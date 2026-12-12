# check if file is readable. If it isn't, stop here.
python3 read_file.py $FILE || exit 0
# FILTER_ACCEL (filter_accel: h100, pvc, cpu, ...) and FILTER_PKG (filter_pkg: kokkos, gpu, openmp,
# intel) are the checked filters. The app passes a list as Python text, e.g. "['h100', 'pvc']"
# (JSON and a comma-separated string work too) -> h100,pvc. Parsed before env.sh changes PATH.
# The validator matches packages exactly against a build's framework name.
to_csv() { python3 -c 'import sys; from accel_info import parse_list; print(",".join(parse_list(sys.argv[1])))' "$1" 2>/dev/null; }
acceleratoropts=$(to_csv "$FILTER_ACCEL")
packageopts=$(to_csv "$FILTER_PKG")
# No site file (accel_info.py): CPU only, as in the hardware filter (an empty filter would list GPU builds)
if [ -z "$acceleratoropts" ] && ! python3 -c 'import sys; from accel_info import load_accelerators; sys.exit(0 if load_accelerators() else 1)' 2>/dev/null; then
    acceleratoropts=cpu
fi
# lammps-validator (accel_info.validator_dir: LAMMPS_VALIDATOR_DIR or the site file). Not set up or
# not installed: no strategies (empty list), the preview's acceleration report says why.
VALIDATOR_DIR=$(python3 -c 'from accel_info import validator_dir; print(validator_dir())' 2>/dev/null)
[ -n "$VALIDATOR_DIR" ] && [ -f "$VALIDATOR_DIR/env.sh" ] && [ -f "$VALIDATOR_DIR/main.py" ] || { echo '[]'; exit 0; }
source "$VALIDATOR_DIR/env.sh"
"$VALIDATOR_DIR/main.py" --file "$FILE" --accelerators "$acceleratoropts" --packages "$packageopts"
