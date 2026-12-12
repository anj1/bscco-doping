#!/usr/bin/env bash
# With no PHASE selection, regenerate all data, figures and checks.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/bi2212-mpl-${UID}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results logs
sha256sum -c inputs.sha256
jobs_to_check=()
start_analysis() {
    local label=$1
    shift
    echo "Running $label"
    "$@" >"logs/$label.txt" &
    jobs_to_check+=("$!")
}
finish_analyses() {
    local status=0 id
    for id in "${jobs_to_check[@]}"; do wait "$id" || status=1; done
    jobs_to_check=()
    if [[ $status -ne 0 ]]; then exit "$status"; fi
}
series() {
    local name
    for name in "$@"; do echo "Running $name"; python "$name.py"; done
}
sources() {
    if [[ -d research ]]; then python corpus.py; fi
    if [[ -f research/arXiv-1412.6088v1/Figure-3.pdf ]]; then
        python defects.py
    else
        echo "Reusing the archived defect profile"
        sha256sum -c defects.sha256
    fi
    if [[ $# -eq 1 ]]; then
        python digitize.py "$1"
        python sis_data.py "$1"
        python low_bias.py "$1"
    else
        echo "Reusing the archived digitization"
        sha256sum -c published.sha256
    fi
    python charge.py
    python mixture.py
    python certify.py
    python sensitivity.py
    python orbital_bound.py
    start_analysis bands series calibrate structure
    start_analysis orbital python orbital.py
    start_analysis fit python refit.py
    start_analysis stress series bilayer transfer scan screen
    start_analysis kernel series projected_cell predictions continuum
    finish_analyses
}
base_models() {
    start_analysis kinetic python kinetic.py
    start_analysis legacy series nonlinear supercell
    start_analysis direct series intervene normal_check
    start_analysis transfer python feedforward.py
    start_analysis peakseries series peaks spectroscopy
    start_analysis matching python empirical.py
    start_analysis bounds series envelope verify_envelope
    start_analysis absolute_fit python absolute_fit.py
    start_analysis junction_train python fit_junction.py
    start_analysis defect_test80 python defect_test.py 80
    start_analysis defect_test120 python defect_test.py 120
    finish_analyses
}
instrument() {
    start_analysis absolute_test100 python absolute_test.py 100
    start_analysis absolute_test160 python absolute_test.py 160
    start_analysis junction_test100 python junction_test.py 100
    start_analysis junction_test160 python junction_test.py 160
    start_analysis setpoint100 python setpoint.py 100
    start_analysis setpoint160 python setpoint.py 160
    start_analysis width100 python width_test.py 100
    start_analysis width160 python width_test.py 160
    start_analysis challenge python challenge.py
    start_analysis orbital_search python challenge.py orbital
    finish_analyses
}
contacts() {
    start_analysis contact100 python contact.py 100
    start_analysis contact160 python contact.py 160
    start_analysis junction100 python junction.py 100
    start_analysis redistributed100 python redistribution.py 100
    start_analysis partial100 python redistribution.py 100 partial
    start_analysis partial160 python redistribution.py 160 partial
    start_analysis fine python challenge.py repeat
    start_analysis orbital_fine python challenge.py repeat orbital
    start_analysis comparison python comparison.py
    start_analysis homogeneous python uniform_curve.py
    finish_analyses
}
alternate_charge() {
    start_analysis extended python uniform_curve.py extend
    start_analysis hartree python hartree.py
    finish_analyses
    start_analysis hartree_fit python hartree.py feed
    start_analysis local_bounds python local_bound.py
    finish_analyses
}
refinements() {
    start_analysis kinetic_test python kinetic_test.py
    start_analysis mechanisms python mechanisms.py
    start_analysis matched series matched_tip matched_test
    start_analysis box series transfer_box box_search verify_box
    finish_analyses
}
physical_checks() {
    start_analysis pair_energy python pair_energy.py
    start_analysis lifetime python lifetime.py
    start_analysis pathways series pathways filter_layer
    start_analysis junction_transfer python junction_transfer.py
    finish_analyses
}
fields() {
    start_analysis contact_bound python contact_bound.py
    start_analysis protocol python protocol_model.py
    finish_analyses
    python recovery.py pilot
    python virtual.py
    python recovery.py
    python summary_tables.py
}
verify() {
    bash check.sh
    python tests.py
    python figures.py
}
case "${PHASE:-all}" in
    all) sources "$@"; base_models; instrument; contacts; refinements; fields; physical_checks; alternate_charge; verify ;;
    sources) sources "$@" ;;
    base_models) base_models ;;
    instrument) instrument ;;
    contacts) contacts ;;
    alternate_charge) alternate_charge ;;
    refinements) refinements ;;
    physical_checks) physical_checks ;;
    fields) fields ;;
    verify) verify ;;
    *) echo 'Unknown PHASE' >&2; exit 2 ;;
esac
