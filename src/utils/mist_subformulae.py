"""Subformula assignment exactly as MIST's training data was prepared.

FRIGID's process_spec_file (merge peaks at 4-decimal m/z, drop peaks above precursor m/z + 1, scale to
base peak = 1, square root, keep the 60 most intense above 0.001), then FRIGID's assign_subforms.
The code is used from third_party/frigid, not copied.
"""
import numpy as np

from src.utils.frigid import use_mist

use_mist()
from mist.utils.spectra_utils import assign_subforms as _mist_assign_subforms  # noqa: E402
from mist.utils.spectra_utils import process_spec_file  # noqa: E402
from mist.utils.chem_utils import VALID_MONO_MASSES, formula_to_dense, ion_to_mass  # noqa: E402


def assign_subforms(form, peaks, ion_type, precursor_mz, mass_diff_thresh=20):
    """form: neutral precursor formula; peaks: (N, 2) m/z, intensity (raw or relative);
    ion_type: adduct string; precursor_mz: precursor m/z (PEPMASS / parentmass).
    mass_diff_thresh: ppm; 20 is what FRIGID used for MassSpecGym (largest stored error 19.97 ppm).
    Returns {"cand_form", "cand_ion", "output_tbl"}; output_tbl is None if no peak gets a subformula."""
    empty = {"cand_form": form, "cand_ion": ion_type, "output_tbl": None}
    peaks = np.array(peaks, dtype=float, copy=True).reshape(-1, 2)
    if len(peaks) == 0:
        return empty
    try:
        spec = process_spec_file({"parentmass": float(precursor_mz)}, [(None, peaks)])
    except ValueError:          # every peak above the precursor
        return empty
    if spec is None or len(spec) == 0:
        return empty
    return _mist_assign_subforms(form, spec, ion_type, mass_diff_thresh=mass_diff_thresh)


def ion_mz(formula, ion_type):
    """m/z of the neutral formula with adduct ion_type, from MIST's element and adduct masses."""
    return float(formula_to_dense(formula).dot(VALID_MONO_MASSES)) + ion_to_mass[ion_type]
