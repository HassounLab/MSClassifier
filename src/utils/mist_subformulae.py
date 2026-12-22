"""Subformula assignment exactly as MIST's training data was prepared.

FRIGID's process_spec_file (merge peaks at 4-decimal m/z, drop peaks above precursor m/z + 1, scale to
base peak = 1, square root, keep the 60 most intense above 0.001), then FRIGID's assign_subforms.
The code is used from third_party/frigid, not copied.
"""
import sys
import types
from pathlib import Path

import numpy as np

FRIGID_SRC = Path(__file__).resolve().parents[2] / "third_party" / "frigid" / "src"


def _register_mist():
    """Register FRIGID's mist and mist.data package folders without running their __init__.py, which
    imports FRIGID's training-data code (h5py, dlm, ...) that subformula assignment does not need."""
    if str(FRIGID_SRC) not in sys.path:
        sys.path.insert(0, str(FRIGID_SRC))
    for pkg in ("mist", "mist.data"):
        m = types.ModuleType(pkg)
        m.__path__ = [str(Path(FRIGID_SRC, *pkg.split(".")))]
        sys.modules.setdefault(pkg, m)


_register_mist()
from mist.utils.spectra_utils import assign_subforms as _mist_assign_subforms  # noqa: E402
from mist.utils.spectra_utils import process_spec_file  # noqa: E402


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
