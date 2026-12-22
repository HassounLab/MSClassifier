"""src.utils.mist_subformulae: MIST's spectrum preparation and subformula assignment, used from third_party/frigid."""
import numpy as np

from src.utils.mist_subformulae import assign_subforms, ion_mz

FORM, ION = "C9H8O4", "[M+H]+"        # caffeic acid
PEAKS = [(181.0495, 100), (163.0390, 80), (145.0284, 30), (135.0441, 50), (117.0335, 20), (89.0386, 10), (250.0, 40)]


def test_ion_mz():
    assert abs(ion_mz(FORM, ION) - 181.0495) < 1e-3


def test_prepared_as_mist():
    tbl = assign_subforms(FORM, PEAKS, ION, ion_mz(FORM, ION))["output_tbl"]
    inten = dict(zip(np.round(tbl["mz"], 3), tbl["ms2_inten"]))
    assert np.isclose(inten[181.05], 1.0)                 # scaled to the base peak
    assert np.isclose(inten[163.039], np.sqrt(0.8))       # square root of 80 / 100
    assert max(tbl["mz"]) < ion_mz(FORM, ION) + 1         # the peak above the precursor is dropped


def test_no_peaks():
    assert assign_subforms(FORM, [], ION, 181.0495)["output_tbl"] is None
