import numpy as np

# Standard elements used in CANOPUS/MIST
CHEM_ELEMS_SMALL = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'B', 'Se', 'Si', 'As']

# Monoisotopic masses
MONO_MASSES = {
    'C': 12.00000,
    'H': 1.0078250319,
    'N': 14.0030740052,
    'O': 15.9949146221,
    'P': 30.97376151,
    'S': 31.97207069,
    'F': 18.99840322,
    'Cl': 34.96885271,
    'Br': 78.9183376,
    'I': 126.904477,
    'B': 11.0093055,
    'Se': 79.9165218,
    'Si': 27.9769265,
    'As': 74.9215965,
}

VALID_MONO_MASSES = np.array([MONO_MASSES[e] for e in CHEM_ELEMS_SMALL])

# One-hot element vectors
n_elems = len(CHEM_ELEMS_SMALL)
ELEMENT_VECTORS = np.eye(n_elems)

# element_to_position: maps symbol to its one-hot row
element_to_position = {e: ELEMENT_VECTORS[i] for i, e in enumerate(CHEM_ELEMS_SMALL)}

# RDBE multipliers: 1 + C + 0.5*N - 0.5*H - 0.5*halogens
# Per element: C=+1, H=-0.5, N=+0.5, O=0, P=+0.5, S=0, F=-0.5, Cl=-0.5, Br=-0.5, I=-0.5, B=-0.5, Se=0
rdbe_mult = np.array([1.0, -0.5, 0.5, 0.0, 0.5, 0.0, -0.5, -0.5, -0.5, -0.5, -0.5, 0.0, 1.0, 0.5])

# Adduct mass offsets (mass to add to neutral mass to get ion mass)
PROTON = 1.007276
ELECTRON = 0.000549
ion_to_mass = {
    '[M+H]+':       PROTON,
    '[M-H]-':      -PROTON,
    '[M+Na]+':      22.989218,
    '[M+K]+':       38.963158,
    '[M+NH4]+':     18.034374,
    '[M+H-H2O]+':   PROTON - 18.010565,
    '[M+H-H4O2]+':  PROTON - 36.021130,
    '[M+FA+H]+':    PROTON + 44.997655,
    '[M+ACN+H]+':   PROTON + 41.052764,
    '[M+Cl]-':     -PROTON + 33.961028,
    '[M+Br]-':     -PROTON + 77.910722,
    '[M-H2O-H]-':  -PROTON - 18.010565,
    '[M+Na-2H]-':  -PROTON + 20.974668,
    '[M]-':        -ELECTRON,
    '[M]+':         ELECTRON,
}
