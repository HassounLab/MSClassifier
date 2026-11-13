import re
import warnings
import numpy as np

from rdkit import Chem
from functools import reduce

from src.definitions_canopus import *

def formula_to_dense(chem_formula: str) -> np.ndarray:
    """ Given a chemical formula string convert into atom counts, stored in order of elements based on defintions.py

    :param chem_formula: chemical formula string
    :type chem_formula: str

    :return: **formula_vec** array of counts of each element in the formula
    :rtype: np.array [D_num_elements] int
    """

    total_onehot = []
    for (chem_symbol, num) in re.findall("([A-Z][a-z]*)([0-9]*)", chem_formula):
        # Convert num to int
        num = 1 if num == "" else int(num)
        one_hot = element_to_position[chem_symbol].reshape(1, -1)
        one_hot_repeats = np.repeat(one_hot, repeats=num, axis=0)
        total_onehot.append(one_hot_repeats)

    # Check if null
    if len(total_onehot) == 0:
        dense_vec = np.zeros(len(element_to_position))
    else:
        dense_vec = np.vstack(total_onehot).sum(0)

    return dense_vec

def cross_sum(x, y):
    """ Calculates the sum between each pair of rows in the 2 given parameters. Results are flattened into a list of row pair sums

    Order stored comparing each row of y compared to each row of x, followed by next y, etc.

    :param x: first array to pairwise sum each row aginst
    :type x: np.array [N_num_rows x D_cols]
    :param y: second array to pairwise sum each row aginst
    :type y: np.array [M_num_rows x D_cols]

    :return: **cross_sum_list** - sum of each pairwise of row vectors all concanated togethor
    :rtype: np.array [N_num_rows * M_num_rows x D_cols]
    """
    return (np.expand_dims(x, 0) + np.expand_dims(y, 1)).reshape(-1, y.shape[-1])

def rdbe_filter(form_vec_list):
    """ Applied RDBE filter to find formulas which have a a ring double bond equvilant (RDBE) atleast 0. This finds formulas that are likely valid

    RDBE is calculated as: 1 + num_carbon + 0.5 * num_nitrogen_family_atoms - 0.5 * num_halogen_family_atoms - 0.5 * num_hydrogen

    :param form_vec_list: an array where each row is a formula specifying the number of elements in the formula at each index of the row
    :type from_vec_list: np.array [N_num_formulas x D_num_elements] int

    :return: **filter_inds** - specifies indicies of which formulas in `form_vec_list` pass the rdbe filter
    :rtype: np.array [F_filtered_formulas] int
    """

    rdbe_total = 1 + 0.5 * form_vec_list.dot(rdbe_mult)
    filter_inds = np.argwhere(rdbe_total >= 0).flatten()
    return filter_inds

def get_all_subsets_dense(
    dense_formula, element_vectors, max_mass=None
) -> (np.ndarray, np.ndarray):
    """ Obtains all possible subformula of given parent formula that passes RDBE filter

    :param dense_formula: parent chemical formula which all subformulas are built from. Array of atom counts in each element
    :type dense_formula: np.array [E_num_elements] int
    :param element_vectors: one-hot vector for each element, storing the one-hot of the ith element as the ith row. One-hot order of positive bit in vector matches order of elements in defintions.py
    :type element_vectors: np.array [D_num_elements x D_num_elements] 

    :return: **cross_prod** - array where each row provides a valid possible subformula, storing atom counts in each row
    :rtype: np.array [N_num_formula x D_num_elements]
    :return: **all_masses** - array specifying the mass in daltons of each formula
    :rtype: np.array [N_num_formula]
    """

    non_zero = np.argwhere(dense_formula > 0).flatten()

    vectorized_formula = []
    for nonzero_ind in non_zero:
        max_count = dense_formula[nonzero_ind]
        if max_mass is not None:
            elem_mass = VALID_MONO_MASSES[nonzero_ind]
            if elem_mass > 0:
                max_count = min(max_count, int(max_mass / elem_mass))
        temp = element_vectors[nonzero_ind] * np.arange(
            0, max_count + 1
        ).reshape(-1, 1)
        vectorized_formula.append(temp)

    zero_vec = np.zeros((1, element_vectors.shape[-1]))
    cross_prod = reduce(cross_sum, vectorized_formula, zero_vec)

    cross_prod_inds = rdbe_filter(cross_prod)
    cross_prod = cross_prod[cross_prod_inds]
    all_masses = cross_prod.dot(VALID_MONO_MASSES)
    return cross_prod, all_masses

def get_all_subsets(chem_formula: str, max_mass: float = None):
    """ Obtains all possible subformula of given parent formula that passes RDBE filter

    :param chem_formula: parent chemical formula which all subformulas are built from
    :type chem_formula: str

    :return: **cross_prod** - array where each row provides a valid possible subformula, storing atom counts in each row
    :rtype: np.array [N_num_formula x D_num_elements]
    :return: **all_masses** - array specifying the mass in daltons of each formula
    :rtype: np.array [N_num_formula]
    """
    dense_formula = formula_to_dense(chem_formula)
    return get_all_subsets_dense(dense_formula, element_vectors=ELEMENT_VECTORS, max_mass=max_mass)

def clipped_ppm(mass_diff: np.ndarray, parentmass: np.ndarray) -> np.ndarray:
    """ Calculates ppm of mass difference of theoretical formula to peak, but clips peak masses less than 200, assigning them to 200

    Args:
        mass_diff (np.ndarray): mass_diff
        parentmass (np.ndarray): parentmass

    Returns:
        np.ndarray:
    """
    parentmass_copy = parentmass * 1
    parentmass_copy[parentmass < 200] = 200
    ppm = mass_diff / parentmass_copy * 1e6
    return ppm

def vec_to_formula(form_vec):
    """vec_to_formula."""
    build_str = ""
    for i in np.argwhere(form_vec > 0).flatten():
        el = CHEM_ELEMS_SMALL[i]
        ct = int(form_vec[i])
        new_item = f"{el}{ct}" if ct > 1 else f"{el}"
        build_str = build_str + new_item
    return build_str

def assign_subforms(form, spec, ion_type, mass_diff_thresh=15):
    """_summary_

    Args:
        form (str): parent formula as a string
        spec (np.array [N x 2]): mz, intensity pairs 
        ion_type (str): adduct string
        mass_diff_thresh (int): ppm of mass diff Defaults to 15.

    Returns:
        dict: result stored into a dict
    """
    # MIST expects relative intensities (base peak = 1) and uses them as given at inference.
    # Raw counts are detected and rescaled by the base peak of this (full) spectrum.
    spec = np.array(spec, dtype=float, copy=True)
    if len(spec) > 0 and spec[:, 1].max() > 1:
        warnings.warn('assign_subforms: intensities > 1 (raw counts) detected; rescaling to base peak = 1')
        spec[:, 1] = spec[:, 1] / spec[:, 1].max()
    max_peak_mass = spec[:, 0].max() if len(spec) > 0 else None
    cross_prod, masses = get_all_subsets(form, max_mass=max_peak_mass)
    spec_masses, spec_intens = spec[:, 0], spec[:, 1]

    ion_masses = ion_to_mass[ion_type]
    masses_with_ion = masses + ion_masses
    ion_types = np.array([ion_type] * len(masses_with_ion))


    mass_diffs = np.abs(spec_masses[:, None] - masses_with_ion[None, :])

    formula_inds = mass_diffs.argmin(-1)
    min_mass_diff = mass_diffs[np.arange(len(mass_diffs)), formula_inds]
    rel_mass_diff = clipped_ppm(min_mass_diff, spec_masses)

    # Filter by mass diff threshold (ppm)
    valid_mask = rel_mass_diff < mass_diff_thresh
    spec_masses = spec_masses[valid_mask]
    spec_intens = spec_intens[valid_mask]
    min_mass_diff = min_mass_diff[valid_mask]
    rel_mass_diff = rel_mass_diff[valid_mask]
    formula_inds = formula_inds[valid_mask]


    formulas = np.array([vec_to_formula(j) for j in cross_prod[formula_inds]])
    formula_masses = masses_with_ion[formula_inds]
    ion_types = ion_types[formula_inds]

    # Build mask for uniqueness on formula and ionization
    # note that ionization are all the same for one subformula assignment
    # hence we only need to consider the uniqueness of the formula
    formula_idx_dict = {}
    uniq_mask = []
    for idx, formula in enumerate(formulas):
        uniq_mask.append(formula not in formula_idx_dict)
        gather_ind = formula_idx_dict.get(formula, None)
        if gather_ind is None:
            continue
        spec_intens[gather_ind] += spec_intens[idx]
        formula_idx_dict[formula] = idx

    spec_masses = spec_masses[uniq_mask]
    spec_intens = spec_intens[uniq_mask]
    min_mass_diff = min_mass_diff[uniq_mask]
    rel_mass_diff = rel_mass_diff[uniq_mask]
    formula_masses = formula_masses[uniq_mask]
    formulas = formulas[uniq_mask]
    ion_types = ion_types[uniq_mask]

    # To calculate explained intensity, preserve the original normalized
    # intensity
    if spec_intens.size == 0:
        output_tbl = None
    else:
        output_tbl = {
            "mz": list(spec_masses),
            "ms2_inten": list(spec_intens),
            "mono_mass": list(formula_masses),
            "abs_mass_diff": list(min_mass_diff),
            "mass_diff": list(rel_mass_diff),
            "formula": list(formulas),
            "ions": list(ion_types),
        }
    output_dict = {
        "cand_form": form,
        "cand_ion": ion_type,
        "output_tbl": output_tbl,
    }
    return output_dict

