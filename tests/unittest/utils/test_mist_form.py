import pytest

import numpy as np

from src.utils.mist_form import formula_to_dense
from src.utils.mist_form import cross_sum
from src.utils.mist_form import rdbe_filter
from src.utils.mist_form import get_all_subsets
from src.utils.mist_form import assign_subforms

def test_formula_to_dense():
    formula_str = "C6H12"

    formula_vec = formula_to_dense(formula_str)

    from src.definitions import CHEM_ELEMS_SMALL
    C_index = CHEM_ELEMS_SMALL.index('C')
    H_index = CHEM_ELEMS_SMALL.index('H')

    assert formula_vec.ndim == 1

    for i in range(formula_vec.shape[0]):
        ele_count = formula_vec[i]
        if i == C_index:
            assert ele_count == 6
        elif i == H_index:
            assert ele_count == 12
        else:
            assert ele_count == 0

def test_cross_sum():
    x = np.array([
        [1, 3, 5, 2],
        [1, 7, 2, 3]
    ])

    y = np.array([
        [2, 1, 7, 2],
        [0, 1, 0, 0],
        [5, 5, 5, 1]
    ])

    pred_cross_sum_list = cross_sum(x,y)
    true_cross_sum_list = np.array([
        [3, 4, 12, 4],
        [3, 8, 9, 5],
        [1, 4, 5, 2],
        [1, 8, 2, 3],
        [6, 8, 10, 3],
        [6, 12, 7, 4]
    ])

    np.testing.assert_equal(pred_cross_sum_list, true_cross_sum_list)

def test_rdbe_filter():
    formula_list = np.vstack([
        formula_to_dense('CH7').reshape((1, -1)),
        formula_to_dense('C2H6').reshape((1, -1)),
        formula_to_dense('C3H6').reshape((1, -1)),
    ])

    pred_filter_inds = rdbe_filter(formula_list)
    true_filter_inds = np.array([1, 2])

    np.testing.assert_equal(pred_filter_inds, true_filter_inds)

def test_get_all_subsets():
    formula = "C3H3"
    pred_all_formula, pred_all_mass = get_all_subsets(formula)

def test_assign_subforms():
    formula = 'C6H6'
    spec = np.array([
        [79.05422664, 999],
        [78.04640161, 329]
    ])

    res = assign_subforms(formula, spec, '[M+H]+')

    print(res)

if __name__ == "__main__":
    pytest.main()
