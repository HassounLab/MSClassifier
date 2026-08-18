from src.notebook.class_peak_pattern import formula_to_dict
from src.notebook.class_peak_pattern import get_formula_diff
from src.notebook.class_peak_pattern import get_spec_to_formula
from src.notebook.class_peak_pattern import get_all_tokens

import numpy as np

import pytest

def test_formula_to_dict():
    form_str = "C6HCl2O3"
    pred_form_dict = formula_to_dict(form_str)
    true_form_dict = {
        "C": 6,
        "H": 1,
        "Cl": 2,
        "O": 3
    }

    assert pred_form_dict == true_form_dict

def test_get_formula_diff():
    small_form = "C3OClN5"
    large_form = "C3O2N"

    pred_form_diff = get_formula_diff(large_form, small_form)
    true_form_diff = "O-ClN4"

    assert pred_form_diff == true_form_diff
    
def test_get_spec_to_formula():
    path_mist = "../../unittest_data/notebook/subformulae_default" #/MassSpecGymID0000001.json"
    pred_spec_forms = get_spec_to_formula(path_mist)
    true_spec_forms = {
        'MassSpecGymID0000001': (
            np.array(['C7H6', 'C6H4O3', 'C7H7NO3', 'C7H8NO3', 'C13H12O', 'C13H13NO', 'C14H12O3', 'C14H15NO3']),
            np.array([0.4952, 1.0     , 0.2829   , 0.5961   ,  0.5910  ,  0.2122   , 0.3770    , 0.8571])
        )
    } 

    assert len(pred_spec_forms) == len(true_spec_forms)
    assert len(pred_spec_forms['MassSpecGymID0000001']) == len(true_spec_forms['MassSpecGymID0000001'])
    np.testing.assert_equal(pred_spec_forms['MassSpecGymID0000001'][0], true_spec_forms['MassSpecGymID0000001'][0])
    np.testing.assert_allclose(pred_spec_forms['MassSpecGymID0000001'][1], true_spec_forms['MassSpecGymID0000001'][1], atol=0.001, rtol=0)

def test_get_all_tokens():
    form_list = ['C6', 'CO3', 'N5']
    size = 2

    true_form_list = [
        ('C6', 'CO3'),
        ('C6', 'N5'),
        ('CO3', 'N5')
    ]

    for i,curr_token in enumerate(get_all_tokens(form_list, size=size)):
        assert curr_token == true_form_list[i]
    
def test_get_all_tokens_size_3():
    form_list = ['C6', 'CO3', 'N5', 'C7']
    size = 3

    true_form_list = [
        ('C6', 'CO3', 'N5'),
        ('C6', 'CO3', 'C7'),
        ('C6', 'N5', 'C7'),
        ('CO3', 'N5', 'C7'),
    ]

    for i,curr_token in enumerate(get_all_tokens(form_list, size=size)):
        assert curr_token == true_form_list[i]

if __name__ == "__main__":
    pytest.main()
