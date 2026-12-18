
import os
import sys
import tempfile
import shutil
from types import SimpleNamespace
import numpy as np
import torch

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
# the model files (config.json, classes.json, model.safetensors): MSCLASSIFIER_LOCAL if set, else this folder
MODEL_DIR = os.environ.get('MSCLASSIFIER_LOCAL') or HERE
if not os.path.exists(os.path.join(MODEL_DIR, 'model.safetensors')):
    sys.exit(f'model.safetensors not found in {MODEL_DIR}; download it as described in app/README.md.')
sys.path.insert(0, HERE)
from msclassifier import MSClassifier, smiles_to_fp, load_fingerprints  # noqa: E402
MODEL = MSClassifier.from_pretrained(MODEL_DIR)

# FRIGID's mist package and the MIST weights: FRIGID_ROOT if set, else third_party/frigid in this repository
FRIGID_ROOT = os.environ.get("FRIGID_ROOT") or os.path.normpath(os.path.join(HERE, "..", "third_party", "frigid"))
MIST_CKPT = os.environ.get("MIST_CKPT", os.path.join(FRIGID_ROOT, "checkpoints", "mist_msg.pt"))
ION_LST = ["[M+H]+", "[M+Na]+"]                      # replaced by MIST's full list below if MIST loads
try:
    sys.path.insert(0, os.path.join(FRIGID_ROOT, "src"))       # FRIGID's mist package
    sys.path.insert(0, os.path.join(HERE, "spectra"))
    # Load only the MIST modules inference needs. Registering these two package folders directly skips
    # their __init__.py, which imports FRIGID's training-data code (h5py, safe-mol, transformers, ...).
    import types
    for _pkg in ("mist", "mist.data"):
        _m = types.ModuleType(_pkg)
        _m.__path__ = [os.path.join(FRIGID_ROOT, "src", *_pkg.split("."))]
        sys.modules.setdefault(_pkg, _m)
    import spectra_to_fp as s2f
    from run_mist_inference import load_mist_encoder
    from mist.utils.chem_utils import ION_LST                  # adduct strings MIST supports
    MIST = load_mist_encoder(MIST_CKPT, torch.device("cpu"))
    MIST_ERROR = None
except Exception as e:
    MIST, MIST_ERROR = None, repr(e)
    print("spectrum route disabled:", MIST_ERROR)

LEVELS = ['superclass', 'class', 'subclass']
ENABLED_LEVELS = ['class']


def classify(smiles_text, levels, top_k):
    smiles = [line.strip() for line in smiles_text.splitlines() if line.strip()]

    if not smiles:
        raise gr.Error('SMILES is empty, need user input.')
    if not levels:
        raise gr.Error('Levels input is empty, need user input.')

    X, ok = smiles_to_fp(smiles)
    bad = [s for s, good in zip(smiles, ok) if not good]
    X = X[ok]
    smiles = [s for s, good in zip(smiles, ok) if good]

    if not smiles:
        raise gr.Error(f'No FPs parsed from SMILES. Bad inputs: {", ".join(bad)}')

    notes = [f'Skipped: {", ".join(bad)}'] if bad else []
    return make_outputs(X, smiles, levels, top_k, notes)

def make_outputs(X, ids, levels, top_k, notes):
    """
        X: (N, 4096) array
        ids: list of N labels
        levels: list[str]
        top_k: number
        notes: list[str] of extra lines for the status (e.g. skipped inputs; may be empty).
    Returns (df, path, status)
    """

    df = MODEL.predict_df(X, ids, levels=levels, top_k=int(top_k))

    path = os.path.join(tempfile.mkdtemp(), "predictions.tsv")
    df.to_csv(path, sep="\t", index=False)


    status = f'Class scores (0–1) predicted for {len(ids)} inputs.'
    if notes:
        status += ' ' + ' '.join(notes)
    return df, path, status


def classify_fingerprints(fp_file, levels, top_k):
    if fp_file is None:
        raise gr.Error('Upload a fingerprint file.')
    # uploaded files are never unpickled (that could run code on the server): no .pkl, and .npy/.npz must be plain arrays
    ext = os.path.splitext(fp_file)[1].lower()
    if ext not in ('.npy', '.npz', '.csv', '.tsv'):
        raise gr.Error('Upload a .npy, .npz, .csv or .tsv file.')
    if ext in ('.npy', '.npz'):
        try:
            z = np.load(fp_file, allow_pickle=False)
            if ext == '.npz':
                [z[k] for k in z.files]
        except ValueError:
            raise gr.Error('The file holds Python objects, which are not loaded for safety. Save fingerprints as numeric arrays and ids as strings.')
    if not levels:
        raise gr.Error('Levels input is empty, need user input.')
    try:
        ids, X = load_fingerprints(fp_file)
    except ValueError as e:
        raise gr.Error(str(e))
    return make_outputs(X, ids, levels, top_k, [f'Fingerprint values range {X.min():.3g} to {X.max():.3g}.'])


def split_line(text):
    # try comma, then if no split, try plain split, which catches space and tab
    text_list = text.split(',')
    if len(text_list) == 1:
        text_list = text_list[0].split()
    try:
        text_list = [float(x.strip()) for x in text_list]
    except ValueError:
        raise gr.Error(f'Could not read peak line: {text!r}')
    if len(text_list) != 2:
        raise gr.Error(f'Peak line needs exactly two numbers (m/z and intensity): {text!r}')
    return text_list


def classify_spectrum(peaks_text, formula, adduct, levels, top_k):
    if MIST is None:
        raise gr.Error(f'Spectrum route unavailable: {MIST_ERROR}')
    if not levels:
        raise gr.Error('Levels input is empty, need user input.')

    peaks_lines = [x for x in peaks_text.splitlines() if x.strip()]
    if not peaks_lines:
        raise gr.Error('No peaks entered.')
    peaks = np.array([split_line(x) for x in peaks_lines], dtype=float)   # (n, 2): m/z, intensity

    formula = formula.strip()
    if not formula:
        raise gr.Error('Empty formula.')

    # one spectrum, in the dict format spectra_to_fp expects
    spec = {'id': 'spectrum_1', 'formula': formula, 'adduct': adduct, 'peaks': peaks}

    s2f.RESCALED['peaks'].clear()               # forget spectra rescaled on earlier clicks
    tmp = tempfile.mkdtemp(prefix='subform_')   # write_from_peaks writes one JSON per spectrum here
    try:
        # assign subformulae to the peaks: ok = [(id, formula)], skipped = [(id, reason)]
        ok, skipped = s2f.write_from_peaks([spec], tmp, 15)
        if not ok:
            raise gr.Error(skipped[0][1])
        # MIST: {id: (4096,) float32 predicted fingerprint}
        fps = s2f.run_mist(tmp, ok, MIST_CKPT, 'cpu', 'Unknown', 1, model=MIST, progress=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # runs even if an error was raised above

    ids = [i for i, _ in ok]
    X = np.stack([fps[i] for i in ids])         # (1, 4096), the same as smiles_to_fp's X

    # predicted fingerprint as a download: .npz with fp and ids (the Fingerprints tab reads it back)
    fp_path = tempfile.NamedTemporaryFile(suffix='_mist_fp.npz', delete=False).name
    np.savez(fp_path, fp=X, ids=np.array(ids))

    notes = []
    if 'spectrum_1' in s2f.RESCALED['peaks']:
        notes.append('Intensities were raw counts (above 1) and were rescaled so the base peak is 1.')
    df, class_tsv_path, status = make_outputs(X, ids, levels, top_k, notes)
    return df, class_tsv_path, status, fp_path


MAX_SPECTRA = 500   # MIST runs ~5 spectra/s on CPU, so one request stays within a couple of minutes
EXAMPLE_MGF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'examples', 'example_spectra.mgf')
EXAMPLE_FP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'examples', 'example_mist_fp.npz')
EXAMPLE_SMILES = 'CC(=O)Oc1ccccc1C(=O)O\nCN1C=NC2=C1C(=O)N(C(=O)N2C)C'   # aspirin, caffeine


def _first_example_spectrum(path):
    """[peaks text, formula, adduct] of the first spectrum in the example MGF, for the Spectrum tab's example."""
    meta, peaks = {}, []
    try:
        for line in open(path):
            line = line.strip()
            if line == 'END IONS':
                break
            if '=' in line:
                key, val = line.split('=', 1)
                meta[key.upper()] = val
            elif line and line != 'BEGIN IONS':
                peaks.append(line)
    except OSError:
        return None
    if not peaks or 'FORMULA' not in meta:
        return None
    return ['\n'.join(peaks), meta['FORMULA'], meta.get('ADDUCT', '[M+H]+')]


EXAMPLE_SPECTRUM = _first_example_spectrum(EXAMPLE_MGF)
SPECTRA_FILE_HELP = f"""Upload one file with up to {MAX_SPECTRA} spectra. Every spectrum needs an id, the **neutral** precursor formula and the adduct.

**MGF**: one `BEGIN IONS` ... `END IONS` block per spectrum, with `FORMULA=` and `ADDUCT=` lines and one `m/z intensity` peak per line. The id is the first of `SPECTRUM_ID`, `FEATURE_ID`, `SCANS`, `TITLE` or `NAME` that the block has.

**TSV / CSV** (MassSpecGym style): one row per spectrum, with columns `identifier`, `mzs`, `intensities` (comma-separated, in the same order; quoted in a .csv), `formula` and `adduct`.

Intensities above 1 are treated as raw counts and rescaled so the base peak is 1. Spectra with no formula, an unsupported adduct or no peak matching a subformula are skipped and listed."""


def classify_spectra_file(spec_file, levels, top_k, progress=gr.Progress(track_tqdm=True)):
    if MIST is None:
        raise gr.Error(f'Spectrum route unavailable: {MIST_ERROR}')
    if spec_file is None:
        raise gr.Error('Upload an .mgf, .tsv or .csv file.')
    if not levels:
        raise gr.Error('Levels input is empty, need user input.')

    # read: both readers return a list of {'id': str, 'formula': str, 'adduct': str, 'peaks': (n, 2) array}
    try:
        if spec_file.lower().endswith('.mgf'):
            spectra = s2f.read_mgf(spec_file)
        else:   # MassSpecGym-style .tsv/.csv; the column names are found automatically
            spectra = s2f.read_peak_table(spec_file, SimpleNamespace(id_col=None, formula_col=None,
                                                                     adduct_col=None, adduct=None))
    except SystemExit as e:     # the readers stop with SystemExit (e.g. a missing column); show it as an error
        raise gr.Error(str(e))

    if not spectra:
        raise gr.Error('No spectra found in the file.')
    if len(spectra) > MAX_SPECTRA:
        raise gr.Error(f'{len(spectra)} spectra in the file; the limit is {MAX_SPECTRA}.')

    # keep spectra whose adduct MIST supports; skipped = [(id, reason)]
    runnable, skipped = [], []
    for s in spectra:
        if str(s['adduct']).replace(' ', '') in ION_LST:
            runnable.append(s)
        else:
            skipped.append((s['id'], f"adduct {s['adduct']} not supported"))

    # internal ids s0, s1, ... name the subformula files (user ids can contain '/', spaces, ...)
    name_of = {}
    for k, s in enumerate(runnable):
        name_of[f's{k}'] = s['id']
        s['id'] = f's{k}'

    s2f.RESCALED['peaks'].clear()               # forget spectra rescaled on earlier clicks
    tmp = tempfile.mkdtemp(prefix='subform_')
    try:
        ok, skipped_here = s2f.write_from_peaks(runnable, tmp, 15)
        skipped += [(name_of[i], why) for i, why in skipped_here]
        if not ok:
            raise gr.Error('No spectrum could be used. ' + '; '.join(f'{i}: {why}' for i, why in skipped[:5]))
        # progress=True: MIST's tqdm bar is what gr.Progress(track_tqdm=True) shows in the page
        fps = s2f.run_mist(tmp, ok, MIST_CKPT, 'cpu', 'Unknown', 1, model=MIST, progress=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    X = np.stack([fps[i] for i, _ in ok])                   # (N, 4096), rows in the order of ok
    ids = [name_of[i] for i, _ in ok]                        # back to the user's ids, same order as X
    rescaled = [name_of[i] for i in s2f.RESCALED['peaks']]   # user ids whose intensities were raw counts

    fp_path = tempfile.NamedTemporaryFile(suffix='_mist_fp.npz', delete=False).name
    np.savez(fp_path, fp=X, ids=np.array(ids))

    notes = []
    if skipped:
        notes.append(f'Skipped {len(skipped)}: ' + ', '.join(f'{i} ({why})' for i, why in skipped) + '.')
    if rescaled:
        notes.append(f'Raw intensities rescaled to base peak = 1 for {len(rescaled)}: ' + ', '.join(rescaled) + '.')

    df, class_tsv_path, status = make_outputs(X, ids, levels, top_k, notes)
    return df, class_tsv_path, status, fp_path


with gr.Blocks(title='MSClassifier') as demo:
    gr.Markdown('# MSClassifier\nPredicts ClassyFire class scores (0–1) from MS/MS spectra, structures or fingerprints. Scores are independent per class and are not calibrated probabilities.')

    levels_box = gr.CheckboxGroup(choices=ENABLED_LEVELS, value=ENABLED_LEVELS, label='Levels', visible=len(ENABLED_LEVELS) > 1)
    top_k_slider = gr.Slider(minimum=1, maximum=20, value=5, step=1, label="Top k to return")

    with gr.Tabs():
        with gr.Tab('Structures'):
            smiles_box = gr.Textbox(lines=5, label='SMILES, one per line', placeholder='CC(=O)Oc1ccccc1C(=O)O')
            gr.Examples([[EXAMPLE_SMILES]], inputs=[smiles_box], label='Example: aspirin and caffeine')
            smiles_button = gr.Button('Predict')

        with gr.Tab('Fingerprints'):
            fp_file = gr.File(label='Fingerprint file (.npy, .npz, .csv or .tsv)', file_types=['.npy', '.npz', '.csv', '.tsv'])
            if os.path.exists(EXAMPLE_FP):
                gr.Examples([[EXAMPLE_FP]], inputs=[fp_file], label='Example: MIST fingerprints of 5 MassSpecGym test spectra')
            fp_button = gr.Button('Predict')

        with gr.Tab('Spectrum'):
            peaks_box = gr.Textbox(lines=8, label='Peaks (m/z intensity, one per line)', placeholder='85.0284 0.12\n97.0284 1.0')
            formula_box = gr.Textbox(label='Precursor formula (neutral)', placeholder='C16H17NO4')
            adduct_dd = gr.Dropdown(choices=ION_LST, value='[M+H]+', label='Adduct')
            if EXAMPLE_SPECTRUM and EXAMPLE_SPECTRUM[2] in ION_LST:
                gr.Examples([EXAMPLE_SPECTRUM], inputs=[peaks_box, formula_box, adduct_dd], label='Example: one MassSpecGym test spectrum')
            spec_button = gr.Button('Predict')
            spec_fp_file = gr.File(label='Predicted fingerprint (.npz)')

        with gr.Tab('Multiple spectra'):
            gr.Markdown(SPECTRA_FILE_HELP)
            multi_file = gr.File(label='Spectra file (.mgf, .tsv or .csv)', file_types=['.mgf', '.tsv', '.csv'])
            if os.path.exists(EXAMPLE_MGF):
                gr.Examples([[EXAMPLE_MGF]], inputs=[multi_file], label='Example: 5 MassSpecGym test spectra')
            multi_button = gr.Button('Predict')
            multi_fp_file = gr.File(label='Predicted fingerprints (.npz)')


    status_md = gr.Markdown()
    results = gr.Dataframe(label='Predictions')

    download = gr.File()

    smiles_button.click(fn=classify, inputs=[smiles_box, levels_box, top_k_slider],
                        outputs=[results, download, status_md])
    fp_button.click(fn=classify_fingerprints, inputs=[fp_file, levels_box, top_k_slider],
                    outputs=[results, download, status_md])
    spec_button.click(fn=classify_spectrum, inputs=[peaks_box, formula_box, adduct_dd, levels_box, top_k_slider],
                      outputs=[results, download, status_md, spec_fp_file])
    multi_button.click(fn=classify_spectra_file, inputs=[multi_file, levels_box, top_k_slider],
                       outputs=[results, download, status_md, multi_fp_file])




if __name__ == '__main__':
    # 127.0.0.1:7860 by default; set GRADIO_SERVER_NAME=0.0.0.0 to serve on a network (Hugging Face Spaces set it)
    demo.launch()
