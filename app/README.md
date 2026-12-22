# MSClassifier: MIST + HMCN-F

MSClassifier predicts the ClassyFire (ChemOnt) **class** of a molecule from its tandem mass spectrum. The spectrum is first turned into a 4096-bit molecular fingerprint by [MIST](https://github.com/coleygroup/FRIGID). A hierarchical HMCN-F classifier then maps the fingerprint to a score between 0 and 1 for each of 765 ClassyFire classes.

This is the MSClassifier model from the paper:

- **Training:** the HMCN-F head is trained on CANOPUS-Mol, the RDKit fingerprints of the CANOPUS training structures with their ClassyFire labels (structures that also occur in the MassSpecGym test set were removed). It is not fine-tuned on MassSpecGym.
- **Test inputs:** MIST-predicted fingerprints of the MassSpecGym test spectra.

| | |
|---|---|
| Input | 4096-d fingerprint: MIST probabilities (from spectra) or RDKit Morgan bits (from structures) |
| Architecture | Linear(4096→1024) → HMCN-F (3 global + 3 local layers, hidden size 1024) |
| Outputs | Scores for 765 ClassyFire classes (independent sigmoids, not calibrated probabilities) |
| Parameters | ≈15 M (`model.safetensors`, fp32) |

**Quick start:** with [Docker Desktop](https://www.docker.com/products/docker-desktop/) open, (in terminal) `docker run --rm -p 7860:7860 ghcr.io/hassounlab/msclassifier` starts the [web app](#web-app); then open http://127.0.0.1:7860.

## Web app

The easiest way to use MSClassifier. It runs locally and opens in your web browser. Nothing you enter is uploaded anywhere.

Docker runs the app from a ready-made package that already contains everything it needs, including MIST for the spectrum tabs. Nothing else needs to be installed.

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and open it. Wait until it shows that the engine is running. (On Windows, the installer also sets up WSL 2.)
2. In a terminal (Terminal on macOS or Linux, PowerShell or Git Bash on Windows), run:
```bash
docker run --rm -p 7860:7860 ghcr.io/hassounlab/msclassifier
```
The first run downloads the app, which takes a few minutes; later runs start in seconds.

3. Open http://127.0.0.1:7860 in your browser. Press Ctrl+C in the terminal to stop the app.

**Build the image yourself (optional).** The Dockerfile, the app and model code, and MIST's code from FRIGID (in `third_party/frigid/`, with FRIGID's license) are in this repository. The two weight files are not: download `model.safetensors` into `app/` and `mist_msg.pt` into `third_party/frigid/checkpoints/` from Zenodo (TODO: record link). Then, from the repository root:
```bash
docker build -f app/Dockerfile -t msclassifier .
docker run --rm -p 7860:7860 msclassifier
```
Then open http://127.0.0.1:7860. Do not open the URL shared by the docker command in the terminal, it will not work.

### Using the app

It has four tabs:
- **Structures:** SMILES, one per line.
- **Fingerprints:** a `.npy` file with an (N, 4096) array, a `.npz` file with `fp` (and optionally `ids`), or a `.csv`/`.tsv` table with an id column plus 4096 columns.
- **Spectrum:** one spectrum, typed in as peaks plus the neutral precursor formula (for example C16H17NO4, not the ion formula) and the adduct.
- **Multiple spectra:** up to 500 spectra, as an `.mgf` file with `FORMULA=` and `ADDUCT=` for each spectrum, or a `.tsv`/`.csv` table with columns `identifier`, `mzs`, `intensities` (comma-separated), `formula` and `adduct`.

Every tab has an example you can load with one click.

Results are ClassyFire class scores from 0 to 1, shown as a table you can download as TSV. The spectrum tabs also return the MIST fingerprints as `.npz`. The app does not accept pickle (`.pkl`) files; convert them to `.npy` or `.npz` first.

## Results (MassSpecGym test fold, ClassyFire class level, MIST fingerprints)

These are point estimates on each test set, with 95% percentile bootstrap confidence intervals (1,000 resamples) in parentheses.

| Split | Spectra | AP<sub>spec</sub> | AP<sub>class</sub> | Precision@k |
|---|---|---|---|---|
| All test spectra | 17,556 | 0.859 (0.856–0.861) | 0.468 (0.455–0.481) | 0.813 (0.811–0.816) |
| CANOPUS-MCES subset | 7,393 | 0.843 (0.840–0.846) | 0.455 (0.436–0.470) | 0.790 (0.787–0.793) |

AP<sub>spec</sub> is average precision computed per spectrum and averaged over spectra; AP<sub>class</sub> is computed per class and averaged over classes.

## Files

| File | Contents |
|---|---|
| `model.safetensors` | Weights: `proj_fp.*` and `mol_class_model.*` (HMCN-F); downloaded from Zenodo, not in git |
| `config.json` | Architecture, fingerprint settings and training summary |
| `classes.json` | Ordered ClassyFire names used by the model; the `class` list matches the output columns |
| `Dockerfile` (with `.dockerignore` at the repository root) | Build the web app's Docker image from the repository root |
| `../third_party/frigid/` | MIST's code (`src/mist`) and license from [FRIGID](https://github.com/coleygroup/FRIGID) (Apache-2.0), plus its weights (`checkpoints/mist_msg.pt`, downloaded, not in git); our two one-line changes are listed in `MODIFICATIONS.md` there |
| `msclassifier.py`, `inference.py` | Standalone model and command-line interface |
| `app.py`, `requirements-app.txt` | Local web app and the package versions it was tested with (see [Web app](#web-app)) |
| `spectra/` | Spectra front end: `spectra_to_fp.py`; the MIST encoder settings and loader are shared with the research code (`src/utils/mist_encoder.py`), and spectrum preparation and subformula assignment run FRIGID's own code (`src/utils/mist_subformulae.py`) |
| `examples/` | Five MassSpecGym test spectra: MIST fingerprints (`.npz`), structures, expected predictions, and the spectra as `.mgf` |

## Limitations

- **Independent scores.** Each class gets its own sigmoid score, so the scores are not calibrated probabilities and do not sum to 1.
- **Precursor formula required.** The spectrum tabs need the neutral precursor formula. A wrong formula gives wrong subformulae and an unreliable fingerprint. If you don't know it, assign one first with a formula annotation tool such as SIRIUS or MSBuddy.
- **Intensity scale.** Any scale works (raw counts or relative): spectra are prepared exactly as MIST's training data was. Peaks above the precursor m/z + 1 are dropped, intensities are scaled to the base peak and square-rooted, the 60 most intense peaks are kept, and subformulae are assigned within 20 ppm. The precursor m/z is read from `PEPMASS` in an MGF or a `precursor_mz` column in a table; if absent, it is computed from the formula and adduct.
- **Training domain.** Labels come from ClassyFire. The classifier was trained on CANOPUS-Mol structures, and MIST on MassSpecGym positive-mode spectra (mostly [M+H]+ and [M+Na]+). Spectra, adducts or chemistry far from these may give unreliable scores.
- **Rare classes.** Macro AP is much lower than sample AP, so rare classes are predicted less reliably than common ones.

## Citation

```bibtex
@article{msclassifier,
  title  = {TODO},
  author = {TODO},
  year   = {2026}
}
```