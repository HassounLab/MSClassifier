# MSClassifier
## Alexander Collins, Yan Zhou Chen, Frederick Zhang, Soha Hassoun

MSClassfier contains the code used in [Paper Title Placeholder] for hierarchy-aware chemical classification from MS/MS mass spectra.

---
## Repository layout

```
train.py, test.py          training and inference entry points (read configs/params_*.yaml as base defaults)
configs/                   base default parameters (params_train.yaml, params_test.yaml)
config_train/              one training config per reported model -> <stem>.yaml
config_test/               one test config per reported evaluation -> <test stem>.yaml
jobs/                      SLURM templates (see jobs/README.md)
scripts/
  data_build/              building the training data, class fingerprints, descendant mask, MIST inference
  results/                 evaluate_test_results.py: every reported classification number (point estimates + 95% CIs)
  retrieval/               class-filtered molecular retrieval and the retrieval example figure
  casestudy/               Tinte et al. case study: data preparation, evaluation, statistics, figures
  figures/                 dataset figure (class distribution)
src/                       models, data loading and evaluation code
ChemOnt_2_1.obo            ClassyFire ontology
```
---
## Environment Setup

Two separate environments are required and cannot be merged.

### ms2class\_env (classifier training and evaluation)

`env.yml` is located at the repo root. Requires `cuda/11.7` and `miniforge`. On Tufts PAX HPC:

```bash
module load cuda/11.7
module load miniforge/25.3.0
```

Create the environment:

```bash
conda env create -f env.yml -p ~/envs/ms2class_env
conda activate ~/envs/ms2class_env
```

The following dependencies must be installed manually after environment creation:

```bash
pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install torchmetrics==0.11.4
pip install "git+https://github.com/HassounLab/SpectraClassifiers@msgym_setup#egg=massspecgym" --no-deps
```

Set `PYTHONPATH`:

```bash
export PYTHONPATH=/path/to/MSClassfier:$PYTHONPATH
```

### frigid\_env (MIST inference only)

`requirements.txt` is located in the FRIGID repo root. Requires Python 3.12. Clone FRIGID alongside this repository:

```bash
git clone --no-local https://github.com/coleygroup/FRIGID.git
cd FRIGID
python3.12 -m venv ~/envs/frigid_env
source ~/envs/frigid_env/bin/activate
```

The following packages must be installed first with `--only-binary=:all:` due to source build constraints:

```bash
pip install --only-binary=:all: numpy==1.26.4 pandas==2.1.4 h5py==3.14.0
pip install -r requirements.txt
```

Apply the `safe-mol` import fix included in the repo:

```bash
bash env/fix_safe_imports.sh
```

---

## Data Download

From the repo root with `ms2class_env` active:

```bash
python download_data.py
```

This downloads and extracts:

- **Project data** (Zenodo record [19054749](https://zenodo.org/records/19054749)): preprocessed ClassyFire labels, class fingerprint dictionaries, and MassSpecGym splits
- **CANOPUS structures** (`data/canopus_spec/structures.tsv`): ~1.1M PubChem structures
- **ChemOnt OBO** (`ChemOnt_2_1.obo`): ClassyFire ontology
- **MassSpecGym** (`data/msgym/MassSpecGym.tsv`, `data/msgym/cands_formula.json`): benchmark spectra and retrieval candidates

---

## Data Build

These steps reconstruct the preprocessed data artifacts from scratch. Skip if using the downloaded project data from Zenodo.

### CANOPUS training data

Build the fingerprint embeddings and ClassyFire labels for the ~1M CANOPUS PubChem structures:

```bash
python scripts/data_build/build_structures_dataset.py
```

Outputs `data/canopus_full/fp_emb.pkl` and `data/canopus_full/labels.pkl`.

### Class representative fingerprints

Generate per-class mean fingerprint embeddings used to initialize GAT class nodes:

```bash
python scripts/data_build/generate_class_rep_dict_canopus.py --output_pth data/classyfire/class_rep_dict_canopus.pkl --n_bits 512 --radius 2 --train_frac 0.95 --seed 0
python scripts/data_build/generate_class_fingerprints.py --fp_bits 512 --output_pth data/classyfire/class_rep_dict_msgym_512.pkl
```

Outputs `data/classyfire/class_rep_dict_canopus.pkl` (GAT Stage 1) and `data/classyfire/class_rep_dict_msgym_512.pkl` (GAT Stage 2).

### MIST fingerprint predictions

Run inference using `frigid_env` from the FRIGID directory.

Download the pretrained MIST checkpoint (`mist_msg.pt`) from Zenodo record [19685145](https://zenodo.org/records/19685145):

```bash
cd FRIGID
wget -O checkpoints/frigid_pretrained_checkpoints.tar.gz \
    https://zenodo.org/records/19685145/files/frigid_pretrained_checkpoints.tar.gz
tar -xzf checkpoints/frigid_pretrained_checkpoints.tar.gz -C checkpoints/
```

Download the preprocessed MassSpecGym data bundle (Zenodo record [15008938](https://zenodo.org/records/15008938)):

```bash
wget -O data/msg/msg_preprocessed.tar.gz \
    https://zenodo.org/records/15008938/files/msg_preprocessed.tar.gz
tar -xzf data/msg/msg_preprocessed.tar.gz -C data/msg/
```

Run inference with `frigid_env` active:

```bash
source ~/envs/frigid_env/bin/activate
python /path/to/MSClassfier/scripts/data_build/run_mist_inference.py \
    --frigid-root /path/to/FRIGID \
    --data-dir /path/to/FRIGID/data/msg \
    --checkpoint /path/to/FRIGID/checkpoints/mist_msg.pt \
    --out-pkl /path/to/FRIGID/data/msg/mist_msg_fp_preds_all.pkl
```

| Parameter | Description |
|-----------|-------------|
| `--frigid-root` | Absolute path to the FRIGID repo |
| `--data-dir` | Preprocessed MSG spectra and subformulae; defaults to `<frigid-root>/data/msg` |
| `--checkpoint` | MassSpecGym-pretrained MIST encoder; defaults to `<frigid-root>/checkpoints/mist_msg.pt` |
| `--out-pkl` | Output path for the predictions pkl: `spec_name → np.ndarray(4096,)` |

The script runs all 231,104 spectra (train + val + test) in a single pass. Back in the repo root with `ms2class_env` active, generate split-specific fingerprint pkl files:

```bash
python scripts/data_build/generate_fp_for_msg_train.py
python scripts/data_build/generate_fp_for_msg_test.py
```

### Deduplication sets

Generate per-molecule-deduplicated training sets at each max-k level:

```bash
python scripts/data_build/generate_dedup_msg_pred_fp_sets.py
```

The `MAX_PER_MOLECULE` list at the top of the script controls which levels are generated. Each level writes `data/msgym/mist_msg_fp_preds_dedup_max<k>.pkl`, containing at most `k` spectra per unique InChIKey with a fixed random seed for reproducibility.

| Parameter | Description |
|-----------|-------------|
| `MAX_PER_MOLECULE` | List of max-k values to generate, e.g. `[1, 2, 4, 8, 16]` |
| Random seed | Fixed at `0` via `np.random.RandomState(0)` |

---

## Training

With `ms2class_env` active from the repo root. All configs are in `config_train/`.

```bash
python train.py --param_pth config_train/<config_name>.yaml
```

On SLURM:

```bash
sbatch jobs/train_<model>.sh
```

See `jobs/README.md` for instructions on creating job scripts from the provided templates.

### CANOPUS-pretrained classifiers

Trained on ~1M CANOPUS PubChem structures using RDKit-computed Morgan fingerprints.

| Model | Config |
|-------|--------|
| HMCNF | `hmcnf_s1.yaml` |
| MLP | `mlp_s1.yaml` |

### MassSpecGym fine-tuned classifiers

Fine-tuned from a CANOPUS-pretrained checkpoint using RDKit-computed fingerprints of the MSG training molecules. Set `checkpoint_pth` in the config to the CANOPUS-pretrained checkpoint before running.

| Model | Config |
|-------|--------|
| HMCNF | `hmcnf_s2.yaml` |
| MLP | `mlp_s2.yaml` |

### MassSpecGym-only classifiers

Trained directly on RDKit-computed fingerprints of the MSG training molecules, without CANOPUS pretraining.

| Model | Config |
|-------|--------|
| HMCNF | `hmcnf_msgonly.yaml` |

### Spectral encoder baselines

| Model | Config |
|-------|--------|
| DreaMS + HMCNF | `dreams_hmcnf.yaml` |
| DreaMS + MLP | `dreams_mlp.yaml` |
| SubformulaTransformer + HMCNF | `sf_hmcnf.yaml` |
| SubformulaTransformer + HMCNF (iceberg) | `sfsd_hmcnf.yaml` |
| SubformulaTransformer + MLP | `sf_mlp.yaml` |
| SubformulaTransformer + MLP (iceberg) | `sfsd_mlp.yaml` |

---

## Pretrained checkpoints

The three MIST-HMCN-F classifier heads evaluated in the paper are on Zenodo (record [25584166](https://zenodo.org/records/25584166)). MIST is frozen and shared by all three; each checkpoint is the fingerprint-to-class head. From the repo root:

```bash
curl -L -A "MSClassifier-setup (+https://github.com/HassounLab/MSClassifier)" -o MSClassifier_paper_checkpoints.zip "https://zenodo.org/records/25584166/files/MSClassifier_paper_checkpoints.zip?download=1"
unzip MSClassifier_paper_checkpoints.zip
```

This creates `checkpoints/`, which the test configs already point to:

| Checkpoint | Trained on | Test configs |
|------------|------------|--------------|
| `hmcnf_canopusmol.ckpt` | CANOPUS-Mol (MSClassifier as reported in the paper) | `mist_hmcnf_s1`, `mist_hmcnf_s1_val`, `oracle_hmcnf_s1`, `oracle_hmcnf_s1_val`, `oracle_hmcnf_s1_cands`, `casestudy_mist_hmcnf_s1` |
| `hmcnf_msgym.ckpt` | MassSpecGym computed fingerprints only | `mist_hmcnf_msgonly` |
| `hmcnf_canopusmol_msgym.ckpt` | CANOPUS-Mol, then fine-tuned on MassSpecGym computed fingerprints | `mist_hmcnf_s2`, `oracle_hmcnf_s2` |

The `mist_*` configs read precomputed MIST fingerprint predictions from `fp_rep_pth`; set it to the `--out-pkl` file from [MIST fingerprint predictions](#mist-fingerprint-predictions). The `oracle_*` configs use computed Morgan fingerprints (`data/msgym/msg_test_perfect_fp.pkl`, from `generate_fp_for_msg_test.py`). To classify new spectra end to end, use the web app or command-line tools in `app/` (see `app/README.md`).

---

## Testing

All test configs are in `config_test/`. The MIST-HMCN-F configs load the paper's checkpoints from `checkpoints/` (see [Pretrained checkpoints](#pretrained-checkpoints)). For any other model, or to test your own training run, set `checkpoint_pth` to the best checkpoint from training, saved in `results/<date>_<run_name>/`.

```bash
python test.py --param_pth config_test/<config_name>.yaml
```

On SLURM:

```bash
sbatch jobs/test_<model>.sh
```

### CANOPUS-pretrained classifiers

| Model | Config |
|-------|--------|
| HMCNF | `mist_hmcnf_s1.yaml` |
| MLP | `mist_mlp_s1.yaml` |

### MassSpecGym fine-tuned classifiers

| Model | Config |
|-------|--------|
| HMCNF | `mist_hmcnf_s2.yaml` |
| MLP | `mist_mlp_s2.yaml` |

### MassSpecGym-only classifiers

| Model | Config |
|-------|--------|
| HMCNF | `mist_hmcnf_msgonly.yaml` |

### Spectral encoder baselines

| Model | Config |
|-------|--------|
| DreaMS + HMCNF | `dreams_hmcnf.yaml` |
| DreaMS + MLP | `dreams_mlp.yaml` |
| SubformulaTransformer + HMCNF | `sf_hmcnf.yaml` |
| SubformulaTransformer + HMCNF (iceberg) | `sfsd_hmcnf.yaml` |
| SubformulaTransformer + MLP | `sf_mlp.yaml` |
| SubformulaTransformer + MLP (iceberg) | `sfsd_mlp.yaml` |

---

## Evaluation

Once test runs are complete, evaluate all paper-reported models:

```bash
python scripts/results/evaluate_test_results.py
```

Reports APmicro, APmacro, and Precision@k on the MSG test set (17,556 spectra) with `valid_canopus_idx` masking at the ClassyFire tier-3 (class) level.

---

## Case Study (Tinte et al.)

Scripts for the case study are in `scripts/casestudy/`. The pipeline proceeds as follows:

1. **Data acquisition** — Download the Tinte et al. MGF and feature table from GNPS (MassIVE MSV000089083)
2. **PubChem lookup** (`pubchem_lookup.py`) — Map compound names to InChIKey via PubChem, retrieve ClassyFire annotations from the CANOPUS dataset by InChIKey
3. **Match annotations** (`match_annotations.py`) — Match manual compound annotations (Tables S1/S2 of Tinte et al.) to GNPS scan IDs, generate subformula JSONs for the matched spectra
4. **Formula annotation** (`jobs/casestudy_build_buddy.sh`) — Run BUDDY on all positive-mode spectra to assign molecular formulas
5. **Build MIST inputs**
   - `build_subformulas_manual.py` — pack manual-annotation subformulas into MIST dataset format
   - `build_subformulas_buddy.py` — pack BUDDY-annotated subformulas, excluding the manual scan IDs
   - `combine_datasets.py` — merge the two datasets
   - `build_ground_truth.py` — resolve ClassyFire ground-truth labels
6. **MSClassifier predictions** - generate per-spectra predictions via MIST inference and a test job utilizing a trained model checkpoint
---

## Acknowledgements

This codebase is built upon [SpectraClassifiers](https://github.com/HassounLab/SpectraClassifiers) by Frederick Zhang, Yan Zhou Chen, and Soha Hassoun. MIST inference uses the pretrained checkpoint and preprocessing pipeline from [FRIGID](https://github.com/coleygroup/FRIGID) by Bohde et al. Models are trained and evaluated on the [MassSpecGym](https://github.com/roman-bushuiev/MassSpecGym) benchmark by Bushuiev et al.

---

## References

Paper link here

---

## Contact

Soha.Hassoun@tufts.edu
