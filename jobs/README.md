# Jobs

This directory contains SLURM job scripts for training, testing, and MIST inference. Three templates are provided; copy and modify them for each experiment.

## Templates

| File | Purpose |
|------|---------|
| `train_template.sh` | Train a classifier |
| `test_template.sh` | Run a trained classifier on the test set |
| `mist_inference.sh` | Run MIST fingerprint inference over all MSG spectra |

---

## Training and testing jobs

### Placeholders

| Placeholder | Description |
|-------------|-------------|
| `<JOB_NAME>` | Short descriptive name used for the SLURM job and log files, e.g. `hmcnf_s2` |
| `<CONFIG>` | Config filename without extension, e.g. `hmcnf_s2` |

### Steps

1. Copy the relevant template:
```bash
cp jobs/train_template.sh jobs/train_<JOB_NAME>.sh
# or
cp jobs/test_template.sh jobs/test_<JOB_NAME>.sh
```

2. Replace `<JOB_NAME>` and `<CONFIG>` with the appropriate values.

3. For test jobs, set `checkpoint_pth` in the corresponding test config to the best checkpoint from training before submitting. Checkpoints are saved under `results/<date>_<run_name>/`.

4. Submit:
```bash
sbatch jobs/train_<JOB_NAME>.sh
# or
sbatch jobs/test_<JOB_NAME>.sh
```

---

## MIST inference job

Runs MIST fingerprint prediction over all 231,104 MSG spectra using `frigid_env`. Must be run before training any MassSpecGym fine-tuned or MSG-only classifier.

### Placeholders

| Placeholder | Description |
|-------------|-------------|
| `<PATH_TO_FRIGID>` | Absolute path to the FRIGID repo, e.g. `/cluster/tufts/hassounlab/acolli12/FRIGID` |

### Steps

1. Copy the template:
```bash
cp jobs/mist_inference.sh jobs/run_mist_inference.sh
```

2. Replace all cases of `<PATH_TO_FRIGID>` with the absolute path to the cloned FRIGID directory.

3. Submit the job:
```bash
sbatch jobs/run_mist_inference.sh
```

Output is written to `<PATH_TO_FRIGID>/data/msg/mist_msg_fp_preds_all.pkl`. After inference completes, run the split scripts from the repo root with `ms2class_env` active:

```bash
python scripts/data_build/generate_fp_for_msg_train.py
python scripts/data_build/generate_fp_for_msg_test.py
```
