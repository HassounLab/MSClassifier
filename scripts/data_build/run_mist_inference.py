import argparse
import sys
import pickle
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repository root, for src/
from src.utils.mist_encoder import get_featurizer, load_mist_encoder  # noqa: E402

def _setup_mist_imports(frigid_root: Path):
    frigid_root_str = str(frigid_root)
    if frigid_root_str not in sys.path:
        sys.path.insert(0, frigid_root_str)


def load_split_data(data_dir: Path, split: str):
    from mist.data import get_paired_spectra, SpectraMolDataset, PresetSpectraSplitter
    labels_file = str(data_dir / 'labels.tsv')
    split_file = str(data_dir / 'split.tsv')
    spec_folder = str(data_dir / 'spec_files')
    subform_folder = str(data_dir / 'subformulae' / 'default_subformulae')

    spectra_list, mol_list = get_paired_spectra(
        labels_file=labels_file,
        spec_folder=spec_folder,
        prog_bars=True,
        split_file=split_file,
        split_val=split,
    )
    full_dataset = list(zip(spectra_list, mol_list))

    splitter = PresetSpectraSplitter(split_file=split_file)
    _, (train_data, val_data, test_data) = splitter.get_splits(full_dataset)
    split_map = {'train': train_data, 'val': val_data, 'test': test_data}
    return split_map[split]


def run_inference_on_split(split_data, subform_folder: str, model, device, split_name: str):
    from mist.data import SpectraMolDataset
    from mist.data.datasets import get_paired_loader
    featurizer = get_featurizer(subform_folder)
    dataset = SpectraMolDataset(split_data, featurizer)
    dataset.set_train_mode(False)

    loader = get_paired_loader(dataset, shuffle=False, batch_size=1, num_workers=0)

    predictions = {}
    for idx, batch in enumerate(tqdm(loader, desc=f'{split_name}')):
        spec, _ = split_data[idx]
        spec_name = spec.get_spec_name()
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.no_grad():
            pred_fp_probs, _ = model(batch)
            pred_fp_probs = pred_fp_probs.cpu().numpy()[0].astype(np.float32)
        predictions[spec_name] = pred_fp_probs

    return predictions

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--frigid-root', required=True)
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--out-pkl', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    frigid_root = Path(args.frigid_root).resolve()
    data_dir = Path(args.data_dir) if args.data_dir else frigid_root / 'data' / 'msg'
    checkpoint = Path(args.checkpoint) if args.checkpoint else frigid_root / 'checkpoints' / 'mist_msg.pt'

    sub_dir = data_dir / 'subformulae' / 'default_subformulae'
    n_raw = sum(1 for f in sub_dir.glob('*.json')
                if max((json.load(open(f)).get('output_tbl') or {}).get('ms2_inten') or [0]) > 1)
    if n_raw:
        raise SystemExit(f'{n_raw} subformula files in {sub_dir} have intensities > 1 (raw counts). MIST expects '
                         'relative intensities (base peak = 1); regenerate them with src/utils/mist_subformulae.assign_subforms.')
    device = torch.device(args.device)
    model = load_mist_encoder(str(checkpoint), device)

    predictions = {}
    split_lookup = {}
    for split in ['train', 'val', 'test']:
        print(f'\nProcessing {split} split...')
        split_data = load_split_data(data_dir, split)
        print(f'  {len(split_data)} spectra')
        preds = run_inference_on_split(
            split_data,
            str(data_dir / 'subformulae' / 'default_subformulae'),
            model, device, split
        )
        predictions.update(preds)
        for name in preds:
            split_lookup[name] = split

    out_path = Path(args.out_pkl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(predictions, f)

    split_counts = {}
    for s in split_lookup.values():
        split_counts[s] = split_counts.get(s, 0) + 1
    print(f'\nWrote {len(predictions)} predicted fingerprints to {out_path}')
    print(f'Split breakdown: {split_counts}')

    split_out_path = out_path.with_name(out_path.stem + '_splits.pkl')
    with open(split_out_path, 'wb') as f:
        pickle.dump(split_lookup, f)
    print(f'Wrote split lookup to {split_out_path}')

