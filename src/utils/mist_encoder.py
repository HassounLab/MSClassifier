"""MIST spectrum encoder: the settings of FRIGID's released MassSpecGym checkpoint, loading it, and the
matching spectrum featurizer. Callers make FRIGID's mist package importable first, either with
src.utils.frigid.use_mist() or with a full FRIGID installation."""
import torch

ENCODER_CONFIG = {
    'form_embedder': 'pos-cos',
    'output_size': 4096,
    'hidden_size': 640,
    'spectra_dropout': 0.1,
    'peak_attn_layers': 2,
    'num_heads': 8,
    'set_pooling': 'cls',
    'refine_layers': 4,
    'pairwise_featurization': True,
    'embed_instrument': False,
    'inten_transform': 'float',
    'magma_modulo': 2048,
    'inten_prob': 0.1,
    'remove_prob': 0.5,
    'cls_type': 'ms1',
    'spec_features': 'peakformula',
    'mol_features': 'fingerprint',
    'top_layers': 1,
}


def load_mist_encoder(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    from mist.models.spectra_encoder import SpectraEncoderGrowing
    print(f'Loading MIST encoder from: {ckpt_path}')
    encoder = SpectraEncoderGrowing(**ENCODER_CONFIG)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        state_dict = {k.replace('encoder.', ''): v for k, v in state_dict.items() if k.startswith('encoder.')}
        if not state_dict:
            state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    encoder.load_state_dict(state_dict, strict=False)
    print('Loaded MIST encoder weights')
    encoder.to(device)
    encoder.eval()
    return encoder


def get_featurizer(subform_folder):
    """Paired spectrum/fingerprint featurizer with the encoder's settings; use .spec_featurizer for spectra only."""
    from mist.data.featurizers import get_paired_featurizer
    return get_paired_featurizer(
        spec_features='peakformula',
        mol_features='fingerprint',
        subform_folder=str(subform_folder),
        fp_names=['morgan4096'],
        magma_modulo=ENCODER_CONFIG['magma_modulo'],
        cls_type=ENCODER_CONFIG['cls_type'],
        inten_transform=ENCODER_CONFIG['inten_transform'],
        inten_prob=ENCODER_CONFIG['inten_prob'],
        remove_prob=ENCODER_CONFIG['remove_prob'],
    )
