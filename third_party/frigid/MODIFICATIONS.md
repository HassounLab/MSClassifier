# Modifications to FRIGID's MIST code

This folder contains MIST's code (`src/mist`) and weights (`checkpoints/mist_msg.pt`) from
[FRIGID](https://github.com/coleygroup/FRIGID), redistributed under FRIGID's Apache-2.0 license (`LICENSE`).
The weights are unchanged. Two code files were changed by the Hassoun Lab (Tufts University) for MSClassifier,
one line each; each file also carries a header comment saying so:

- `src/mist/data/datasets.py`: VALID_ATOMS in get_paired_spectra extended from 8 to 14 elements (adds As, B, Br, I, Se, Si), so spectra of molecules containing them are kept.
- `src/mist/data/splitter.py`: PresetSpectraSplitter converts all-digit spectrum names to int before matching them to the split file.
