"""Add computed (RDKit Morgan) fingerprints for the MassSpecGym validation fold to the training-fold
file, so Stage 2 can validate on the MassSpecGym validation set. The fingerprint method must reproduce
2,000 entries of msg_train_perfect_fp.pkl exactly, and no test spectrum may enter, or nothing is written."""
import pickle, sys
import numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")
TRAIN, OUT = "data/msgym/msg_train_perfect_fp.pkl", "data/msgym/msg_trainval_perfect_fp.pkl"

msg = pd.read_csv("data/msgym/MassSpecGym.tsv", sep="\t", usecols=["identifier", "smiles", "fold"])
msg["identifier"] = msg["identifier"].astype(str)
fold, smiles = dict(zip(msg.identifier, msg.fold)), dict(zip(msg.identifier, msg.smiles))
train = pickle.load(open(TRAIN, "rb"))
v0 = next(iter(train.values()))
print(f"training file: {len(train):,} entries, value {type(v0).__name__} {getattr(v0, 'dtype', '')} {getattr(v0, 'shape', '')}")
if any(fold.get(str(k)) != "train" for k in train):
    sys.exit("training file holds identifiers outside the train fold; nothing written")

def fp(smi, chiral):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=4096, useChirality=chiral)
    a = np.zeros((4096,), dtype=np.float64); DataStructs.ConvertToNumpyArray(bv, a)
    return a

def like(a):
    if isinstance(v0, np.ndarray):
        return a.astype(v0.dtype).reshape(v0.shape)
    import torch
    if torch.is_tensor(v0):
        return torch.tensor(a, dtype=v0.dtype).reshape(v0.shape)
    sys.exit(f"unexpected value type {type(v0)}; nothing written")

sample = np.random.RandomState(0).choice(sorted(train), 2000, replace=False)
chosen = None
for chiral in (False, True):
    ok = sum(np.array_equal(np.asarray(train[k], dtype=np.float64).ravel(), fp(smiles[str(k)], chiral)) for k in sample)
    print(f"Morgan radius 2, 4096 bits, chirality={chiral}: reproduces {ok}/2000 training fingerprints")
    if ok == 2000:
        chosen = chiral; break
if chosen is None:
    sys.exit("no tested fingerprint method reproduces the training file; nothing written")

val_ids = list(msg.identifier[msg.fold == "val"])
val, bad = {}, []
for i in val_ids:
    a = fp(smiles[i], chosen)
    if a is None:
        bad.append(i); continue
    val[i] = like(a)
print(f"validation fold: {len(val_ids):,} spectra, {len(val):,} fingerprints, {len(bad)} unparseable SMILES")
if not val or set(val) & set(train) or any(fold[i] != "val" for i in val):
    sys.exit("validation fingerprints overlap training or include other folds; nothing written")
train.update(val)
if any(fold.get(str(k)) == "test" for k in train):
    sys.exit("test spectra present; nothing written")
pickle.dump(train, open(OUT, "wb"), protocol=4)
print(f"wrote {OUT}: {len(train):,} entries (train + val, no test)")
