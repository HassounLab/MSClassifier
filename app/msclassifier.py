"""MSClassifier (MIST + HMCN-F): standalone inference.

Needs torch, numpy, pandas and safetensors. rdkit is needed only for structure inputs
(SMILES / InChI / SDF), and huggingface_hub only to download from the Hub.

    from msclassifier import MSClassifier
    model = MSClassifier.from_pretrained("HassounLab/MSClassifier-MIST-HMCNF")
    scores = model.predict(fps)["class"]            # (N, 765) ClassyFire class scores
    df = model.predict_df(fps, ids, top_k=5)       # long table: id, level, rank, class, probability
"""
import json
import os
import pickle
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

LEVELS = ("superclass", "class", "subclass")   # the HMCN-F head's three outputs (the network needs all three)
# Levels this release returns. Only the class level has reported metrics, so superclass and subclass are
# computed by the network but not returned. To expose them, add them here (and to ENABLED_LEVELS in app.py).
ENABLED_LEVELS = ("class",)


class HMCNFHead(nn.Module):
    """HMCN-F head, copied from src/models/classifier_heads.py (no intermediate tier).

    Same parameter names as the training code, so the weights load with strict=True.
    """

    def __init__(self, in_dim, n_superclass, n_class, n_subclass, dropout, h_size):
        super().__init__()
        self.dropout = dropout
        self.global1 = nn.Linear(in_dim, h_size)
        self.global2 = nn.Linear(h_size + in_dim, h_size)
        self.global3 = nn.Linear(h_size + in_dim, h_size)
        self.local1 = nn.Linear(h_size, h_size)
        self.localOut1 = nn.Linear(h_size, n_superclass)
        self.local2 = nn.Linear(h_size, h_size)
        self.localOut2 = nn.Linear(h_size, n_class)
        self.local3 = nn.Linear(h_size, h_size)
        self.localOut3 = nn.Linear(h_size, n_subclass)
        self.bn1 = nn.BatchNorm1d(h_size)
        self.bnL1 = nn.BatchNorm1d(h_size)
        self.bn2 = nn.BatchNorm1d(h_size)
        self.bnL2 = nn.BatchNorm1d(h_size)
        self.bn3 = nn.BatchNorm1d(h_size)
        self.bnL3 = nn.BatchNorm1d(h_size)

    def forward(self, x):
        t = self.training
        Ag1 = F.dropout(self.bn1(F.relu(self.global1(x))), p=self.dropout, training=t)
        Al1 = F.dropout(self.bnL1(F.relu(self.local1(Ag1))), p=self.dropout, training=t)
        sc_logits = self.localOut1(Al1)
        Ag2 = F.dropout(self.bn2(F.relu(self.global2(torch.cat([Ag1, x], dim=1)))), p=self.dropout, training=t)
        Al2 = F.dropout(self.bnL2(F.relu(self.local2(Ag2))), p=self.dropout, training=t)
        cl_logits = self.localOut2(Al2)
        Ag3 = F.dropout(self.bn3(F.relu(self.global3(torch.cat([Ag2, x], dim=1)))), p=self.dropout, training=t)
        Al3 = F.dropout(self.bnL3(F.relu(self.local3(Ag3))), p=self.dropout, training=t)
        sub_logits = self.localOut3(Al3)
        return sc_logits, cl_logits, sub_logits


class MSClassifier(nn.Module):
    """4096-bit fingerprint -> Linear(4096, 1024) -> HMCN-F -> ClassyFire class scores."""

    def __init__(self, config: dict, classes: Dict[str, List[str]]):
        super().__init__()
        self.config = config
        self.classes = {lvl: list(classes[lvl]) for lvl in LEVELS}
        self.proj_fp = nn.Linear(config["fp_dim"], config["final_embedding_dim"])
        self.mol_class_model = HMCNFHead(
            in_dim=config["final_embedding_dim"],
            n_superclass=len(self.classes["superclass"]),
            n_class=len(self.classes["class"]),
            n_subclass=len(self.classes["subclass"]),
            dropout=config["hmcnf_dropout"],
            h_size=config["hmcnf_h_size"],
        )
        self.eval()

    @classmethod
    def from_pretrained(cls, path_or_repo: str = "HassounLab/MSClassifier-MIST-HMCNF",
                        revision: Optional[str] = None, map_location: str = "cpu"):
        from safetensors.torch import load_file
        if os.path.isdir(path_or_repo):
            root = path_or_repo
        else:
            from huggingface_hub import snapshot_download
            root = snapshot_download(path_or_repo, revision=revision,
                                     allow_patterns=["config.json", "classes.json", "model.safetensors"])
        with open(os.path.join(root, "config.json")) as f:
            config = json.load(f)
        with open(os.path.join(root, "classes.json")) as f:
            classes = json.load(f)
        model = cls(config, classes)
        model.load_state_dict(load_file(os.path.join(root, "model.safetensors"), device=map_location), strict=True)
        return model.eval()

    def forward(self, fp):
        return self.mol_class_model(self.proj_fp(fp))

    @torch.no_grad()
    def predict(self, fps, batch_size: int = 1024, device: Optional[str] = None) -> Dict[str, np.ndarray]:
        """fps: (N, 4096) array of MIST fingerprint probabilities or 0/1 RDKit bits.
        Returns {"class": (N, 765) float32 sigmoid scores}, one entry per level in ENABLED_LEVELS."""
        fps = np.asarray(fps, dtype=np.float32)
        if fps.ndim == 1:
            fps = fps[None, :]
        if fps.shape[1] != self.config["fp_dim"]:
            raise ValueError(f"expected {self.config['fp_dim']}-dim fingerprints, got shape {fps.shape}")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device).eval()
        out = {lvl: [] for lvl in LEVELS}
        for i in range(0, len(fps), batch_size):
            x = torch.from_numpy(fps[i:i + batch_size]).to(device)
            for lvl, logits in zip(LEVELS, self(x)):
                out[lvl].append(torch.sigmoid(logits).float().cpu().numpy())
        return {lvl: np.concatenate(v) if v else np.zeros((0, len(self.classes[lvl])), np.float32)
                for lvl, v in out.items() if lvl in ENABLED_LEVELS}

    def predict_df(self, fps, ids: Optional[Sequence] = None, levels: Sequence[str] = ENABLED_LEVELS,
                   top_k: Optional[int] = 5, threshold: Optional[float] = None, wide: bool = False,
                   **kw) -> pd.DataFrame:
        """Long table (id, level, rank, class, probability), keeping the top_k classes per
        level and/or those with probability >= threshold. wide=True returns one column per
        class instead ('<level>::<class name>')."""
        bad = [l for l in levels if l not in ENABLED_LEVELS]
        if bad:
            raise ValueError(f"levels {bad} are not available in this release; available: {list(ENABLED_LEVELS)}")
        probs = self.predict(fps, **kw)
        n = len(next(iter(probs.values())))
        ids = list(range(n)) if ids is None else list(ids)
        if wide:
            parts = [pd.DataFrame(probs[l], columns=[f"{l}::{c}" for c in self.classes[l]]) for l in levels]
            df = pd.concat(parts, axis=1)
            df.insert(0, "id", ids)
            return df
        parts = []
        for lvl in levels:
            p, names = probs[lvl], np.asarray(self.classes[lvl], dtype=object)
            order = np.argsort(-p, axis=1, kind="stable")
            ps = np.take_along_axis(p, order, axis=1)
            rank = np.broadcast_to(np.arange(1, p.shape[1] + 1), p.shape)
            if top_k is None and threshold is None:
                keep = np.ones(p.shape, dtype=bool)
            else:
                keep = np.zeros(p.shape, dtype=bool)
                if top_k is not None:
                    keep |= rank <= top_k
                if threshold is not None:
                    keep |= ps >= threshold
            r, c = np.nonzero(keep)
            parts.append(pd.DataFrame({"_row": r, "_lvl": LEVELS.index(lvl),
                                       "id": np.asarray(ids, dtype=object)[r], "level": lvl,
                                       "rank": rank[r, c], "class": names[order[r, c]],
                                       "probability": ps[r, c]}))
        df = pd.concat(parts, ignore_index=True).sort_values(["_row", "_lvl", "rank"], kind="stable")
        return df.drop(columns=["_row", "_lvl"]).reset_index(drop=True)


def _morgan(mol, radius=2, n_bits=4096):
    """Same bits as AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=4096), the
    call used to build the training fingerprints."""
    try:
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        return gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    except (ImportError, AttributeError):
        from rdkit.Chem import AllChem
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        return np.array(fp, dtype=np.float32)


def mols_to_fp(mols, n_bits=4096, radius=2):
    """RDKit Mol objects -> (N, n_bits) array, and a mask of which ones parsed (None = invalid)."""
    X = np.zeros((len(mols), n_bits), dtype=np.float32)
    ok = np.zeros(len(mols), dtype=bool)
    for i, m in enumerate(mols):
        if m is not None:
            X[i] = _morgan(m, radius, n_bits)
            ok[i] = True
    return X, ok


def smiles_to_fp(smiles: Sequence[str], **kw):
    from rdkit import Chem
    return mols_to_fp([Chem.MolFromSmiles(s) if isinstance(s, str) and s else None for s in smiles], **kw)


def inchi_to_fp(inchis: Sequence[str], **kw):
    from rdkit import Chem
    return mols_to_fp([Chem.MolFromInchi(s) if isinstance(s, str) and s else None for s in inchis], **kw)


def _rows_to_matrix(values, n_bits):
    """Each value: a length-n_bits vector, a '0101...' bit string, or a list of on-bit indices."""
    X = np.zeros((len(values), n_bits), dtype=np.float32)
    for i, v in enumerate(values):
        if isinstance(v, str):
            v = v.strip()
            if len(v) == n_bits and set(v) <= {"0", "1"}:
                X[i] = np.frombuffer(v.encode(), dtype=np.uint8) - ord("0")
                continue
            v = [int(t) for t in v.replace(",", " ").replace(";", " ").replace("[", " ").replace("]", " ").split()]
            X[i, v] = 1.0
            continue
        a = np.asarray(v, dtype=np.float32).ravel()
        if a.size == n_bits:
            X[i] = a
        else:                      # on-bit indices
            X[i, a.astype(int)] = 1.0
    return X


def load_fingerprints(path: str, n_bits: int = 4096, id_col: Optional[str] = None,
                      fp_col: Optional[str] = None, ids_path: Optional[str] = None):
    """Load fingerprints from .npy / .npz / .pkl / .csv / .tsv / .parquet. Returns (ids, X).

    - .npy: (N, n_bits) array; ids from ids_path (one per line) or row numbers.
    - .npz: arrays 'fp' (or the first 2-D array) and optional 'ids'.
    - .pkl: dict {id: vector} (the MIST / FRIGID output format), a 2-D array, or a DataFrame.
    - tables: an id column plus either n_bits numeric columns or one fingerprint column
      holding a bit string, an on-bit list or a vector.
    """
    ext = os.path.splitext(path)[1].lower()
    ids = None
    if ext == ".npy":
        X = np.load(path)
    elif ext == ".npz":
        z = np.load(path, allow_pickle=True)
        key = "fp" if "fp" in z.files else next(k for k in z.files if z[k].ndim == 2)
        X = z[key]
        ids = list(z["ids"]) if "ids" in z.files else None
    elif ext in (".pkl", ".pickle"):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict):
            ids = list(obj.keys())
            X = _rows_to_matrix(list(obj.values()), n_bits)
        elif isinstance(obj, pd.DataFrame):
            return _from_table(obj, n_bits, id_col, fp_col)
        else:
            X = np.asarray(obj)
    elif ext in (".csv", ".tsv", ".txt", ".parquet"):
        if ext == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, sep="," if ext == ".csv" else "\t")
        return _from_table(df, n_bits, id_col, fp_col)
    else:
        raise ValueError(f"unsupported fingerprint file type: {path}")
    X = np.asarray(X, dtype=np.float32)
    if ids is None and ids_path:
        ids = [l.strip() for l in open(ids_path) if l.strip()]
    if ids is None:
        ids = list(range(len(X)))
    return ids, X


def _from_table(df, n_bits, id_col=None, fp_col=None):
    num = df.select_dtypes(include=[np.number]).columns
    if fp_col is None and len(num) >= n_bits:
        cols = list(num[-n_bits:])
        X = df[cols].to_numpy(dtype=np.float32)
        rest = [c for c in df.columns if c not in cols]
    else:
        fp_col = fp_col or next((c for c in ("fp", "fingerprint", "fps", "mist_fp") if c in df.columns), None)
        if fp_col is None:
            raise ValueError(f"no fingerprint column found; pass --fp_col (columns: {list(df.columns)[:10]})")
        X = _rows_to_matrix(df[fp_col].tolist(), n_bits)
        rest = [c for c in df.columns if c != fp_col]
    id_col = id_col or next((c for c in ("id", "identifier", "spec_id", "name") if c in df.columns),
                            rest[0] if rest else None)
    ids = df[id_col].tolist() if id_col is not None else list(range(len(df)))
    return ids, X
