"""
Recover CANOPUS training SMILES from PubChem bulk files.
Streams CID-InChI-Key.gz and CID-SMILES.gz to build {inchikey: smiles}.
Output: data/canopus_full/smiles.pkl

Run once interactively before submitting the job array.
"""
import gzip
import pickle
import time

INCHIKEYS_TXT = 'data/canopus_full/inchikeys.txt'
CID_INCHIKEY_GZ = 'data/canopus_spec/CID-InChI-Key.gz'
CID_SMILES_GZ = 'data/canopus_spec/CID-SMILES.gz'
OUT_PKL = 'data/canopus_full/smiles.pkl'


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    log("Loading CANOPUS inchikeys...")
    with open(INCHIKEYS_TXT, 'r') as f:
        target_keys = set(line.strip() for line in f if line.strip())
    log(f"  {len(target_keys):,} inchikeys loaded")

    # Stream inchikey -> CID
    log(f"Streaming {CID_INCHIKEY_GZ}...")
    inchikey_to_cid = {}
    remaining = set(target_keys)
    n_lines = 0
    with gzip.open(CID_INCHIKEY_GZ, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            n_lines += 1
            if n_lines % 20_000_000 == 0:
                log(f"  ...{n_lines:,} lines, {len(inchikey_to_cid):,} matched, {len(remaining):,} remaining")
            if not remaining:
                break
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 3:
                continue
            cid, inchikey = parts[0], parts[2]
            if inchikey in remaining:
                inchikey_to_cid[inchikey] = cid
                remaining.discard(inchikey)
    log(f"  {len(inchikey_to_cid):,}/{len(target_keys):,} inchikeys resolved to CID")

    # Stream CID -> SMILES
    target_cids = set(inchikey_to_cid.values())
    log(f"Streaming {CID_SMILES_GZ}...")
    cid_to_smiles = {}
    remaining_cids = set(target_cids)
    n_lines = 0
    with gzip.open(CID_SMILES_GZ, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            n_lines += 1
            if n_lines % 20_000_000 == 0:
                log(f"  ...{n_lines:,} lines, {len(cid_to_smiles):,} matched, {len(remaining_cids):,} remaining")
            if not remaining_cids:
                break
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 2:
                continue
            cid, smiles = parts[0], parts[1]
            if cid in remaining_cids:
                cid_to_smiles[cid] = smiles
                remaining_cids.discard(cid)
    log(f"  {len(cid_to_smiles):,}/{len(target_cids):,} CIDs resolved to SMILES")

    # Build inchikey -> smiles
    inchikey_to_smiles = {}
    for ik, cid in inchikey_to_cid.items():
        smiles = cid_to_smiles.get(cid)
        if smiles is not None:
            inchikey_to_smiles[ik] = smiles

    log(f"Final: {len(inchikey_to_smiles):,}/{len(target_keys):,} inchikeys have SMILES")

    with open(OUT_PKL, 'wb') as f:
        pickle.dump(inchikey_to_smiles, f)
    log(f"Written to {OUT_PKL}")


if __name__ == '__main__':
    main()
