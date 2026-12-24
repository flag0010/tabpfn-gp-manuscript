"""GPFN (Ubbens, Stavness & Sharpe 2025) on the same 10 random 80/20 splits as tabpfn_holdout.py.

GPFN is a prior-data fitted network trained on simulated breeding populations. Its trained models
ship only inside the jubbens/gpfn Docker image, so run this script inside that image (see gpfn.sh),
which puts the GPFN code on PYTHONPATH and the models in /deploy:
  mongoose.pt  unstructured (diverse) populations  -> GPFN, all species
  pika.pt      nested association mapping           -> GPFN_nam, soybean only

Each fit passes all markers; GPFN reduces them to its own features (PCA fit on the training lines)
inside util.inference.forward, exactly as its own inference.py does. No tuning.
Split i uses column cv_i of data/<species>_CVFs.csv; lines in fold 1 are the test set.
Results go to results/<species>_<tag>.csv (same columns as tabpfn_holdout.py) and, per test
line, results/preds/<species>_<tag>.csv. Finished fits are skipped on rerun.

Usage (inside the image): python gpfn_holdout.py soy --model /deploy/mongoose.pt --tag GPFN
       python gpfn_holdout.py soy --model /deploy/pika.pt --folds data/soy_family_folds.csv --tag GPFN_nam_family
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "results"


def load_geno(species):
    """Markers as float32 plus line ids, through the data/npy cache comparison_holdout.py uses.

    pandas needs >6 GB for the widest files (maize, switchgrass); this parses line by line.
    """
    cache = DATA / "npy"
    f = cache / f"{species}_geno.npy"
    if not f.exists():
        cache.mkdir(exist_ok=True)
        with open(DATA / f"{species}_geno.csv") as fh:
            header = fh.readline().rstrip("\n").split(",")
            ids, rows = [], []
            for line in fh:
                key, rest = line.rstrip("\n").split(",", 1)
                ids.append(key.strip('"'))
                rows.append(np.array(rest.split(","), dtype=np.float32))
        np.save(f, np.vstack(rows))
        (cache / f"{species}_markers.txt").write_text("\n".join(h.strip('"') for h in header[1:]))
        (cache / f"{species}_ids.txt").write_text("\n".join(ids))
    return np.load(f), (cache / f"{species}_ids.txt").read_text().split("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("species")
    ap.add_argument("--traits", nargs="+", default=None)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--model", default="/deploy/mongoose.pt")
    ap.add_argument("--tag", default="GPFN")
    ap.add_argument("--folds", default=None,
                    help="alternative fold file in the CVFs layout, e.g. data/soy_family_folds.csv")
    args = ap.parse_args()
    from util.tools import load_model  # GPFN code, on PYTHONPATH inside the image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run(load_model(args.model, device), args)


def run(model, args):
    from util.inference import forward

    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    device = next(model.parameters()).device
    model.eval()
    print(f"model {args.model} on {device}: feature_length={model.feature_length} "
          f"feature_selection={model.feature_selection}", flush=True)

    X, ids = load_geno(args.species)
    Y = pd.read_csv(DATA / f"{args.species}_pheno.csv", index_col=0)
    cvs = pd.read_csv(args.folds or DATA / f"{args.species}_CVFs.csv", index_col=0)
    assert [str(i) for i in Y.index] == ids and [str(i) for i in cvs.index] == ids

    OUT.mkdir(exist_ok=True)
    (OUT / "preds").mkdir(exist_ok=True)
    out_path = OUT / f"{args.species}_{args.tag}.csv"
    pred_path = OUT / "preds" / f"{args.species}_{args.tag}.csv"
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    preds = pd.read_csv(pred_path).to_dict("records") if pred_path.exists() else []
    done = {(r["trait"], r["rep"]) for r in rows}

    for trait in args.traits or list(Y.columns):
        y = Y[trait].to_numpy(dtype=float)
        for rep in range(1, args.reps + 1):
            if (trait, rep) in done:
                continue
            test = cvs[f"cv_{rep}"].to_numpy() == 1
            t0 = time.time()
            # forward() normalizes y and rescales markers itself; predictions come back in
            # training-standardized units, which Pearson r ignores. Map back for the preds file.
            ytr = y[~test]
            with torch.no_grad():
                z = np.asarray(forward(X[~test], ytr.copy(), X[test], model), dtype=float).ravel()
            yhat = z * ytr.std() + ytr.mean()
            secs = time.time() - t0
            r = np.corrcoef(y[test], yhat)[0, 1]
            rows.append(dict(species=args.species, trait=trait, rep=rep, model=args.tag,
                             n_train=int((~test).sum()), n_test=int(test.sum()), n_features=X.shape[1],
                             n_estimators=1, r=r, seconds=secs))
            preds += [dict(trait=trait, rep=rep, id=i, y=a, yhat=b)
                      for i, a, b in zip(Y.index[test], y[test], yhat)]
            pd.DataFrame(rows).to_csv(out_path, index=False)
            pd.DataFrame(preds).to_csv(pred_path, index=False)
            print(f"{args.species} {trait} rep{rep} r={r:.4f} ({secs:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
