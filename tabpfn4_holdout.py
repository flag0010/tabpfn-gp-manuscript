"""TabPFN-4 (Prior Labs API) on the same 10 replicate 80/20 holdouts as tabpfn_holdout.py.

Raw markers only (soybean 4,234 and spruce 6,930 markers fit under the API's 23,000-column limit).
Replicate i uses column cv_i of data/<species>_CVFs.csv; lines in fold 1 are the test set.
No tuning. Results go to results/<species>_TabPFN4.csv (same columns as tabpfn_holdout.py) and,
per test line, results/preds/<species>_TabPFN4.csv. Finished fits are skipped on rerun.

Usage: python tabpfn4_holdout.py soy [--traits HT] [--reps 10] [--model v4_default]
       python tabpfn4_holdout.py soy --folds data/soy_family_folds.csv --tag TabPFN4_family
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("species")
    ap.add_argument("--traits", nargs="+", default=None)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--model", default="v4_default", help="tabpfn-client model_path")
    ap.add_argument("--tag", default="TabPFN4")
    ap.add_argument("--folds", default=None,
                    help="alternative fold file in the CVFs layout, e.g. data/soy_family_folds.csv")
    args = ap.parse_args()
    from tabpfn_client import TabPFNRegressor

    X = pd.read_csv(DATA / f"{args.species}_geno.csv", index_col=0)
    Y = pd.read_csv(DATA / f"{args.species}_pheno.csv", index_col=0)
    cvs = pd.read_csv(args.folds or DATA / f"{args.species}_CVFs.csv", index_col=0)
    assert X.index.equals(Y.index) and X.index.equals(cvs.index)
    X = X.to_numpy(dtype=np.float32)

    OUT.mkdir(exist_ok=True)
    (OUT / "preds").mkdir(exist_ok=True)
    out_path = OUT / f"{args.species}_{args.tag}.csv"
    pred_path = OUT / "preds" / f"{args.species}_{args.tag}.csv"
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    preds = pd.read_csv(pred_path).to_dict("records") if pred_path.exists() else []
    done = {(r["trait"], r["rep"]) for r in rows}

    for trait in args.traits or list(Y.columns):
        y = Y[trait].to_numpy()
        for rep in range(1, args.reps + 1):
            if (trait, rep) in done:
                continue
            test = cvs[f"cv_{rep}"].to_numpy() == 1
            t0 = time.time()
            model = TabPFNRegressor(model_path=args.model)
            model.fit(X[~test], y[~test])
            yhat = np.asarray(model.predict(X[test]), dtype=float)
            secs = time.time() - t0
            r = np.corrcoef(y[test], yhat)[0, 1]
            rows.append(dict(species=args.species, trait=trait, rep=rep, model=args.tag,
                             n_train=int((~test).sum()), n_test=int(test.sum()), n_features=X.shape[1],
                             n_estimators="api", r=r, seconds=secs))
            preds += [dict(trait=trait, rep=rep, id=i, y=a, yhat=b)
                      for i, a, b in zip(Y.index[test], y[test], yhat)]
            pd.DataFrame(rows).to_csv(out_path, index=False)
            pd.DataFrame(preds).to_csv(pred_path, index=False)
            print(f"{args.species} {trait} rep{rep} r={r:.4f} ({secs:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
