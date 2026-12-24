# Is the Bitter Lesson coming to genomic prediction?

Code, data and results for the manuscript *Is the Bitter Lesson coming to genomic prediction? An
untuned tabular foundation model matches or beats specialized methods* (Lex Flagel;
Gencove Inc. and University of Minnesota). The manuscript is in [`manuscript/`](manuscript/): LaTeX source (`main.tex`) and the
built PDF (`main.pdf`).

We give TabPFN-3.5, a general-purpose pretrained tabular model, the marker matrix directly,
with no genetics-specific modeling and no tuning, and benchmark it on the six-species,
18-trait genomic prediction dataset of Azodi et al. (2019). This repository builds on our
TabPFN-3.5 hackathon entry (`flag0010/tabular-genomic-prediction-tabpfn-hackathon-2026`) and adds
comparison models rerun on identical splits, a held-out-family validation for soybean, and the
manuscript.

## Main results

- **On identical splits**, TabPFN-3.5 was ahead of the best of GBLUP, RKHS and ENet (each on all
  markers or on TabPFN's reduced input) and GPFN on 12 of 18 traits and significantly behind on only
  one (spruce wood density), with significant gains on all three soybean traits (+0.017 to +0.041 in
  Pearson's r), rice flowering time and switchgrass anthesis date. See `results/paired_best.csv` and Figure 1.
- **Given the same reduced input** (GBLUP-hybrid, RKHS-hybrid, ENet-hybrid), those three models
  were never significantly better than TabPFN-3.5 on the four species with more than 20,000 markers, and TabPFN-3.5 was
  significantly better on rice flowering time (`results/paired_matched.csv`).
- **Holding out whole soybean families** removed TabPFN's soybean advantage: all models lost
  most of their accuracy and TabPFN performed on par with GBLUP, RKHS and GPFN
  (`results/paired_comparison.csv`, rows with `design == "family"`).
- **On soybean random splits, accuracy is mostly between families.** TabPFN-3.5 ranked family
  means no better than GBLUP and RKHS and ranked sibs within a family no better or worse. Its lead
  came from putting more of its predicted variation on family means. Given the family labels,
  TabPFN-3.5 was on par with GBLUP with family as a fixed effect on R8 and yield and ahead on height (`results/within_between.csv`,
  `results/within_between_fam.csv`).
- **GPFN** (Ubbens et al. 2025), a transformer pretrained on simulated breeding populations, was the
  best comparison model on all three switchgrass traits and sorghum yield, by at most 0.007. It was
  behind TabPFN-3.5 on 14 of 18 traits, significantly on 7 (`results/paired_comparison.csv`).
- **Against the 18 published methods**, TabPFN-3.5 had the best median rank and ranked first
  on 11 of 18 traits (`results/method_ranks.csv`). Published means come from different random
  splits, so the manuscript treats this ranking as descriptive.
- **TabPFN-4** (Prior Labs' hosted API, untuned) improved on TabPFN-3.5 for all three soybean
  traits (+0.014 to +0.039) and for spruce wood density (+0.039). It was on par for the other
  two spruce traits and, with whole soybean families held out, on par with GBLUP and RKHS
  (`python compare_tabpfn4.py soy`, `... soy family`, `... spruce`).

## Repository layout

| Path | What it is |
|---|---|
| `data/` | Azodi et al. (2019) data: a checksum-verified mirror (`mirror/`), Table S5 of that paper, and the soybean held-out-family folds (`soy_family_folds.csv`, written by `make_family_folds.py`). See [`data/README.md`](data/README.md). |
| `tabpfn_holdout.py` | TabPFN-3.5 fits on 10 replicate 80/20 holdouts (raw, PCA, thinned or hybrid input). |
| `comparison_holdout.py` | GBLUP, RKHS, GBLUP-thin, GBLUP with soybean family as a fixed effect, and elastic-net fits on the same holdouts (CPU only). |
| `gpfn_holdout.py`, `gpfn.sh` | GPFN fits on the same holdouts, run inside the authors' Docker image (`jubbens/gpfn`), the only source of its trained models. |
| `tabpfn4_holdout.py`, `compare_tabpfn4.py` | TabPFN-4 through the Prior Labs API (soybean and spruce raw markers) and its comparison with TabPFN-3.5, GBLUP, RKHS and ENet. |
| `rrblup_holdout.R` | rrBLUP in R, used to check that `comparison_holdout.py`'s GBLUP reproduces `rrBLUP::kin.blup`. |
| `summarize_results.py` | Ranks TabPFN among the 18 published methods. |
| `compare_models.py` | Paired comparisons of TabPFN with each comparison model, with corrected resampled t intervals. |
| `within_between.py` | Splits soybean accuracy into between-family and within-family parts from saved test-line predictions. |
| `make_tables.py`, `make_figure1.py` | Build the manuscript's tables (`manuscript/tables/`) and Figure 1 (`manuscript/figures/`). |
| `results/` | Per-replicate results for every model and input (one CSV per species and model), plus the summary tables. `results/preds/` holds test-line predictions for the soybean population-structure analysis. |
| `run_all.sh` | Runs everything (see below). |

Model names in `results/`: `TabPFN` (raw markers, default ensemble), `TabPFN_cover` (enough
ensemble members to see every column), `TabPFN_hybrid100_cover` (100 PCs + 19,900 thinned
markers), `TabPFN_PCA` (all principal components), `TabPFN_PCA768` (soybean, top 768 components), `TabPFN_thin_cover`, `TabPFN_all_cover` (all rice markers, past the
20,000-column limit), and the comparison models `GBLUP`, `RKHS`, `GBLUP_thin`, `RKHS_thin`,
`GBLUP_hybrid`, `RKHS_hybrid`, `ENet`, `ENet_hybrid`, `GPFN` (pretrained on simulated unstructured
populations, which its authors call Mongoose), `GPFN_nam` (soybean only; pretrained on simulated nested
association mapping populations, which they call Pika), `GBLUP_fam` (soybean family as a fixed
effect), `rrBLUP` (`_thin`: the 19,900 thinned markers; `_hybrid`: TabPFN's hybrid input). A
`_family` suffix marks the soybean held-out-family splits. `TabPFN_p`, `GBLUP_p`, `RKHS_p` and
`GBLUP_fam_p` are soybean reruns that also saved test-line predictions, and `TabPFN_fam` is
TabPFN-3.5 on raw markers plus one-hot family labels given to every ensemble member.
`TabPFN4` and `TabPFN4_family` are TabPFN-4 (API model `v4_default`) on raw markers. A blank
`r` means the model predicted a constant (an elastic net that kept no markers); the analysis
counts it as r = 0.

## Reproducing the results

Python 3.10 or newer. Unpack and verify the data first:

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/prepare_data.py          # unpacks data/mirror and checks it against Dryad
```

**Tables, figure and PDF from the saved results** (no fitting; a minute):

```
./run_all.sh outputs
```

This needs a LaTeX installation with `latexmk` for the PDF; the tables and figure are written
without it.

**Refitting everything:**

```
./run_all.sh comparisons   # CPU only; about 4 hours on a laptop, most of it elastic net
./run_all.sh gpfn          # needs Docker; on an Apple M4 Pro under emulation, seconds (rice) to 2.5 min (soybean) per fit
./run_all.sh tabpfn        # needs a GPU and a Prior Labs account; about 22-93 s per fit
./run_all.sh tabpfn4       # TabPFN-4 through the Prior Labs API (pip install tabpfn-client)
./run_all.sh rrblup        # optional check in R (package rrBLUP)
./run_all.sh outputs
```

The fitting scripts skip fits whose results are already saved, so delete the relevant
`results/*.csv` files first to refit from scratch. TabPFN runs in the manuscript used the
integrated GPU of an Apple M4 Pro chip. The first TabPFN run opens a browser to log in to Prior
Labs and accept the TabPFN-3.5 license; without a browser, accept it at
https://ux.priorlabs.ai and set `TABPFN_TOKEN` to your API key.

## Use of generative AI

Claude (Anthropic) helped write and run the comparison-model code, verify citations, and
draft and revise the manuscript; ChatGPT (OpenAI) reviewed a draft. See the manuscript's
"Use of generative AI" statement.

## License

Code: MIT (see [`LICENSE`](LICENSE)). Data: Azodi et al. (2019), CC0, from Dryad
(doi:10.5061/dryad.xksn02vb9). The TabPFN-3.5 model weights are not included; Prior Labs
licenses them separately.

## Citation

If you use this work, please cite the manuscript (https://www.biorxiv.org/content/10.64898/2026.11.03.764067v2) and
Azodi CB et al. (2019), Benchmarking parametric and machine learning models for genomic
prediction of complex traits, *G3* 9(11):3691–3702, doi:10.1534/g3.119.400498.
