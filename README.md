# Less is More: Scalable Product Duplicate Detection with One Learned Parameter

Code for the paper of the same name (C. Concha Kostin, Erasmus University Rotterdam).

## What this project is about

Web shops describe the same product in different ways, so finding the listings that describe the same product (*duplicate detection*) is hard. Comparing every pair of listings is also expensive: the 1,624 television listings in our data set already form 1.32 million pairs.

The research question is: **using only one learned parameter, how far can the number of comparisons be reduced before $F_1$ falls noticeably below that of comparing all pairs?**

The method uses each listing's information twice:

1. **Finding candidates.** Title tokens are weighted by how rare they are (*surprise*) and how evenly they are spread over the shops (*shop entropy*). Each listing is reduced to a *kernel* of its most informative tokens. The kernels are hashed with weighted MinHash and locality-sensitive hashing (LSH), so only listings that land in the same bucket are compared.
2. **Deciding.** A candidate pair is a duplicate if it shares a model code as written in the title. Without a shared code, a rarity-weighted similarity must reach a threshold $\theta$, which is the only learned parameter. Each listing can match at most one listing per other shop.

MinHash and LSH are implemented from scratch (`src/minhash.py`, `src/lsh.py`); no LSH library is used. The method itself needs only the Python standard library.

Main result (50 bootstraps): comparing all pairs gives $F_1 = 0.832$. With 0.43% of the comparisons $F_1$ is 0.825, and the first noticeable drop comes at 0.06% ($F_1 = 0.765$).

## How to use the code

**Requirements:** Python 3.10 or newer. The method itself needs nothing else. The plots need `matplotlib`; extracting numbers from the earlier papers needs `pymupdf` and `pillow`.

```bash
pip install -r requirements.txt
```

**Data:** the data set is not in the repository. Download [TVs-all-merged.zip](https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip), unzip it, and put `TVs-all-merged.json` in `data/`:

```
data/TVs-all-merged.json
```

**Run:** every script is run from the project root as a module:

```bash
python -m experiments.run_main             # the whole method once, on all listings (a quick look)
python -m experiments.run_bootstrap 50 3   # the evaluation: 50 bootstraps, band size r = 3
python -m experiments.run_bootstrap 50 all # the same without LSH: every pair is compared
```

`run_bootstrap` prints the LSH measures (fraction of comparisons, pair quality, pair completeness, $F_1^*$) and the final precision, recall and $F_1$, averaged over the bootstraps.

## Structure of the code

```
src/                     the method
  aliases.py             names for the data types (Product, Tokens, Pair, Signature, ...)
  data.py                load_data: reads the JSON into one list of listings
  tokens.py              titles to tokens: units, codes and their prefixes, featuresMap numbers, kernels, and the decision tokens (written codes + other tokens)
  scoring.py             token numbers (surprise, shop entropy, score) and the candidate score of a pair
  minhash.py             weighted MinHash signatures
  lsh.py                 LSH: bands, buckets, cross-shop candidate pairs
  decide.py              one-to-one matching, threshold theta and grouping (union-find)
  dedupe.py              same-shop duplicates
  pipeline.py            find_candidates (steps 1-2) and match_pairs (steps 3-4) as functions
  evaluation.py          true duplicates, quality measures, bootstrap split, tuning of theta; the only file that reads modelID
experiments/             one script per result in the paper (see "Reproducing the paper")
past_papers/             numbers read from the MSM, MSMP and MSMP+ papers, for comparison
data/                    the data set (not in the repository, see above)
results/                 CSV files and figures written by the experiments (not in the repository)
```

## From the paper to the code

The paper splits the method into six steps (Fig. 1 of the paper). The docstrings in `src/` number the steps differently, so follow the paper's numbers below.

| Paper step | What it does | Code |
|---|---|---|
| 1. Tokenize & score | title tokens, codes and prefixes, featuresMap numbers; $I(t)$, $H(t)$, $s(t)$ | `tokens.tokenize_text`, `tokens.featuresMap_numbers`, `scoring.get_stats`, `scoring.scores` |
| 2. Kernels, MinHash, LSH | kernel per listing, weighted MinHash signature, banding | `tokens.kernel_tokens`, `minhash.make_random_numbers`, `minhash.minHashing`, `lsh.LSH`; all called by `pipeline.find_candidates` |
| 3. Decision tokens | written codes and other tokens, weighted by surprise | `tokens.decision_tokens`, `scoring.token_weights` |
| 4. Cross-shop decisions | candidate score $\sigma(a,b)$, one-to-one matching, threshold $\theta$ | `scoring.score_pairs`, `decide.best_matching` (called by `pipeline.match_pairs`), then `decide.final_decision` |
| 5. Same-shop duplicates | two listings of one shop with a shared code and similar titles | `dedupe.same_shop_duplicates` |
| 6. Grouping | union-find over the duplicates of steps 4 and 5 | `decide.final_decision` |

The threshold $\theta$ is applied in `final_decision` (step 6 in the code), although the paper describes it as part of step 4. The result is the same.

## Paper terms and code names

Some names in the code differ from the words in the paper:

| Paper | Code | Note |
|---|---|---|
| listing | `Product`, `products`, "product" in comments | One JSON record. The paper says *listing* because several listings can describe the same product; the code's `products` list holds listings. |
| surprise $I(t)$ | `surprise` | $\log_2(n/d(t))$. |
| $d(t)$, $p_k(t)$ | `stats["token_freq"]`, `stats["token_shops"]` | Counts made by `get_stats`. |
| shop entropy $H(t)$ | `entropy` | |
| **score** $s(t) = I(t)\min\{H(t),1\}$ | `score`, `scores`, type `TokenScores` | Weight of a token for MinHash and LSH only. |
| decision weight $I(t)$ | `token_weights` | Also a `TokenScores` dict, but it holds surprise only (no entropy). |
| **candidate score** $\sigma(a,b)$ | `score_pairs`, type `PairScores`, `score` in `decide.py` | Score of a *pair*, not of a token. Pairs with conflicting codes are left out instead of getting 0. |
| weighted Jaccard $J_I$ | `weighted_jaccard` | |
| kernel $K_i$ | `kernel_tokens`, `kernelized_products` | Cut-off $s(t) > 3$: `score_cutoff` / `kernel_cutoff`. |
| signature, 240 entries | `Signature`, `minHashing`, `n_hashes` | The `minhash.py` docstring calls an entry a "round". |
| band size $r$; $b = 240/r$ bands | `band_size` | |
| candidates | `find_candidates`, `candidates` | |
| code (step 1) | `is_code`, `CODE_LENGTH = 6` | |
| written codes, other tokens | `decision_tokens` returns `(written_codes, other_tokens)` | |
| one-to-one matching | `best_matching` | Greedy, from the highest candidate score down. (Its docstring says "best total score"; the greedy version is what the code does and what the paper describes.) |
| same-shop duplicates | `same_shop_duplicates`, "double listings" in comments | |
| pair quality $PQ$, pair completeness $PC$, $F_1^*$ | `blocking_quality` | |
| precision, recall, $F_1$ | `pq_pc_f1` | One formula serves both: on candidate pairs it gives $PQ$, $PC$, $F_1^*$; on final duplicates it gives precision, recall, $F_1$. |
| nine-point moving average | `tune_theta(window=4)` | `window` counts points on *each* side: 4 + 1 + 4 = 9. |

## Reproducing the paper

Every experiment uses the same bootstrap splits (fixed seed 0) and the same MinHash random numbers (seed 8), so results are reproducible. Each script writes its CSV to `results/`.

| In the paper | Command | Output |
|---|---|---|
| Data set numbers (listings, pairs, duplicates) | `python -m experiments.describe_data` | printed |
| Fig. 2 and Performance: curves over band sizes, all-pairs $F_1$ | `python -m experiments.run_lsh_curve 50` | `lsh_curve.csv`, `all_pairs.csv` |
| Fig. 2 (the figure) | `python -m experiments.plot_paper` | `paper_figure.pdf`, `past_papers_table.csv` |
| Fig. 3: contribution of each component | `python -m experiments.run_components 50 3`, then `python -m experiments.plot_components` | `components.csv`, `components_figure.pdf` |
| Sensitivity to the hand-set constants | `python -m experiments.run_sensitivity 50 3` | `sensitivity.csv` |
| Failure analysis | `python -m experiments.run_failure_modes 50 3` | `failure_modes.csv` |
| One band size, with spread over bootstraps | `python -m experiments.run_bootstrap 50 3` | printed |

The first argument is the number of bootstraps, the second the band size $r$.

## Earlier papers (`past_papers/`)

To compare with MSM, MSMP and MSMP+, their reported numbers are extracted into CSV files that `plot_paper.py` reads:

| Paper | Script | CSV |
|---|---|---|
| MSM (van Bezu et al., SAC 2015) | `extract_msm_sac2015.py` | `msm_sac2015.csv` |
| MSMP (van Dam et al., SAC 2016) | `extract_msmp_sac2016.py` | `msmp_sac2016.csv` |
| MSMP+ (Hartveld et al., CAiSE 2018) | `extract_msmpplus_caise2018.py` | `msmpplus_caise2018.csv` |

The PDFs are not in the repository (copyright). To rerun an extraction, download the PDF into `past_papers/` and run, for example, `python extract_msmp_sac2016.py sac2016.pdf msmp_sac2016.csv` from inside `past_papers/`:

- MSM: https://personal.eur.nl/frasincar/papers/SAC2015c/sac2015c.pdf
- MSMP: https://personal.eur.nl/frasincar/papers/SAC2016/sac2016.pdf
- MSMP+: https://personal.eur.nl/frasincar/papers/CAISE2018a/caise2018a.pdf

The MSMP vector figures are read exactly; the MSMP+ figures are raster images, so their values are read from pixels (about ±0.003). As the paper explains, the reported pair quality of these papers is inconsistent with their pair completeness, so the $F_1^*$ computed from them is only an upper bound.
