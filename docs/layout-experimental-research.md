# Experimental layout ranking

The layout API returns an experimental score matrix with the same number and
cell order as the formal matrices. The page labels it
`experimental_research_score` and displays formal probabilities alongside it.
The experimental model has independent parameters and has no input into formal
calibration, `alpha`, Hungarian assignment, or outcome storage.

## Reproduce the study

Use the read-only Calc corpora produced by synchronous UNO recalculation. The
local corpus directory contains `development.bin`, `validation.bin` and a newly
generated `later.bin`, plus their JSON manifests. Each binary row contains all
seven print sequences in ascending board size, using one byte per number. The
study uses the 40-cell sequence, balances the two portrait rotations, and masks
ten positions per board. Complete permutations are deduplicated across all
splits. Raw synthetic corpora and private photo rows stay outside the repository.

```bash
python -m tools.layout_research_study fit --corpus /private/calc --output /private/model.json
# Generate the fresh Calc stream in a separate process after freezing model.json.
python -m tools.layout_research_study fresh --corpus /private/calc --output /private/model.json
LAYOUT_RESEARCH_MODEL=/private/model.json python -m uvicorn taiwan_lottery.main:app
```

An artifact is specific to 8×5 with ten hidden cells, including the assumed
rotation distribution. It represents an experimental manufacturing source.
Without a compatible artifact, the research layer pools the available native
model matrices. Uniform inputs yield a uniform output.

The mathematical bank covers number attributes, candidate coordinates,
interactions, and visible-board context. Manhattan, one-hop and two-hop
features are consumed by the spatial logistic scorer. The full conditional
logistic scorer and Bradley–Terry comparison view share fitted odds.
Weighted permutation likelihood sums over feasible bijections exactly. A
separate Plackett–Luce-style completion assigns numbers sequentially over free
cells. The Hamming model mixes development permutations weighted by the
number of their matches on publicly visible cells, with smoothing.

The discovery scan compares three feature-bin thresholds per feature. Its null
uses each board's own candidate set and BH correction is applied separately in
development and validation. Candidate features are deterministic once the
public board and location are specified. The study reports marginal bin MI,
conditional held-out log-score gains against the uniform reference, joint gain,
and leave-family-out relevance and redundancy proxies. These do not estimate
an unrestricted population CMI from a single observation per public board.

Reliability, fixed-prior stacking and hierarchical stacking are fit in
validation. The final logarithmic pool discounts correlated model outputs.
The product-of-experts comparison uses stronger log-score concentration and is
evaluated separately. Model selection is frozen before the fresh stage. All
fresh outcomes are Calc-derived and there is no resolved outcome for the real
target-19 board.
