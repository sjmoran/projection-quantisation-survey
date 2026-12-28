# Pre-specified predictions for the PQO factorial grid (bead sn-article-template-7xt)

Written and committed BEFORE any grid result exists. The grid script is `benchmark/pqo_grid.py`; results go to
`benchmark/results/pqo/grid_*.csv`; the analysis script `benchmark/pqo_grid_analyse.py` applies exactly the rules below.
Anything not stated here is exploratory and is reported as such.

## Design

- **Data.** The 25 cached embedding sets (`~/.cache/bitbudget/emb_<embedder>_<corpus>.npz`: 7 embedders x 4 BEIR corpora, minus
  the combinations not cached), vectors L2-normalised. Ground truth: exact top-10 by inner product over the float32 vectors.
  Metric: recall@10 against that ground truth, all queries of each set.
- **P (projection, dimension-preserving orthogonal maps, no centring, so exact inner products are unchanged):**
  `identity`; `rot` = a random orthogonal matrix (seed 0); `pca` = the orthonormal eigenvector basis of the document covariance
  (all dimensions kept, data not centred).
- **Q (quantiser, FAISS):** `f32` (float32); `sq8` (8-bit scalar quantiser); `pq` (product quantiser, m = D/8 sub-quantisers, 8 bits, so D/8 bytes per vector).
- **O (organisation, FAISS):** `scan` (exhaustive); `ivf` (inverted file, nlist = min(4096, round(4 sqrt(N))), nprobe = min(128, nlist), codes NOT residual, so the same stored codes are used);
  `hnsw` (M = 32, efConstruction = 200, efSearch = 512).
- 3 x 3 x 3 = 27 cells per embedding set; one build per cell; no tuning of any parameter above after the first result is seen.
- **Loss** of Q within a (data, P, O) cell: recall(O, f32, P) minus recall(O, Q, P). For `scan`, recall(scan, f32, P) is the exact ranking.
- **Index bytes per vector:** the serialised FAISS index size divided by N. Overhead of O at (P, Q): index bytes(O, Q) minus index bytes(scan, Q).

## Predictions and decision rules (tolerances fixed now)

A "cell" is one (embedding set, P, Q) triple. A prediction is **supported** if at least 90% of its cells meet the tolerance, and **not supported** otherwise. Cells that miss are listed.

- **G1, P is inert when Q is lossless.** For Q = f32 and every O, recall differs by less than 0.005 between any two P choices (an orthogonal map does not change inner products). A miss means a numerical or implementation artefact, not a finding.
- **G2, the loss that a quantiser costs does not depend on the organisation over the same stored codes (H1, generalised).** For Q in {sq8, pq}, each P, and O in {hnsw, ivf}: |loss(O) - loss(scan)| < 0.01.
  Reported separately for hnsw and ivf. (The paper's H1 covered HNSW only; IVF is included here because the codes are not residual.)
- **G3, the memory overhead of an organisation does not depend on the quantiser.** For O in {hnsw, ivf}: |overhead(O, Q) - overhead(O, f32)| is below 10% of overhead(O, f32), for Q in {sq8, pq}. Reported per O.
- **G4, interaction between P and Q (descriptive, no tolerance).** Report, per Q in {sq8, pq}, the fraction of embedding sets in which `pca` beats `identity` by more than 0.005 recall under scan, and the same for `rot`. No claim is made in advance about the direction.

## Reporting commitments

- Every cell is reported (supplement table); the main text gives pass rates per prediction and names the failures.
- If G2 or G3 is not supported, the paper says so and describes the interaction; no tolerance is changed afterwards.
- Limits that apply regardless of outcome: FAISS only, one machine, one build per cell, exhaustive ground truth, embedding sets of 3.6k to 57.6k documents.

## Addendum (committed before any grid result was inspected)

The grid run had started but no row of `grid_all.csv` had been read or analysed when this addendum was written. A one-set pilot (`minilm_nfcorpus`, written to a temporary file and discarded) was used only to debug the script; no design parameter changed after it.

- **Unit of analysis.** G1 compares P choices, so its unit is an (embedding set, O) pair at Q = f32, not an (embedding set, P, Q) triple. G2 and G3 units are as stated above. The 90% rule applies to the unit of each prediction.
- **Recall of f32 under scan** is the measured value (about 0.998, because ground truth is by inner product and the index uses L2 on unit-norm vectors, so a few near-ties differ). Losses always subtract the measured recall of f32 in the same (set, P, O) cell, as defined above.
- **Failed cells** (an exception while building) count as misses for the predictions that need them, and are listed.
