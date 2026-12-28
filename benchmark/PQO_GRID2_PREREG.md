# Pre-specified predictions for a second organisation grid: NSG and IVF over an HNSW coarse quantiser (bead sn-article-template-003)

Written and committed BEFORE any cell of this grid has been built. It extends the first grid (`PQO_GRID_PREREG.md`, results in
`benchmark/results/pqo/grid_all.csv`) to two organisations that are not HNSW, to test whether the findings are specific to FAISS's HNSW.
The runner is `benchmark/pqo_grid2.py`, the analysis is `benchmark/pqo_grid2_analyse.py`; both apply the rules below unchanged.

## Design

- Same 25 embedding sets, vectors L2-normalised, ground truth and recall@10 as in the first grid. Projection: identity only (the first grid found
  no effect of an orthogonal projection when the quantiser is lossless). Quantisers: `f32`, `sq8`, `pq` (D/8 bytes), as in the first grid.
- **O = `nsg`:** FAISS `IndexNSG` with graph degree R = 32 (`IndexNSGFlat`, `IndexNSGSQ`, `IndexNSGPQ`), `search_L` = 512; other parameters at the FAISS defaults.
- **O = `ivfhnsw`:** an inverted file whose coarse quantiser is `IndexHNSWFlat` (M = 32, efConstruction = 200, efSearch = 512), nlist = min(4096, round(4 sqrt(N))),
  nprobe = min(128, nlist), codes not residual (the same stored codes as the scan). Coarse-quantiser graph bytes count towards the index.
- The comparison cells (`scan`, identity projection, the three quantisers) are taken from `grid_all.csv`, which already exists; nothing in them is rerun.
- 25 sets x 3 quantisers x 2 organisations = 150 new cells, one build each.

## Predictions and decision rules (tolerances fixed now)

A prediction is **supported** if at least 90% of its cells meet the tolerance. A cell that fails to build counts as a miss and is listed.

- **G5, the loss a quantiser costs is the same under the organisation as under a scan, over the same stored codes (H1 again).** For Q in {sq8, pq}:
  |loss(O) - loss(scan)| < 0.01, with loss(O) = recall(O, f32) - recall(O, Q). Unit: (set, Q), reported separately for `nsg` and `ivfhnsw`.
- **G6, the index overhead of the organisation does not depend on the quantiser.** For Q in {sq8, pq}: |overhead(O, Q) - overhead(O, f32)| < 10% of
  overhead(O, f32), with overhead(O, Q) = index bytes per vector of (O, Q) minus that of (scan, Q). Unit: (set, Q), separately for each organisation.
- **G7, descriptive (no tolerance).** The median over sets of the overhead of `nsg` (R = 32) at Q = f32, in bytes per vector, beside the median of `hnsw` (M = 32)
  from the first grid and of `ivfhnsw`; and the median search recall at Q = f32 of each organisation, to show how close each comes to exhaustive search.

## Reporting commitments

Every cell is reported (supplement table); a prediction that is not supported is reported as not supported, with its misses, and no tolerance is changed afterwards.
Limits that apply regardless of outcome: FAISS only, one machine, one build per cell, identity projection only, embedding sets of 3.6k to 57.6k documents.
