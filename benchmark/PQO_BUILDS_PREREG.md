# Pre-specified predictions for repeated builds (bead sn-article-template-5bd)

Written and committed BEFORE any repeated build has been run. The paper's H1 uses a tolerance of 0.01 that it describes as "about twice the query-sampling
and rebuild noise we measured", but only one rebuild was ever made (a second HNSW build moved a matched-effort loss by 0.006). This tests that
claim directly with independent builds. Runner: `benchmark/pqo_builds.py`; analysis: `benchmark/pqo_builds_analyse.py`, which applies the rules below unchanged.

## Design

- Datasets and queries as in the paper's RQ1-RQ4: Quora/MiniLM, SIFT1M and Quora/mxbai, the first 2,000 queries, exact L2 ground truth, recall@10, FAISS, L2 on the vectors as in the paper.
- Builds s = 0, 1, 2 (three independent builds per dataset). A build changes: the product-quantiser training sample and its k-means seed; the inverted-file training sample (200,000 vectors) and its k-means seed; the order in which vectors are added to HNSW (a seeded permutation, which changes the graph; ids are mapped back).
  Everything else is the paper's setting: PQ with D/8 subquantisers x 8 bits; IVF with nlist = 4 sqrt(N), nprobe = 128, default residual product codes (IVF-PQ as in the paper); HNSW M = 32, efConstruction = 200, efSearch = 512.
- Per build, five indexes: PQ scan, HNSW over float32, HNSW over PQ, IVF over float32, IVF over PQ. The float32 scan is exact (recall 1).
- loss(scan) = 1 - recall(PQ scan); loss(HNSW) = recall(HNSW float32) - recall(HNSW PQ); loss(IVF) = recall(IVF float32, nprobe 128) - recall(IVF PQ, nprobe 128).
  D_hnsw = loss(scan) - loss(HNSW) and D_ivf = loss(IVF) - loss(scan) are the H1 quantities of the paper's Table IX.

## Predictions and decision rules (tolerances fixed now)

- **B1, H1 holds in every build.** |D_hnsw| < 0.01 in each of the 9 (dataset, build) cells. Supported only if all 9 meet it.
- **B2, build noise is below the tolerance.** For each dataset, max - min of D_hnsw over the three builds is < 0.01. Supported only if all three datasets meet it.
- **B3, the sign of IVF-PQ's departure is stable where it is large.** The sign of D_ivf is the same in all three builds for SIFT1M and for mxbai, where the paper reports |D_ivf| of 0.042 and 0.040. No sign is predicted for Quora (the paper reports 0.005).
- **B4, descriptive (no tolerance).** For every dataset, the mean, minimum and maximum over builds of: PQ scan recall, D_hnsw, D_ivf. These replace the single-build figures wherever the paper quotes them with a spread.

## Reporting commitments

Every build is reported (supplement table). If B1, B2 or B3 is not supported the paper says so and the 0.01 tolerance is not revised afterwards. Limits regardless of outcome: three builds per dataset, one machine, FAISS only.
Not done in this bead: a second machine for throughput (only one machine is available), so throughput remains a one-machine result and the paper says so.
