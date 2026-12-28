# Graph construction × query-distance experiment — 5 October 2026

Written before running this experiment. This is a prospective extension prompted by the reviewer audit, not a retrospective relabelling of H1. Earlier experiments and the synthetic implementation checks are known. No priority claim is made for factorial ablation or quantisation-aware graphs.

## Question and controls

Does changing the distance representation used to build an HNSW graph have the same effect when queries navigate with float32 or with the same fixed PQ codes? Existing diagonal comparisons change both construction and query distances and cannot separate those effects.

Use FAISS 1.13.2, L2, M=32, efConstruction=200. A 2×2 crosses native float32/PQ construction (B) with float32/PQ query distances (S). PQ uses D/8 eight-bit subquantisers. For each seed, copy graph topology into the other storage representation without rebuilding edges. Verify the entire topology and entry point are unchanged by copying, identical levels across the two constructed graphs, and identical codes across the PQ query configurations. Use one build/search thread to remove concurrent insertion order as a confound. Query distance changes both navigation and result scoring in native search, so native recall alone does not isolate routing.

Primary routing diagnostic: record every candidate scored at level zero with an accept-all PyCallbackIDSelector. In this FAISS version the callback is invoked independently of result-heap admission, and its return value cannot exclude any candidate. Verify traced searches reproduce uninstrumented top-ten IDs/distances. Count exact ground-truth neighbours in the traced candidate set. This is candidate coverage (an oracle re-scoring diagnostic), not deployable recall or an inference of end-to-end speed. Upper-layer-only distance evaluations are not included in this candidate set. FAISS ndis is reported separately. No claim of pure routing attribution is made from native top-ten recall.

## Data, replication and operating points

- Datasets: SIFT1M, Quora/MiniLM and Quora/mxbai, from existing local data loaders; their existing normalisation conventions are retained.
- Fixed random subset of 100,000 database vectors per dataset, selected with RandomState(20261005), unchanged across builds. First 1,000 held-out queries. Exact float32 ground truth is recomputed against that subset. This diagnostic does not replace the full-corpus benchmark.
- Build seeds 0, 1, 2; PQ training order and clustering seed, and common insertion permutation, vary across builds. Within a build the four cells share data, codes, insertion IDs, hierarchy levels and parameters except the declared factors.
- efSearch = 16, 64, 256, 512; the primary operating point is 64. Report all four settings and all builds, including null or reversed effects.
- Native query timing: one warm-up, three batch measurements, median latency per query; rotate cell order by seed. Timing excludes tracing, embedding, construction and oracle re-scoring. Native configurations have different storage bytes, so this is an attribution experiment, not a matched-memory ranking.

## Estimands and reporting

Let C(B,S) be mean level-zero candidate coverage of exact top-ten neighbours. Report construction effects C(Q,S)-C(F,S), conditional on S, and interaction
I = [C(Q,Q)-C(F,Q)] - [C(Q,F)-C(F,F)].

This difference-in-differences is a standard factorial contrast, not a new theorem. Report per-build values, means/ranges, and paired query bootstrap intervals conditional on each build (5,000 resamples, seed 0). No population equivalence claim or pass/fail novelty threshold. A negligible interaction remains informative only about the tested settings; it must not be reframed as proof of separability.

Report native top-ten recall, candidate coverage, unique level-zero candidates, FAISS distance counts, median native latency, graph/code/storage bytes and analytic runtime cache costs. PQ-built/float-query is a diagnostic hybrid, not a proposed method. PQ query storage excludes floats unless an oracle re-scoring deployment is explicitly costed; an actual float oracle would require 4ND extra bytes plus its computation. Training/build peak RSS is not measured.

## Prior work and distinction

FAISS already composes transforms, compression and search. SymphonyQG (Gou et al., PACMMOD 2025, arXiv:2411.12229v1 §4.2.3) ablates graph construction and query mechanisms; DiskANN and compressed graph methods already distinguish construction from query representations. Our contribution is not discovering that these interact. The proposed contribution is applying a reproducible attribution procedure across the survey's examples, and testing graph construction × query-distance interaction with fixed-topology swaps and a candidate-coverage control in the stated regimes.

Implementation sources: FAISS v1.13.2 `faiss/impl/HNSW.cpp` (`search_from_candidates`, accept-all selector before heap admission), `faiss/IndexHNSW.cpp` (query distance computer obtained from storage). The audit does not establish that no earlier paper used this exact experiment.
