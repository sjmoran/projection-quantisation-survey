# Reproducible measurements

Companion experiments for *“Projection, Quantisation, and Organisation: A Survey of Compact-Code
Similarity Search.”* They populate the
paper's experimental section and read every method through the projection–quantisation–organisation
decomposition. The newer, component-wise experiments (`pqo_rqs.py`, `pqo_tables.py`, `pqo_boot.py`,
`h3_offset.py`, `cifar_float_control.py`, `opq_sift_probe.py`) are documented in the section at the end;
every number the paper quotes from them is a generated LaTeX macro in `../supp/pqo_numbers.tex` and
`../supp/pqo_boot_numbers.tex`.

## Verifying the paper's numbers (`make verify`)

The older tables of the paper (the per-family SIFT1M/Quora measurements, CIFAR-10, BEIR) are hand-typed, so
`make verify` (from the repo root) is the gate that keeps those numbers honest: it re-parses each
tabular in `sn-article.tex` by `\label` and diffs it, cell by cell, against the committed artifact
that produced it under `verified_artifacts/` (and the BitBudget cards for the generality table).
It exits non-zero on any drifted value, missing row, or absent artifact, and needs no heavy
dependencies — just the committed `.tex`/`.csv`/`.json`. `make verify-regen` first rebuilds the
artifacts that recompute cheaply from data already on disk (the seeded CIFAR Pareto), then
verifies. Artifacts are produced by the track scripts below; `verify_tables.py` lists the exact
mapping from each artifact to its paper `\label`.

| Track | Question | Scripts | Paper artifact |
|---|---|---|---|
| 1. Recall–latency–memory | where each family sits on the recall–QPS–bytes Pareto, and where the crossovers fall | `run_benchmark.py` | `tab:sift_measured`, `tab:quora_pareto` |
| 2. Embedding compression | how much retrieval quality is lost to binary / int8 / RaBitQ, and dimensions-vs-bits at matched bytes | `embed_beir.py`, `run_embedding_quant.py` | `tab:emb_quant`, `tab:emb_axis` |
| 2b. Generality across embedders | does the 32× one-bit result hold across seven embedders (incl. two OpenAI models), and is the e5 exception in the threshold or the embedding | `make_generality_table.py`, `audit_generality.py` (cards from [BitBudget](https://github.com/sjmoran/bitbudget)'s `build_board.sh`) | `tab:emb_generality` |
| 3. Supervised hashing | does supervision help (shallow GRH/KSH and a deep DPSH head), and how marginal class information and separation vary across code prefixes | `extract_cnn_features.py`, `train_deep_hash.py`, `run_cifar_supervised.py`, `cifar_pareto_seeds.py`, `plot_diagnostics.py` | `tab:cifar_measured`, `tab:cifar_pareto`, `fig:cifar_diagnostics` |

## macOS gotcha (read first)

`torch` and `faiss` each bundle their **own OpenMP runtime** and **hard-crash** (silently,
no traceback) if imported in the same process — including under MPS. Every pipeline here is
therefore split into a **torch-only** stage (embedding / feature extraction) and a separate
**numpy/faiss-only** stage (evaluation). Keep them apart if you adapt the scripts.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh            # end-to-end: every track, then prints where each .tex landed
```

…or run a single track as below.

---

## Track 1 — recall–latency–memory (FAISS)

One flagship per family, one engine (FAISS), so the comparison is fair and reproduces from
one command. ANN-Benchmarks datasets ship exact ground-truth neighbours.

| Family | Index | Axis |
|---|---|---|
| Exact | `IndexFlat` | — (recall = 1.0 baseline) |
| Graph | `IndexHNSWFlat` (sweep `efSearch`) | organisation `I` |
| Product quantisation | `IndexIVFPQ` (sweep `nprobe`) | `q` + `I` |
| Binary + re-rank | `IndexLSH`/ITQ sign codes + full-precision re-rank | `p`,`q` then re-rank |

```bash
python run_benchmark.py --smoke                       # tiny synthetic sanity check
python run_benchmark.py --dataset sift-128-euclidean  # classical SIFT1M (auto-downloads ~0.5 GB)
python run_benchmark.py --emb data/beir_quora_minilm.npz   # Pareto on a modern embedding corpus
```
Writes `results/<name>_points.csv` (full recall–QPS curve) and `<name>_table.tex`.

## Track 2 — embedding compression (BEIR)

Two stages (torch → numpy). The second model is **Matryoshka-trained**, so the truncation
baseline in the dimensions-vs-bits table is meaningful; truncated and PCA vectors are re-normalised before scoring.

```bash
# stage 1 (torch only): embed a few BEIR corpora with two models
for ds in scifact nfcorpus arguana fiqa; do
  python embed_beir.py $ds --model sentence-transformers/all-MiniLM-L6-v2 --tag minilm
  python embed_beir.py $ds --model mixedbread-ai/mxbai-embed-large-v1 --tag mxbai \
      --query-prompt "Represent this sentence for searching relevant passages: "
done

# stage 2 (numpy only): compression quality + projection-vs-quantisation tables
python run_embedding_quant.py scifact nfcorpus arguana fiqa --tag mxbai
python run_embedding_quant.py scifact nfcorpus arguana fiqa --tag minilm
```
Schemes: float32, int8, 1-bit binary, binary + full-precision re-rank, RaBitQ (averaged over
`--seeds` random rotations). Reported numbers are the mean over corpora; `±` is the standard
deviation **across corpora** (how stable the compression behaviour is). Writes
`results/embedding_quant_<tag>_table.tex` and `embedding_axis_<tag>_table.tex`.


Metric convention: both the local compression runner and the companion seven-embedder cards use exponential nDCG gains `2**rel - 1`. BEIR's default `ndcg_cut` uses linear gains, so these absolute scores are not directly comparable on graded relevance (NFCorpus in these corpora). The saved within-protocol comparisons are unchanged. ArguAna also omits BEIR's identical-ID exclusion.

## Track 2b — generality across seven embedders (`tab:emb_generality`)

The seven-embedder generality table is produced by the companion **BitBudget** package, not by
the scripts above: its `build_board.sh` runs `bitbudget.cli run` for each embedder
(`minilm`, `mxbai`, `bge-base`, `e5-base`, `gte-base`, `openai-3-small`, `openai-3-large`) over
three BEIR corpora (scifact, nfcorpus, arguana) and writes one `card_<embedder>.json` per model.
The OpenAI rows need `OPENAI_API_KEY`; every embedder uses its documented prompts (e5
`query:`/`passage:`, bge/mxbai a query instruction, gte symmetric). Those seven cards are
**vendored here** under `generality_cards/` so the table is reproducible from this repo
alone, with no API calls:

```bash
python make_generality_table.py > results/embedding_generality_table.tex  # cards -> LaTeX body
python audit_generality.py                                                # cards vs paper, every cell
```

`make_generality_table.py` maps the four reported columns to card aggregate methods
(`float32.ndcg`, `binary.pct_float`, `binary-mean.pct_float`, `binary+rerank.pct_float`);
`audit_generality.py` diffs each cell against the value printed in `tab:emb_generality` and exits
non-zero on any mismatch. Re-running BitBudget's scoring over the same cached embeddings
reproduces the cards byte-for-byte (the four audited columns are deterministic given the
embeddings), so the paper's numbers trace to committed data rather than to a one-off run.

## Track 3 — supervised hashing (CIFAR-10)

```bash
python extract_cnn_features.py                 # torch only: ResNet-18 feats -> data/cifar_cnn_feats.npz
python train_deep_hash.py --bits 16 32 64 --seeds 0   # torch only: DPSH deep hash head -> results/deep_codes_*.npz
python train_deep_hash.py --bits 64 --seeds 1 2       # torch only: extra seeds for the Pareto sweep
python run_cifar_supervised.py --features cnn --diagnostics --deep  # faiss only: LSH/ITQ/GRH/KSH + DPSH class-mAP
python plot_diagnostics.py                     # matplotlib: ../figs/cifar_diagnostics.pdf
python cifar_pareto_seeds.py                   # faiss only: supervised + deep codes vs float/PQ, 3-seed mean±std
```
Class-mAP over a Hamming ranking; `--diagnostics` adds per-bit class mutual information,
mAP(k), and the same-/different-class Hamming gap d′ for the saturation figure. `--deep` adds a
**DPSH** row (`tab:cifar_measured`, `tab:cifar_pareto`): a deep hash head (pairwise likelihood +
quantisation penalty) trained by `train_deep_hash.py` on the *same* frozen ResNet-18 features and
5,000-label split as GRH, so the deep row isolates the hashing **objective** rather than the
representation — a two-stage deep hash, not an end-to-end fine-tune. It is trained in its own
torch-only process and its packed codes are scored through the same faiss metric path as every
other method. GRH and DPSH use all 5,000 labelled images; KSH is fit on a 2,000-image subset with 300 anchors.

## Reproducibility notes

* The CIFAR database is label-sorted and FAISS breaks Hamming ties in database order, which lowers binary mAP by up to 0.009 relative to random tie-breaking (numbers are reported as produced).
* Single-thread search (`faiss.omp_set_num_threads(1)`) so QPS is comparable across machines.
* `bpv` is the *actual* serialised-index footprint, not an arithmetic estimate; binary+re-rank
  reports the compact code size and fetches full-precision vectors for re-ranking from a
  separate store, as deployed systems do.
* Numbers are hardware-dependent — record the machine (see `results/machine.txt`) and the
  FAISS build (`python -c "import faiss; print(faiss.__version__)"`) alongside any table.
* Versions are pinned in `requirements.txt` (the set used for the paper).

## PQO-derived experiments (TKDE revision): `pqo_rqs.py`, `pqo_tables.py`

Controlled experiments that change one component of the projection--quantisation--organisation decomposition and hold the others fixed, with component-wise memory accounting.

```
# one thread for BLAS/OpenMP search timing; index builds use 8 threads internally
OMP_NUM_THREADS=1 python pqo_rqs.py --dataset quora-minilm --only rqp          # RQ-PQ: directions x threshold, 5 seeds
OMP_NUM_THREADS=1 python pqo_rqs.py --dataset quora-minilm --only flat,ivf,hnsw # RQ1-RQ4: q in {float32,int8,PQ} x I in {scan,IVF,HNSW}
OMP_NUM_THREADS=1 python pqo_rqs.py --dataset quora-minilm --only opq          # OPQ probe
OMP_NUM_THREADS=1 python pqo_rqs.py --dataset quora-minilm --only rqp2         # 2x2 completion + asymmetric-scoring control
OMP_NUM_THREADS=1 python pqo_rqs.py --dataset quora-minilm --only q10k         # PQ/OPQ on the same 10,000 queries as RQ-PQ
# same with --dataset sift (SIFT1M, hdf5 under data/)
python pqo_tables.py results/pqo/quora-minilm results/pqo/sift   # writes ../supp/pqo_*.tex and ../supp/pqo_numbers.tex
```

Outputs go to `results/pqo/<dataset>_<part>.csv` and `.json` (command, seeds, library versions, platform, timing method).
Memory columns: `nominal_code_B`, `index_B` (measured serialised FAISS size per vector), `graph_B` (HNSW index minus its storage), `params_B` (shared matrices outside the index), `rerank_B` (4D when a float32 re-rank store is read), `total_B`. No resident-set memory is measured.
Protocol notes: all indexes use L2 on unit-norm vectors (FAISS HNSW-over-PQ builds a markedly poorer graph under inner product); one shared numpy re-ranker for every method; RQ-PQ uses 10,000 queries and 5 seeds, RQ1/RQ2 use the first 2,000 queries (1,000 for mxbai) and best-of-2 timing; the saved `nq_rq12` field determines this count, superseding the generic 2,000-query timing description in the legacy mxbai JSON; ITQ is trained on a 100,000-vector subsample; HNSW is M=32, efConstruction=200; IVF has floor(4*sqrt(N)) lists; PQ has D/8 sub-quantisers of 8 bits trained on 100,000 vectors. Scan QPS is not comparable across quantisers (BLAS for float32, FAISS scalar/PQ kernels otherwise).
`pqo_numbers.tex` holds every number the paper quotes from these runs as LaTeX macros; do not edit it by hand.

## Repeated-build ceiling check (Tables S30–S32)

`PQO_BUILDS_PREREG.md` fixes the three datasets, three seeds and decision rules.
`PQO_BUILDS_CORRECTION.md` discloses the subsequent same-code repair, made after
three original SIFT builds. The original results remain in `builds_sift.json`;
only `builds_matched_*.json` enter the corrected decisions. Every HNSW product code
is verified against the scan after undoing insertion order. Result files record
per-query hits, code/codebook hashes, runner hash, library versions and machine.

```sh
# Repeat for sift, quora-minilm, quora-mxbai; data must already be downloaded.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 python pqo_builds.py --dataset sift
python pqo_builds_analyse.py          # generates five supp/pqo_builds_* artifacts
python pqo_builds_analyse.py --check  # checks all nine runs and generated outputs
python -m unittest discover -s . -p 'test_pqo_builds_analyse.py' -v
python -m unittest discover -s . -p 'test_pqo_builds.py' -v  # requires FAISS/NumPy
```

The analysis is standard-library-only. Decisions use exact hit-count arithmetic
and require all nine verified cells. Means/minima/maxima describe three builds;
paired percentile intervals use 5,000 query resamples per build, seed 0, and do
not estimate uncertainty across builds. The runs use FAISS 1.13.2 on one Apple M2;
there is no second-machine throughput result. The earlier statement that no
resident memory is measured applies to `pqo_rqs.py`, not the later packed-code study.

## Reviewer audit: query memory and HNSW departures (Tables S34–S35)

`python pqo_review_audit.py` generates analytical array sizes and decomposes H1
into separate float32 and PQ scan-minus-HNSW recall differences from the saved
nine builds. `--check` verifies the four artifacts; `make verify` includes it.
This is a post-run descriptive diagnostic, not a change to B1–B4.

Memory formulas were checked against FAISS 1.13.2:
- `faiss/impl/ProductQuantizer.cpp`: `set_derived_values`, `search`, `compute_sdc_table`.
- `faiss/IndexIVFPQ.cpp`: `initialize_IVFPQ_precomputed_table` (ordinary residual-L2 case).
- Primary source: https://github.com/facebookresearch/faiss/tree/v1.13.2/faiss

A local FAISS check confirmed centroid/SDC/IVF-cache array lengths and unchanged
serialised sizes before and after computing runtime caches. The 2,000-query
column is arithmetic for the batch table allocation, not a measured memory peak.


### Controlled graph construction × query distances

`PQO_INTERACTION_PROTOCOL.md` specifies the prospective extension before its runs; its hash and the runner hash are saved with each build. This is a new diagnostic on fixed 100,000-item subsets, not a replacement for the full-corpus H1 study. `pqo_interactions.py` crosses native float/PQ HNSW construction and query distances by copying the complete topology into the alternate query representation. It checks hierarchy equality, graph hashes and storage equality. An accept-all level-zero callback records scored candidates and is checked against uninstrumented top-ten IDs and distances for every query. Candidate coverage is an oracle diagnostic; its difference from native recall must not be presented as a free re-ranking gain.

```sh
python3 -m unittest discover -s benchmark -p 'test_pqo_interactions.py' -v  # NumPy + FAISS 1.13.2
python3 benchmark/pqo_interactions.py --dataset sift
python3 benchmark/pqo_interactions.py --dataset quora-minilm
python3 benchmark/pqo_interactions.py --dataset quora-mxbai
python3 benchmark/pqo_interactions_analyse.py  # stdlib analysis; matplotlib for figures
make verify  # recomputes all contrasts and paired query intervals, checks figure hashes
```

The runner uses one build/query thread and median native timing over three repetitions after a warm-up; tracing is excluded from timings. Results retain per-query native and candidate hits, candidate counts, example traces, serialized storage sizes and FAISS distance counters. `supp/pqo_interactions.csv` contains all 144 cells. The analysis reports every effort and build; the primary efSearch=64 contrasts are in Table S36, the full mean recall/coverage sweep in S37, construction, query costs and stored bytes in S38, and native recall/cost and coverage/distance-count curves in the supplement. Generated confidence intervals are conditional on one build and do not establish population equivalence. The scalar construction interaction is a standard factorial contrast, not a new theorem.

Source audit: [FAISS 1.13.2 HNSW.cpp](https://github.com/facebookresearch/faiss/blob/v1.13.2/faiss/impl/HNSW.cpp) calls `sel->is_member` for each scored level-zero candidate before checking result admission; the always-true callback therefore observes that set without pruning it. Upper-layer-only evaluations are not captured. [IndexHNSW.cpp](https://github.com/facebookresearch/faiss/blob/v1.13.2/faiss/IndexHNSW.cpp) obtains its query distance computer from the attached storage. Fixed topology therefore isolates the query representation from graph rebuilding, while candidate coverage separates navigation opportunity from final quantised ranking. Full-precision oracle re-scoring would require an additional float store and computation; stored bytes do not measure process or build peaks.


## Shared threshold calibration correction

The earlier random/PCA rows used a full-database mean while ITQ used its fixed
100,000-vector training-sample mean. The revised random/ITQ comparison now shares
that sample, input-space mean and mean-placement policy. It does not claim that
projected numerical thresholds stay unchanged when directions change. Legacy
results remain intact; the PCA row retains its disclosed full-database calibration.

The protocol is `PQO_CALIBRATION_PROTOCOL.md`. Reproduce the complete-corpus,
10,000-query, five-seed correction with:

```bash
python3 benchmark/pqo_calibration.py --dataset sift
python3 benchmark/pqo_calibration.py --dataset quora-minilm
python3 benchmark/pqo_calibration_analyse.py
python3 benchmark/pqo_calibration_analyse.py --check
python3 -m unittest discover -s benchmark -p 'test_pqo_calibration*.py'
```

The runner verifies the common mean against the cached ITQ mean and reproduces
seed-zero per-query legacy hits before reusing archival values. New rows cover
symmetric/asymmetric scoring and top-100 full-precision reranking. The analysis
writes the corrected main Table VI, old/new changes, paired conditional intervals,
macros and a summary CSV/JSON. This checks attribution; it does not measure a new
latency or memory operating point. `make verify` includes the new artifact check.

