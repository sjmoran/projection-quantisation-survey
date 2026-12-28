# The Bit-Trie: porting van Emde Boas / PATRICIA to compact-code ANN

*Method skeleton. The "skip list -> HNSW" play, repeated for a different classical structure.*

## One-line thesis
HNSW is a skip list ported to metric space. The skip list's job is **successor search on an ordered
universe**; the same job, on an *integer* universe, is solved more memory-efficiently by the
**van Emde Boas / x-fast / y-fast trie** family (a trie over the bits of the key, with hash express
lanes, O(log log U) successor). A quantised code *is* an integer key in a universe of size 2^b.
Port that family to compact codes and you get a drop-in, unsupervised index whose footprint is the
*compressed codes themselves* (prefix-shared), with no stored float and no dense graph edges.

## Why this is the right structure to port
- Skip list -> HNSW ported "ordered list" -> "proximity graph". But skip lists are for a *comparison*
  universe. Quantised codes are an *integer/bit* universe, where the optimal successor structures are
  the **bit-tries** (vEB, x-/y-fast), not skip lists.
- Those structures' headline trick - **express lanes via bit-prefix hashing** - is the literal echo of
  the skip-list express lanes HNSW exploited. We are porting the *next* member of the same lineage.
- It sits exactly on the lens's unclaimed co-design: the **quantisation** axis (the code) *is* the
  **organisation** axis (the trie path). One artefact serves both. HNSW pays full float for organisation.

## The mechanism (the drop-in)
Inputs: a matrix of N learned embeddings. No labels. One knob (`beam`, the `ef` analogue).

1. **Code (unsupervised, coarse-to-fine).** Rotate (ITQ/RaBitQ-style, data-driven) + sign to a b-bit
   code. Order bit-planes by variance so early bits carry the most information -> the trie's shallow
   levels are the most discriminative (this is Matryoshka ordering, reused).
2. **Index = PATRICIA/radix trie over the codes.** Documents sharing a code prefix share a path, so the
   trie *compresses the codes* (prefix sharing) and stores sparse pointers, not M dense edges/node.
3. **Search = coarse-to-fine beam descent.** Follow the query's bits down the trie; because the code is
   lossy, keep a beam of `beam` nodes and also expand the sibling subtree when the query is near a bit
   boundary (margin on the projected coordinate). y-fast-style hash shortcuts jump to the deepest
   populated prefix in O(log b) - the express lanes.
4. **Anytime for free.** Stop shallow = approximate; go deep = precise. Natural early-exit.
5. **Rerank** the leaf candidates with a slightly longer code or asymmetric (float-query vs code-doc)
   distance - the binary+rerank pattern we already measured ~lossless at 32x.

## Why it could become the default
- **Memory:** prefix-shared codes + sparse trie pointers. Plausibly *below* a compact-code graph
  (no per-node edge list). No stored float at all.
- **Simplicity:** a trie is as simple as a skip list. Same API as hnswlib, one knob, no training the
  user sees. This is the hard constraint and the trie respects it.
- **Hardware:** descent is popcount/SIMD over packed bit-planes; cache-friendly.

## The bar it MUST clear (honest baselines)
- **Norouzi multi-index hashing (MIH).** Exact Hamming search via substring tables. Reviewers will ask
  "why not MIH?" Our differentiators must carry the paper: coarse-to-fine *approximate* descent, the
  *anytime* property, *prefix compression*, and a rigorous "safe default at scale" characterisation.
- **HNSW** at matched recall@10: we must show materially lower memory at equal recall/QPS.
- **IVF-PQ / DiskANN**: the regime map says where each wins.
- If the trie does not beat MIH+HNSW on the memory-recall Pareto, it is incremental. State that plainly.

## De-risking experiment (one plot)
On the 90M BigANN harness already running (it holds HNSW and ITQ+rerank as points), add the bit-trie as
**one more index**. The green-light plot: *at matched recall@10, bit-trie memory vs HNSW memory at 90M*.
Target: ~10x less memory at recall parity. If yes, the flagship has its headline before a word is written.

## Open design questions (-> sub-beads)
- Branch-on-margin rule: expand sibling when |projected coord| < tau; how to set tau unsupervised?
- Edge/pointer compression: once codes are 1-bit, the trie pointers become the memory floor.
- Routing-bit floor: how few leading bits keep descent navigable (theory bead).
- Single code vs two resolutions (coarse routing code + finer rerank code, Matryoshka split).

## Local de-risk result (100k, d=128, b=64, clustered) -- HONEST VERDICT
The port **works**: it navigates, prunes coarse-to-fine, and the accounting is real.

| setting | candidates | recall@10 (float rerank) | recall@10 (asym, no float) |
|---|---|---|---|
| depth16 beam512 | ~6166 (6%) | **0.805** | 0.078 |
| depth16 beam128 | ~1274 (1.3%) | 0.534 | 0.065 |
| depth24 beam512 | ~2900 (2.9%) | 0.756 | 0.078 |

- **Memory: 48x less RAM than HNSW** (1.6 MB codes+ids vs 76.8 MB float+graph). The headline holds.
- **But at b=64 it is recall-limited and leans on cold float rerank** (0.805, not HNSW's ~0.95+).
- **The asymmetric, zero-float path is weak (~0.08)**: a 64-bit sign code is too coarse to *rerank*.
  Navigation prunes fine; ranking inside the candidate set needs more bits.

**Verdict:** mechanism validated, memory win real, *not yet HNSW-beating at 64 bits*. The two clear
levers are (1) **more bits** (b=128/256 via word-arrays) so the code reranks well without float, and
(2) a **two-resolution code** (coarse routing bits + finer rerank bits, Matryoshka split). Both are
exactly what the 90M run will test next. This is a green-ish light: promising, with a known path, not
a slam dunk -- which is the right state for a research bet.

## Status
- [x] Skeleton (this file)
- [x] Local prototype + correctness/memory sanity (`bittrie.py`) -- 48x RAM, recall-limited at b=64
- [ ] b=128/256 word-array codes + two-resolution rerank (the recall fix)
- [ ] Drop onto 90M BigANN Pareto (queued behind current cloud run)
- [ ] MIH + DiskANN baselines
- [ ] Regime map (bead 1ej), theory (bead ayb)
