#!/usr/bin/env python3
"""
Embedding-compression benchmark on BEIR (numpy-only; needs the .npz from embed_beir.py).

Two questions the survey's resurgence section raises, here measured rather than cited:

  (A) How much retrieval quality (nDCG@10) is lost by compressing a real sentence-embedding?
      Schemes: full float32, int8 scalar, 1-bit binary, binary + full-precision re-rank, and a
      RaBitQ-style rotated 1-bit code (averaged over several random rotations).  -> table A.

  (B) At a matched byte budget, is it better to spend the bytes on DIMENSIONS (the projection
      axis: PCA reduction, or Matryoshka prefix-truncation) or on BITS (the quantisation axis)?
      -> table B.  Reduced vectors are L2-re-normalised before scoring.

Reported numbers are the mean over the supplied datasets; the spread shown ($\\pm$) is the
standard deviation ACROSS datasets, i.e. how stable the compression behaviour is across corpora.

Usage:  python run_embedding_quant.py scifact nfcorpus arguana fiqa --tag mxbai
Output: results/embedding_quant[_<tag>].csv, embedding_quant[_<tag>]_table.tex,
        embedding_axis[_<tag>]_table.tex
"""
import argparse
import csv
import json
import os

import numpy as np


def load(name, tag, data_dir="data"):
    suffix = f"_{tag}" if tag else ""
    z = np.load(os.path.join(data_dir, f"beir_{name}{suffix}.npz"), allow_pickle=True)
    qrels = json.load(open(os.path.join(data_dir, f"beir_{name}{suffix}_qrels.json")))
    return z["demb"], z["qemb"], z["cids"], z["qids"], qrels


SELF_MATCH = set()  # datasets whose queries are corpus documents; set in main()


def ndcg_at_k(scores, qids, cids, qrels, k=10):
    """Mean nDCG@k. On ArguAna each query is itself a corpus document, so, as in BEIR's
    ignore_identical_ids, the query's own document is excluded. Elsewhere (FiQA) query and
    document ids share a numeric range without being the same item, so nothing is excluded."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    pos = {str(c): j for j, c in enumerate(cids)} if id(cids) in SELF_MATCH else {}
    out = []
    for i, q in enumerate(qids):
        rel = qrels.get(str(q), {})
        if not rel:
            continue
        row = scores[i]
        if str(q) in pos:
            row = row.copy(); row[pos[str(q)]] = -np.inf
        top = np.argpartition(-row, min(k, row.shape[0] - 1))[:k]
        top = top[np.argsort(-row[top])]
        gains = np.array([rel.get(str(cids[j]), 0) for j in top], dtype=float)
        dcg = np.sum((2 ** gains - 1) * disc[:len(gains)])
        ideal = np.sort(np.array(list(rel.values()), dtype=float))[::-1][:k]
        idcg = np.sum((2 ** ideal - 1) * disc[:len(ideal)])
        out.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(out))


def scores_full(q, d):
    return q @ d.T


def quantise_int8(d):
    scale = np.abs(d).max(0, keepdims=True) / 127.0 + 1e-9
    return np.round(d / scale) * scale                      # per-dim symmetric, dequantised


def rabitq_codes(d, q, seed=0):
    D = d.shape[1]
    R = np.linalg.qr(np.random.RandomState(seed).randn(D, D))[0].astype(np.float32)
    return np.sign(d @ R), q @ R                            # rotated 1-bit doc, rotated float query


def schemeA(name, demb, qemb, cids, qids, qrels, rows, seeds):
    D = demb.shape[1]
    base = ndcg_at_k(scores_full(qemb, demb), qids, cids, qrels)
    rows.append((name, "float32", 4 * D, base, 1.0))
    n8 = ndcg_at_k(scores_full(qemb, quantise_int8(demb)), qids, cids, qrels)
    rows.append((name, "int8", D, n8, n8 / base))
    bq, bd = np.sign(qemb), np.sign(demb)
    nb = ndcg_at_k(bq @ bd.T, qids, cids, qrels)
    rows.append((name, "binary", D / 8, nb, nb / base))
    # binary candidate generation (top-100 by Hamming) then float re-rank
    cand = np.argsort(-(bq @ bd.T), axis=1)[:, :100]
    rr = np.full((len(qids), demb.shape[0]), -1e9, dtype=np.float32)
    for i in range(len(qids)):
        rr[i, cand[i]] = qemb[i] @ demb[cand[i]].T
    nbr = ndcg_at_k(rr, qids, cids, qrels)
    rows.append((name, "binary+rerank", D / 8, nbr, nbr / base))
    # RaBitQ averaged over several random rotations (its only stochastic ingredient)
    nrs = []
    for s in seeds:
        rbd, rq = rabitq_codes(demb, qemb, seed=s)
        nrs.append(ndcg_at_k(rq @ rbd.T, qids, cids, qrels))
    nr = float(np.mean(nrs))
    rows.append((name, "RaBitQ (1-bit)", D / 8, nr, nr / base))
    return base


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def pca_reduce(d, q, dim):
    mean = d.mean(0)
    dc = d - mean
    _, V = np.linalg.eigh(dc.T @ dc)
    W = V[:, ::-1][:, :dim]
    return dc @ W, (q - mean) @ W


def schemeB(name, demb, qemb, cids, qids, qrels, base, rows):
    D = demb.shape[1]
    for bits in (4, 2, 1):
        budget = D * bits / 8.0                              # bytes/vector at this budget
        dim = max(1, int(round(budget / 4)))                # float dims fitting the same budget
        # projection axis: PCA reduction and Matryoshka/prefix truncation, each to `dim` float dims
        dp, qp = pca_reduce(demb, qemb, dim)
        # reduced vectors are re-normalised to unit L2 before scoring (truncation and PCA both change the norm)
        n_pca = ndcg_at_k(scores_full(l2n(qp), l2n(dp)), qids, cids, qrels)
        n_tr = ndcg_at_k(scores_full(l2n(qemb[:, :dim]), l2n(demb[:, :dim])), qids, cids, qrels)
        # quantisation axis: full-dim at `bits` bits (asymmetric: float query, quantised doc)
        if bits == 1:                                        # sign code (+-1 per coordinate) scored against the real-valued query
            n_q = ndcg_at_k(qemb @ np.sign(demb).T, qids, cids, qrels)
        else:
            lv = 2 ** bits
            lo, hi = demb.min(0, keepdims=True), demb.max(0, keepdims=True)
            sc = (hi - lo) / (lv - 1) + 1e-9
            dq = np.round((demb - lo) / sc) * sc + lo            # min-max uniform, 2^bits levels
            n_q = ndcg_at_k(qemb @ dq.T, qids, cids, qrels)
        rows.append((name, bits, int(round(budget)), dim, n_pca, n_tr, n_q))


def ms(vals):
    """mean, std across datasets."""
    a = np.array(vals, dtype=float)
    return float(a.mean()), float(a.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--tag", default="", help="embedder tag matching embed_beir.py --tag")
    ap.add_argument("--seeds", type=int, default=5, help="random rotations for the RaBitQ estimate")
    a = ap.parse_args()
    seeds = list(range(a.seeds))
    suffix = f"_{a.tag}" if a.tag else ""
    os.makedirs("results", exist_ok=True)

    A, B = [], []
    for name in a.datasets:
        demb, qemb, cids, qids, qrels = load(name, a.tag)
        if name == "arguana":
            SELF_MATCH.add(id(cids))
        print(f"[{name}] docs={demb.shape}, queries={qemb.shape[0]}")
        base = schemeA(name, demb, qemb, cids, qids, qrels, A, seeds)
        schemeB(name, demb, qemb, cids, qids, qrels, base, B)

    with open(f"results/embedding_quant{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "scheme", "bytes", "ndcg10", "retained"])
        for r in A:
            w.writerow(r)

    # ---- table A: compression quality, mean +/- std across datasets ----
    schemes = ["float32", "int8", "binary", "binary+rerank", "RaBitQ (1-bit)"]
    agg = {s: [] for s in schemes}
    for name, sch, b, n, ret in A:
        agg[sch].append((b, n, ret))
    print("\n=== (A) compression quality (nDCG@10, mean +/- std over datasets) ===")
    lines = [f"% Auto-generated by run_embedding_quant.py (tag={a.tag or 'minilm'}, "
             f"{len(a.datasets)} BEIR corpora, nDCG@10).",
             "\\begin{tabular}{@{}l r c r@{}}", "\\toprule",
             "\\textbf{Scheme} & \\textbf{Bytes/vec} & \\textbf{nDCG@10} & \\textbf{\\% of float} \\\\",
             "\\midrule"]
    # nDCG@10 is the mean over corpora (its absolute level varies by corpus, which is
    # uninteresting); the error bar lives on "% of float", the compression-loss metric,
    # which is stable across corpora and is what the claim is about.
    for s in schemes:
        b = agg[s][0][0]
        nm, _ = ms([x[1] for x in agg[s]])
        rm, rs = ms([x[2] for x in agg[s]])
        lines.append(f"{s} & {b:.0f} & {nm:.3f} & ${rm * 100:.0f} \\pm {rs * 100:.0f}$\\% \\\\")
        print(f"  {s:16s}{b:8.0f}{nm:9.3f}{rm * 100:7.0f}% +/-{rs * 100:.0f}")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(f"results/embedding_quant{suffix}_table.tex", "w").write("\n".join(lines) + "\n")

    # ---- table B: projection vs quantisation at matched bytes, mean +/- std ----
    budgets = {}
    for name, bits, b, dim, n_pca, n_tr, n_q in B:
        budgets.setdefault(b, {"pca": [], "tr": [], "q": []})
        budgets[b]["pca"].append(n_pca)
        budgets[b]["tr"].append(n_tr)
        budgets[b]["q"].append(n_q)
    print("\n=== (B) projection vs quantisation at matched bytes ===")
    bl = [f"% Auto-generated (tag={a.tag or 'minilm'}): projection (PCA / Matryoshka truncation) vs "
          f"quantisation at matched bytes, mean +/- std over {len(a.datasets)} corpora.",
          "\\begin{tabular}{@{}l c c c@{}}", "\\toprule",
          "\\textbf{Budget} & \\textbf{PCA} & \\textbf{truncate} & \\textbf{quantise} \\\\", "\\midrule"]
    for b in sorted(budgets, reverse=True):
        pm, ps = ms(budgets[b]["pca"]); tm, ts = ms(budgets[b]["tr"]); qm, qs = ms(budgets[b]["q"])
        bl.append(f"${b}$ bytes & ${pm:.3f} \\pm {ps:.3f}$ & ${tm:.3f} \\pm {ts:.3f}$ & "
                  f"${qm:.3f} \\pm {qs:.3f}$ \\\\")
        print(f"  {b:5d}B  PCA {pm:.3f}  trunc {tm:.3f}  quant {qm:.3f}")
    bl += ["\\bottomrule", "\\end{tabular}"]
    open(f"results/embedding_axis{suffix}_table.tex", "w").write("\n".join(bl) + "\n")
    print(f"\nwrote results/embedding_quant{suffix}_table.tex and embedding_axis{suffix}_table.tex")


if __name__ == "__main__":
    main()
