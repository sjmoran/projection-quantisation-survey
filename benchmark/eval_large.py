#!/usr/bin/env python3
"""Chunked embedding-compression eval for large corpora (8.8M docs): top-k retrieval per
method without materialising the full score matrix. nDCG@10 against graded qrels."""
import json, os, sys, numpy as np

def load(tag, name):
    suf = f"_{tag}" if tag else ""
    z = np.load(f"data/beir_{name}{suf}.npz", allow_pickle=True)
    qr = json.load(open(f"data/beir_{name}{suf}_qrels.json"))
    return z["demb"].astype(np.float32), z["qemb"].astype(np.float32), z["cids"], z["qids"], qr

def topk_chunked(qemb, dmat, k=100, chunk=1_000_000):
    """top-k doc indices per query, scores = qemb @ dmat.T, computed in doc chunks."""
    nq, nd = qemb.shape[0], dmat.shape[0]
    best_s = np.full((nq, k), -1e30, np.float32); best_i = np.zeros((nq, k), np.int64)
    for s in range(0, nd, chunk):
        e = min(s + chunk, nd); sc = qemb @ dmat[s:e].T          # (nq, chunk)
        cat_s = np.concatenate([best_s, sc], 1)
        cat_i = np.concatenate([best_i, np.broadcast_to(np.arange(s, e), (nq, e - s))], 1)
        part = np.argpartition(-cat_s, k - 1, axis=1)[:, :k]
        best_s = np.take_along_axis(cat_s, part, 1); best_i = np.take_along_axis(cat_i, part, 1)
    order = np.argsort(-best_s, 1)
    return np.take_along_axis(best_i, order, 1)

def ndcg(topI, qids, cids, qrels, k=10):
    disc = 1.0 / np.log2(np.arange(2, k + 2)); cids = [str(c) for c in cids]; out = []
    for i, q in enumerate(qids):
        rel = qrels.get(str(q), {})
        if not rel: continue
        g = np.array([rel.get(cids[j], 0) for j in topI[i][:k]], float)
        dcg = np.sum((2 ** g - 1) * disc[:len(g)])
        ideal = np.sort(np.array(list(rel.values()), float))[::-1][:k]
        idcg = np.sum((2 ** ideal - 1) * disc[:len(ideal)])
        out.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(out))

def main():
    name = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else ""
    demb, qemb, cids, qids, qr = load(tag, name); D = demb.shape[1]
    print(f"[{name}/{tag}] docs={demb.shape}, queries={qemb.shape[0]}", flush=True)
    rows = []
    def add(m, dmat, bpv, rerank=False):
        topI = topk_chunked(qemb, dmat, 100)
        if rerank:                                            # exact float over top-100 binary cands
            for i in range(len(qids)):
                c = topI[i]; d = qemb[i] @ demb[c].T; topI[i] = c[np.argsort(-d)]
        n = ndcg(topI, qids, cids, qr); rows.append((m, bpv, round(n, 4)))
        print(f"  {m:16s}{bpv:6.0f}B  nDCG@10={n:.4f}", flush=True)
    base = ndcg(topk_chunked(qemb, demb, 10), qids, cids, qr)
    rows.append(("float32", 4 * D, round(base, 4))); print(f"  float32 base nDCG={base:.4f}", flush=True)
    sc = np.abs(demb).max(0, keepdims=True) / 127 + 1e-9
    add("int8", np.round(demb / sc) * sc, D)
    add("binary", np.sign(demb), D / 8)
    add("binary+rerank", np.sign(demb), D / 8, rerank=True)
    R = np.linalg.qr(np.random.RandomState(0).randn(D, D))[0].astype(np.float32)
    # rabitq: rotate both; doc sign, float query (approx via rotated)
    rq = (qemb @ R).astype(np.float32)
    topI = topk_chunked(rq, np.sign(demb @ R).astype(np.float32), 100)
    rows.append(("rabitq", D / 8, round(ndcg(topI, qids, cids, qr), 4)))
    print(f"  {'rabitq':16s}{D/8:6.0f}B  nDCG@10={rows[-1][2]:.4f}", flush=True)
    os.makedirs("results", exist_ok=True)
    suf = f"_{tag}" if tag else ""
    with open(f"results/msmarco{suf}.csv", "w") as f:
        f.write("method,bytes,ndcg10\n"); [f.write(f"{m},{b:.0f},{n}\n") for m, b, n in rows]
    print("EVAL_LARGE_DONE", name, tag, flush=True)

if __name__ == "__main__": main()
