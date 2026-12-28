#!/usr/bin/env python3
"""Why does OPQ lower recall on SIFT1M?  Hypothesis: SIFT's 128 dimensions are 4x4 spatial cells x 8
orientation bins in contiguous blocks, so PQ's contiguous 8-dimensional sub-spaces align with natural
groups, and a rotation that mixes them (OPQ, or any random rotation) breaks the alignment.
Probes (recall@10, ADC scan, 10,000 queries, 16 sub-quantisers x 8 bits = 16 B):
  PQ contiguous | PQ on a random PERMUTATION of dimensions | PQ after a random ROTATION | OPQ (100k train) |
  OPQ (500k train).  Also mean reconstruction error (distortion) of each, on 20,000 database vectors.
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np, faiss
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pqo_rqs as P

xb, xq, metric = P.load("sift")
n, d = xb.shape
gt = P.exact_gt(xb, xq, metric)
rs = np.random.RandomState(0)
sample = lambda m, seed=0: xb[np.random.RandomState(seed).choice(n, m, replace=False)]
tr100, tr500 = sample(100000), sample(500000)
ev = xb[:20000]
out = []

def run(name, fac_or_idx, train, pre=None, seeds=(0,)):
    rec, mse = [], []
    for s in seeds:
        tx, bx, qx, ex = train, xb, xq, ev
        if pre is not None:
            M = pre(s)
            tx, bx, qx, ex = (A @ M for A in (train, xb, xq, ev))
        idx = faiss.index_factory(d, fac_or_idx, faiss.METRIC_L2)
        idx.train(np.ascontiguousarray(tx, dtype=np.float32)); idx.add(np.ascontiguousarray(bx, dtype=np.float32))
        I = idx.search(np.ascontiguousarray(qx, dtype=np.float32), 10)[1]
        rec.append(P.recall(I, gt))
        R = idx.reconstruct_n(0, 20000)
        mse.append(float(((R - np.ascontiguousarray(ex, dtype=np.float32)) ** 2).sum(1).mean()))
    out.append((name, float(np.mean(rec)), float(np.std(rec)), float(np.mean(mse))))
    print(f"{name:40s} recall@10 {np.mean(rec):.3f} (sd {np.std(rec):.3f})  mean distortion {np.mean(mse):9.1f}", flush=True)

perm = lambda s: np.eye(d, dtype=np.float32)[:, np.random.RandomState(100 + s).permutation(d)]
rot = lambda s: np.linalg.qr(np.random.RandomState(200 + s).randn(d, d))[0].astype(np.float32)
run("PQ16 contiguous (100k train)", "PQ16", tr100)
run("PQ16 on permuted dimensions (3 perms)", "PQ16", tr100, perm, seeds=(0, 1, 2))
run("PQ16 after random rotation (3 rots)", "PQ16", tr100, rot, seeds=(0, 1, 2))
run("OPQ16 (100k train)", "OPQ16,PQ16", tr100)
run("OPQ16 (500k train)", "OPQ16,PQ16", tr500)
json.dump(out, open(os.path.join(HERE, "results", "pqo", "opq_sift_probe.json"), "w"), indent=1)

# ---- OPQ initialised from the IDENTITY (alternating minimisation: PQ codebooks / Procrustes rotation) ----
def opq_identity_init(train, iters=8):
    R = np.eye(d, dtype=np.float32)
    for it in range(iters):
        Y = np.ascontiguousarray(train @ R, dtype=np.float32)
        pq = faiss.ProductQuantizer(d, 16, 8); pq.train(Y)
        Yh = pq.decode(pq.compute_codes(Y))
        U, _, Vt = np.linalg.svd(train.T @ Yh)          # argmin_R ||train R - Yh||_F over orthogonal R
        R = (U @ Vt).astype(np.float32)
    return R

R0 = opq_identity_init(tr100)
Y = np.ascontiguousarray(tr100 @ R0, dtype=np.float32)
pq = faiss.ProductQuantizer(d, 16, 8); pq.train(Y)
bx = np.ascontiguousarray(xb @ R0, dtype=np.float32)
idx = faiss.IndexPQ(d, 16, 8, faiss.METRIC_L2); idx.pq = pq; idx.is_trained = True; idx.add(bx)
I = idx.search(np.ascontiguousarray(xq @ R0, dtype=np.float32), 10)[1]
rec = P.recall(I, gt)
mse = float(((pq.decode(pq.compute_codes(np.ascontiguousarray(ev @ R0, dtype=np.float32))) - (ev @ R0)) ** 2).sum(1).mean())
dev = float(np.linalg.norm(R0 - np.eye(d)) / np.sqrt(d))
print(f"{'OPQ16 initialised at identity (100k)':40s} recall@10 {rec:.3f}  mean distortion {mse:9.1f}  ||R-I||_F/sqrt(d) {dev:.2f}", flush=True)
out.append(("OPQ16 initialised at identity (100k)", rec, 0.0, mse))
json.dump(out, open(os.path.join(HERE, "results", "pqo", "opq_sift_probe.json"), "w"), indent=1)
