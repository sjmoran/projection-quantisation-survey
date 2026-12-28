#!/usr/bin/env python3
"""
PQO-derived controlled experiments with component-wise memory accounting.

Each experiment varies ONE component of the projection--quantisation--organisation
decomposition and holds the others fixed:

  RQ-P  (change P; Q = 1-bit sign, O = exhaustive Hamming scan)
        random hyperplanes uncentred / centred, PCA directions, ITQ rotation; 5 seeds.
  RQ1   (change Q; P = identity, O = exhaustive scan)
        float32, int8 scalar, product quantiser, ITQ binary; with and without re-ranking.
  RQ2   (change O; Q fixed to float32, int8 or PQ)
        exhaustive scan vs inverted file vs HNSW graph over the SAME stored representation.

Memory is reported per vector and per component, and each notion is named:
  nominal_code_B  bytes of one code (the "bit budget" that is usually quoted)
  index_B         MEASURED serialised size of the FAISS index, per vector (codes + ids +
                  inverted-list structure + graph edges + codebooks + centroids)
  params_B        shared matrices held outside the FAISS index (projection, mean), per vector
  rerank_B        full-precision vectors that re-ranking reads (4*D), 0 when none is used
  graph_B         HNSW only: serialised size of the index minus its storage payload
  total_B         index_B + params_B + rerank_B
No process RSS is measured; "serialised size" is the on-disk size of the index file.

All re-ranking uses one implementation (`rerank`) so that no method is advantaged by a
faster re-ranker. Timing: one thread, whole query batch, wall-clock, best of 3 (RQ-P) or best of REPS2 (RQ1/RQ2), index
search plus re-ranking (embedding is precomputed and excluded).

Usage:
    OMP_NUM_THREADS=1 python pqo_rqs.py --dataset quora-minilm
    OMP_NUM_THREADS=1 python pqo_rqs.py --dataset sift
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import platform
import sys
import time

import numpy as np
import faiss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_benchmark as rb  # noqa: E402  (train_itq, load_dataset)

K = 10
NQ = 10000
NQ2 = 2000      # queries for RQ1/RQ2 (slow scan baselines make 10k x 3 reps impractical)
REPS2 = 2       # timed repetitions for RQ1/RQ2 (best of REPS2); --reps2 overrides
BUILD_THREADS = 8
SEEDS = (0, 1, 2, 3, 4)


# ----------------------------------------------------------------------------- data
def load(name):
    if name.startswith("quora"):
        f = {"quora-minilm": "beir_quora.npz", "quora-mxbai": "beir_quora_mxbai.npz"}[name]
        z = np.load(os.path.join(HERE, "data", f))
        xb = np.ascontiguousarray(z["demb"], dtype=np.float32)
        xq = np.ascontiguousarray(z["qemb"][:NQ], dtype=np.float32)
        faiss.normalize_L2(xb)
        faiss.normalize_L2(xq)
        return xb, xq, "angular"
    if name == "sift":
        xb, xq, _, metric = rb.load_dataset("sift-128-euclidean", os.path.join(HERE, "data"))
        return (np.ascontiguousarray(xb, dtype=np.float32),
                np.ascontiguousarray(xq[:NQ], dtype=np.float32), metric)
    raise SystemExit(f"unknown dataset {name}")


def fmetric(metric):
    # Unit-norm vectors rank identically under L2 and inner product. We index with L2 for every
    # method: FAISS's HNSW-over-PQ builds a markedly poorer graph under METRIC_INNER_PRODUCT
    # (recall@10 0.46 vs 0.80 at efSearch=256 on 30k MiniLM vectors, diagnosed 2026-10), which would
    # confound the organisation comparison with an implementation artefact.
    return faiss.METRIC_L2


def exact_gt(xb, xq, metric, k=K):
    faiss.omp_set_num_threads(BUILD_THREADS)
    idx = faiss.IndexFlatL2(xb.shape[1])
    idx.add(xb)
    return idx.search(xq, k)[1]


def recall(I, gt, k=K):
    hit = 0
    for a, b in zip(I[:, :k], gt[:, :k]):
        hit += len(set(a.tolist()) & set(b.tolist()))
    return hit / (gt.shape[0] * k)


# --------------------------------------------------------------------------- re-rank
def rerank(Icand, xb, xq, metric, k=K, chunk=250):
    """Re-score candidates against the full-precision vectors; one implementation for all methods."""
    out = np.full((xq.shape[0], k), -1, dtype=np.int64)
    for s in range(0, xq.shape[0], chunk):
        C = Icand[s:s + chunk]
        safe = np.where(C >= 0, C, 0)
        V = xb[safe]                                   # (c, cand, d)
        q = xq[s:s + chunk]
        if metric == "angular":
            sc = -np.einsum("cnd,cd->cn", V, q)
        else:
            sc = ((V - q[:, None, :]) ** 2).sum(-1)
        sc = np.where(C >= 0, sc, np.inf)
        order = np.argsort(sc, axis=1)[:, :k]
        out[s:s + chunk] = np.take_along_axis(C, order, axis=1)
    return out


def timed(fn, reps=3, nq=None):
    faiss.omp_set_num_threads(1)
    best, res = float("inf"), None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        best = min(best, time.perf_counter() - t0)
    return res, (nq or NQ) / best


# -------------------------------------------------------------------------- memory
def ser(index, binary=False):
    f = faiss.serialize_index_binary if binary else faiss.serialize_index
    return len(f(index))


class Rows:
    def __init__(self, n, d):
        self.n, self.d, self.rows = n, d, []

    def add(self, rq, P, Q, O, param, I, qps, gt, nominal, index_B, params_B=0.0,
            rerank=False, graph_B=0.0, seed="", extra=""):
        rer = 4.0 * self.d if rerank else 0.0
        r = dict(rq=rq, P=P, Q=Q, O=O, param=param, seed=seed, recall=recall(I, gt), qps=qps,
                 nominal_code_B=nominal, index_B=index_B, params_B=params_B, graph_B=graph_B,
                 rerank_B=rer, total_B=index_B + params_B + rer, note=extra)
        self.rows.append(r)
        print(f"  {rq:5s} {P:>12s} {Q:>9s} {O:>9s} {param:>22s}  R@10={r['recall']:.4f} "
              f"QPS={qps:8.0f} code={nominal:7.1f} idx={index_B:7.1f} tot={r['total_B']:8.1f}", flush=True)


# ------------------------------------------------------------------------------ RQ-P
def binary_codes(x, P, mean):
    z = (x - mean) if mean is not None else x
    return np.ascontiguousarray(np.packbits(z @ P > 0, axis=1))


def run_rqp(R, xb, xq, gt, metric, nbits):
    d, n = xb.shape[1], xb.shape[0]
    mean = xb.mean(0).astype(np.float32)
    Xc = xb - mean
    _, vecs = np.linalg.eigh(Xc.T @ Xc)
    Wpca = vecs[:, ::-1][:, :nbits].astype(np.float32)
    variants = []
    for s in SEEDS:
        G = np.random.RandomState(s).randn(d, nbits).astype(np.float32)
        variants.append(("LSH-uncentred", G, None, s))
        variants.append(("LSH-centred", G, mean, s))
    variants.append(("PCA-sign", Wpca, mean, 0))
    sub = sample(xb, 100000)          # ITQ is trained on a 100k subsample (single-thread BLAS budget)
    for s in SEEDS:
        mu_s, W = rb.train_itq(sub, nbits, seed=s)
        variants.append(("ITQ", W, mu_s, s))
    for name, P, mu, s in variants:
        idx = faiss.IndexBinaryFlat(nbits)
        idx.add(binary_codes(xb, P, mu))
        cq = binary_codes(xq, P, mu)
        params_B = 4.0 * (P.size + (mean.size if mu is not None else 0)) / n
        ib = ser(idx, binary=True) / n
        for cand in (0, 100):
            if cand == 0:
                (_, I), qps = timed(lambda: idx.search(cq, K))
            else:
                (I), qps = timed(lambda: rerank(idx.search(cq, cand)[1], xb, xq, metric))
            R.add("RQ-P", name, "1-bit", "scan", "hamming" if cand == 0 else f"rerank{cand}", I, qps,
                  gt, nbits / 8, ib, params_B, rerank=cand > 0, seed=s)


# ------------------------------------------------------------------------ RQ1 and RQ2
def sample(xb, m=100000, seed=0):
    r = np.random.RandomState(seed)
    return xb[r.choice(xb.shape[0], min(m, xb.shape[0]), replace=False)]


def run_flat_family(R, xb, xq, gt, metric, pq_m):
    d, n = xb.shape[1], xb.shape[0]
    fm = fmetric(metric)
    faiss.omp_set_num_threads(BUILD_THREADS)
    flats = {}
    f = faiss.IndexFlatL2(d)
    f.add(xb)
    flats["float32"] = (f, 4.0 * d)
    sq = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, fm)
    sq.train(xb[:200000]); sq.add(xb)
    flats["sq8"] = (sq, float(d))
    pq = faiss.IndexPQ(d, pq_m, 8, fm)
    pq.train(sample(xb)); pq.add(xb)
    flats["pq"] = (pq, float(pq_m))
    for q, (idx, nominal) in flats.items():
        ib = ser(idx) / n
        (_, I), qps = timed(lambda: idx.search(xq, K), reps=REPS2, nq=NQ2)
        R.add("RQ1/2", "identity", q, "scan", "-", I, qps, gt, nominal, ib)
        if q != "float32":
            (I), qps = timed(lambda: rerank(idx.search(xq, 100)[1], xb, xq, metric), reps=REPS2, nq=NQ2)
            R.add("RQ1/2", "identity", q, "scan", "rerank100", I, qps, gt, nominal, ib, rerank=True)
    return flats


def run_ivf_family(R, xb, xq, gt, metric, pq_m, nprobes=(1, 4, 16, 64, 128)):
    d, n = xb.shape[1], xb.shape[0]
    fm = fmetric(metric)
    nlist = int(4 * np.sqrt(n))
    faiss.omp_set_num_threads(BUILD_THREADS)
    mk = lambda: faiss.IndexFlatL2(d)
    builds = {
        "float32": (lambda: faiss.IndexIVFFlat(mk(), d, nlist, fm), 4.0 * d),
        "sq8": (lambda: faiss.IndexIVFScalarQuantizer(mk(), d, nlist, faiss.ScalarQuantizer.QT_8bit, fm), float(d)),
        "pq": (lambda: faiss.IndexIVFPQ(mk(), d, nlist, pq_m, 8, fm), float(pq_m)),
    }
    for q, (factory, nominal) in builds.items():
        idx = factory()
        idx.train(sample(xb, 200000)); idx.add(xb)
        ib = ser(idx) / n
        for npb in nprobes:
            idx.nprobe = npb
            (_, I), qps = timed(lambda: idx.search(xq, K), reps=REPS2, nq=NQ2)
            R.add("RQ1/2", "identity", q, "ivf", f"nprobe={npb}", I, qps, gt, nominal, ib,
                  extra=f"nlist={nlist}")
            if q != "float32":
                (I), qps = timed(lambda: rerank(idx.search(xq, 100)[1], xb, xq, metric), reps=REPS2, nq=NQ2)
                R.add("RQ1/2", "identity", q, "ivf", f"nprobe={npb},rerank100", I, qps, gt, nominal, ib,
                      rerank=True, extra=f"nlist={nlist}")


def run_hnsw_family(R, xb, xq, gt, metric, pq_m, M=32, efc=200, efs=(16, 32, 64, 128, 256, 512)):
    d, n = xb.shape[1], xb.shape[0]
    fm = fmetric(metric)
    builds = {
        "float32": (lambda: faiss.IndexHNSWFlat(d, M, fm), 4.0 * d),
        "sq8": (lambda: faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, M, fm), float(d)),
        "pq": (lambda: faiss.IndexHNSWPQ(d, pq_m, M, 8, fm), float(pq_m)),
    }
    for q, (factory, nominal) in builds.items():
        faiss.omp_set_num_threads(BUILD_THREADS)
        t0 = time.perf_counter()
        idx = factory()
        idx.hnsw.efConstruction = efc
        if q != "float32":
            idx.train(sample(xb))
        idx.add(xb)
        print(f"  [build] HNSW-{q}: {time.perf_counter() - t0:.0f}s", flush=True)
        ib = ser(idx) / n
        gb = (ser(idx) - ser(idx.storage)) / n
        for ef in efs:
            idx.hnsw.efSearch = ef
            (_, I), qps = timed(lambda: idx.search(xq, K), reps=REPS2, nq=NQ2)
            R.add("RQ1/2", "identity", q, "hnsw", f"efSearch={ef}", I, qps, gt, nominal, ib,
                  graph_B=gb, extra=f"M={M},efC={efc}")
            if q != "float32" and ef >= 100:
                idx.hnsw.efSearch = ef
                (I), qps = timed(lambda: rerank(idx.search(xq, 100)[1], xb, xq, metric), reps=REPS2, nq=NQ2)
                R.add("RQ1/2", "identity", q, "hnsw", f"efSearch={ef},rerank100", I, qps, gt,
                      nominal, ib, rerank=True, graph_B=gb, extra=f"M={M},efC={efc}")


def run_opq(R, xb, xq, gt, metric, pq_m):
    """P x Q probe: a learned rotation (OPQ) in front of the same product quantiser, exhaustive scan."""
    d, n = xb.shape[1], xb.shape[0]
    faiss.omp_set_num_threads(BUILD_THREADS)
    idx = faiss.index_factory(d, f"OPQ{pq_m},PQ{pq_m}", faiss.METRIC_L2)
    idx.train(sample(xb))
    idx.add(xb)
    ib = ser(idx) / n          # includes the rotation matrix (serialised with the pre-transform)
    (_, I), qps = timed(lambda: idx.search(xq, K), reps=REPS2, nq=NQ2)
    R.add("RQ1/2", "opq", "pq", "scan", "-", I, qps, gt, float(pq_m), ib)
    (I), qps = timed(lambda: rerank(idx.search(xq, 100)[1], xb, xq, metric), reps=REPS2, nq=NQ2)
    R.add("RQ1/2", "opq", "pq", "scan", "rerank100", I, qps, gt, float(pq_m), ib, rerank=True)


def run_rqp2(R, xb, xq, gt, metric, nbits):
    """2x2 completion of RQ-PQ (directions x threshold) and an asymmetric-scoring control.

    PCA-zero / ITQ-zero apply the learned directions with the threshold at zero (no centring).
    *-asym keep database codes at one sign bit but score a real-valued (centred, projected) query
    against the +-1 codes, as RaBitQ-style estimators do, so the query side is not quantised.
    """
    d, n = xb.shape[1], xb.shape[0]
    mean = xb.mean(0).astype(np.float32)
    Xc = xb - mean
    _, vecs = np.linalg.eigh(Xc.T @ Xc)
    Wpca = vecs[:, ::-1][:, :nbits].astype(np.float32)
    sub = sample(xb, 100000)
    variants = [("PCA-zero", Wpca, None, 0, False)]
    for s in SEEDS:
        mu_s, W = rb.train_itq(sub, nbits, seed=s)
        variants.append(("ITQ-zero", W, None, s, False))
        variants.append(("ITQ-asym", W, mu_s, s, True))
        G = np.random.RandomState(s).randn(d, nbits).astype(np.float32)
        variants.append(("LSH-centred-asym", G, mean, s, True))
    for name, P, mu, s, asym in variants:
        params_B = 4.0 * (P.size + (mean.size if mu is not None else 0)) / n
        if not asym:
            idx = faiss.IndexBinaryFlat(nbits)
            idx.add(binary_codes(xb, P, mu))
            cq = binary_codes(xq, P, mu)
            ib = ser(idx, binary=True) / n
            faiss.omp_set_num_threads(1)
            for cand in (0, 100):
                if cand == 0:
                    I = idx.search(cq, K)[1]
                else:
                    I = rerank(idx.search(cq, cand)[1], xb, xq, metric)
                R.add("RQ-P", name, "1-bit", "scan", "hamming" if cand == 0 else f"rerank{cand}", I, 0.0,
                      gt, nbits / 8, ib, params_B, rerank=cand > 0, seed=s)
        else:
            B = np.where((((xb - mu) if mu is not None else xb) @ P) > 0, 1.0, -1.0).astype(np.float32)
            zq = (((xq - mu) if mu is not None else xq) @ P).astype(np.float32)
            idx = faiss.IndexFlatIP(nbits)
            idx.add(B)
            ib = nbits / 8.0
            for cand in (0, 100):
                k = K if cand == 0 else cand
                I = idx.search(zq, k)[1]
                if cand:
                    I = rerank(I, xb, xq, metric)
                R.add("RQ-P", name, "1-bit", "scan", "hamming" if cand == 0 else f"rerank{cand}", I, 0.0,
                      gt, nbits / 8, ib, params_B, rerank=cand > 0, seed=s,
                      extra="query real-valued, database 1 bit")
            del B, idx


def run_q10k(R, xb, xq, gt, metric, pq_m):
    """PQ and OPQ scans scored on the full 10,000 queries so they share a query set with RQ-PQ."""
    d, n = xb.shape[1], xb.shape[0]
    faiss.omp_set_num_threads(BUILD_THREADS)
    for name, fac, P in (("pq", f"PQ{pq_m}", "identity"), ("pq", f"OPQ{pq_m},PQ{pq_m}", "opq")):
        idx = faiss.index_factory(d, fac, faiss.METRIC_L2)
        idx.train(sample(xb)); idx.add(xb)
        ib = ser(idx) / n
        for cand in (0, 100):
            I = idx.search(xq, K if cand == 0 else cand)[1]
            if cand:
                I = rerank(I, xb, xq, metric)
            R.add("RQ1-10k", P, name, "scan", "adc" if cand == 0 else f"rerank{cand}", I, 0.0, gt,
                  float(pq_m), ib, rerank=cand > 0)


def perq(I, gt, k=K):
    """Per-query recall@k (fraction of the exact top-k recovered), for paired bootstrap over queries."""
    return np.array([len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(I[:, :k], gt[:, :k])])


def run_boot(R, xb, xq, gt, metric, pq_m, nbits, out_path):
    """Per-query recall for the comparisons that carry the paper's claims, saved for paired bootstrap CIs.
    10,000 queries: PQ/OPQ (ADC), ITQ and centred-LSH (seed 0) scored symmetrically and asymmetrically.
    First 2,000 queries: float32 vs PQ under IVF and HNSW at low/high effort (RQ4 matched-effort losses)."""
    d, n = xb.shape[1], xb.shape[0]
    res = {}
    faiss.omp_set_num_threads(BUILD_THREADS)
    sub = sample(xb, 100000)
    mean = xb.mean(0).astype(np.float32)
    mu0, W0 = rb.train_itq(sub, nbits, seed=0)
    G = np.random.RandomState(0).randn(d, nbits).astype(np.float32)
    for name, P, mu in (("itq", W0, mu0), ("lshc", G, mean)):
        idx = faiss.IndexBinaryFlat(nbits); idx.add(binary_codes(xb, P, mu))
        res[f"{name}_sym"] = perq(idx.search(binary_codes(xq, P, mu), K)[1], gt)
        B = np.where(((xb - mu) @ P) > 0, 1.0, -1.0).astype(np.float32)
        zq = ((xq - mu) @ P).astype(np.float32)
        a = faiss.IndexFlatIP(nbits); a.add(B)
        res[f"{name}_asym"] = perq(a.search(zq, K)[1], gt)
        del B, a
    for name, fac in (("pq", f"PQ{pq_m}"), ("opq", f"OPQ{pq_m},PQ{pq_m}")):
        idx = faiss.index_factory(d, fac, faiss.METRIC_L2)
        idx.train(sample(xb)); idx.add(xb)
        res[f"{name}_adc"] = perq(idx.search(xq, K)[1], gt)
    # RQ4: matched effort on the first NQ2 queries
    q2, g2 = xq[:NQ2], gt[:NQ2]
    fm = faiss.METRIC_L2
    nlist = int(4 * np.sqrt(n))
    mk = lambda: faiss.IndexFlatL2(d)
    for tag, idx in (("ivf_float", faiss.IndexIVFFlat(mk(), d, nlist, fm)), ("ivf_pq", faiss.IndexIVFPQ(mk(), d, nlist, pq_m, 8, fm))):
        idx.train(sample(xb, 200000)); idx.add(xb)
        for npb in (1, 16, 128):
            idx.nprobe = npb
            res[f"{tag}_np{npb}"] = perq(idx.search(q2, K)[1], g2)
    for tag, idx in (("hnsw_float", faiss.IndexHNSWFlat(d, 32, fm)), ("hnsw_pq", faiss.IndexHNSWPQ(d, pq_m, 32, 8, fm))):
        idx.hnsw.efConstruction = 200
        if tag.endswith("pq"):
            idx.train(sample(xb))
        idx.add(xb)
        for ef in (16, 512):
            idx.hnsw.efSearch = ef
            res[f"{tag}_ef{ef}"] = perq(idx.search(q2, K)[1], g2)
    np.savez(out_path, **res)
    print("saved per-query recalls:", sorted(res))


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--only", default="rqp,flat,ivf,hnsw")
    ap.add_argument("--nq2", type=int, default=0, help="override NQ2 (queries for RQ1/RQ2 timing)")
    ap.add_argument("--n", type=int, default=0, help="smoke test: use first n base vectors")
    ap.add_argument("--reps2", type=int, default=0, help="override REPS2 (timed repetitions for RQ1/RQ2)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "pqo"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    xb, xq, metric = load(a.dataset)
    if a.nq2:
        globals()['NQ2'] = a.nq2
    if a.reps2:
        globals()['REPS2'] = a.reps2
    if a.n:
        xb, xq = xb[:a.n], xq[:500]
        globals()['NQ'] = 500
    n, d = xb.shape
    pq_m = d // 8
    nbits = d if a.dataset.startswith("quora") else d  # one bit per dimension: D/8 bytes
    print(f"[{a.dataset}] n={n} d={d} metric={metric} nq={xq.shape[0]} pq_m={pq_m} nbits={nbits}", flush=True)
    gt = exact_gt(xb, xq, metric)
    R = Rows(n, d)
    parts = a.only.split(",")
    if "rqp" in parts: run_rqp(R, xb, xq, gt, metric, nbits)
    xq2, gt2 = xq[:NQ2], gt[:NQ2]
    if "flat" in parts: run_flat_family(R, xb, xq2, gt2, metric, pq_m)
    if "ivf" in parts: run_ivf_family(R, xb, xq2, gt2, metric, pq_m)
    if "hnsw" in parts: run_hnsw_family(R, xb, xq2, gt2, metric, pq_m)
    if "opq" in parts: run_opq(R, xb, xq2, gt2, metric, pq_m)
    if "rqp2" in parts: run_rqp2(R, xb, xq, gt, metric, nbits)
    if "q10k" in parts: run_q10k(R, xb, xq, gt, metric, pq_m)
    if "boot" in parts:
        run_boot(R, xb, xq, gt, metric, pq_m, nbits, os.path.join(a.out, f"{a.dataset}_boot.npz"))
        R.rows.append(dict(rq="boot", P="", Q="", O="", param="", seed="", recall=0, qps=0, nominal_code_B=0, index_B=0, params_B=0, graph_B=0, rerank_B=0, total_B=0, note="per-query recalls in _boot.npz"))
    tag = f"{a.dataset}_{a.only.replace(',', '-')}"
    with open(os.path.join(a.out, tag + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(R.rows[0].keys()))
        w.writeheader(); w.writerows(R.rows)
    meta = dict(dataset=a.dataset, n=n, d=d, metric=metric, nq_rqp=NQ, nq_rq12=NQ2, k=K, seeds=list(SEEDS),
                pq_m=pq_m, nbits=nbits, faiss=faiss.__version__, numpy=np.__version__,
                platform=platform.platform(), machine=platform.machine(),
                cmd=" ".join(sys.argv), build_threads=BUILD_THREADS, search_threads=1,
                timing=f"whole-batch wall clock, 1 thread, includes re-ranking, excludes embedding; RQ-P: 10000 queries best of 3; RQ1/2: first {NQ2} queries best of {REPS2}")
    json.dump(meta, open(os.path.join(a.out, tag + ".json"), "w"), indent=2)
    print("wrote", tag)


if __name__ == "__main__":
    main()
