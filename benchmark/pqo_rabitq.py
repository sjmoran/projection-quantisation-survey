#!/usr/bin/env python3
"""The RaBitQ authors' library (rabitqlib, VectorDB-NTU/RaBitQ-Library) as a quantiser baseline (bead sn-article-template-003).

Runs in a process WITHOUT faiss: the rabitqlib wheel and the FAISS wheel each bundle an OpenMP runtime and cannot share a
process on macOS. Ground truth, recall and the re-ranker are therefore plain numpy. Data and queries are the same as pqo_packed.py
(first 2,000 queries; Quora vectors L2-normalised, SIFT1M raw).

Rows (1-bit codes, D/8 bytes of code plus the library's per-vector factors):
  rabitq_scan   num_clusters = 1 (the centroid is the data mean), every vector scanned
  rabitq_ivf    64 clusters (k-means on a 100k sample), nprobe = 64 so every vector is scanned; the codes are residuals from
                the cluster centroids, which is how the library is meant to be used
Per row: recall@10, recall with a top-100 exact re-rank, queries per second (one thread, best of three), serialised bytes per vector,
resident bytes per vector (RSS added when the saved index is loaded in a fresh process).

Usage (in the venv that has rabitqlib):  python pqo_rabitq.py --dataset quora-minilm|sift|quora-mxbai [--nq 2000]
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "pqo")
K = 10


def load(ds, nq):
    if ds.startswith("quora"):
        f = {"quora-minilm": "beir_quora.npz", "quora-mxbai": "beir_quora_mxbai.npz"}[ds]
        z = np.load(os.path.join(HERE, "data", f))
        xb = np.ascontiguousarray(z["demb"], dtype=np.float32)
        xq = np.ascontiguousarray(z["qemb"][:nq], dtype=np.float32)
        xb /= np.linalg.norm(xb, axis=1, keepdims=True); xq /= np.linalg.norm(xq, axis=1, keepdims=True)
        return xb, xq
    import h5py
    with h5py.File(os.path.join(HERE, "data", "sift-128-euclidean.hdf5")) as f:
        return np.ascontiguousarray(f["train"][:], dtype=np.float32), np.ascontiguousarray(f["test"][:nq], dtype=np.float32)


def topk_l2(xb, xq, k, chunk=100000):
    """Exact L2 top-k by chunked matrix products (same neighbours as the FAISS flat index)."""
    qn = (xq ** 2).sum(1)
    best_d = np.full((len(xq), k), np.inf, np.float32); best_i = np.zeros((len(xq), k), np.int64)
    for s in range(0, len(xb), chunk):
        b = xb[s:s + chunk]
        d = qn[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * (xq @ b.T)
        ci = np.concatenate([best_i, np.arange(s, s + len(b))[None, :].repeat(len(xq), 0)], 1)
        cd = np.concatenate([best_d, d.astype(np.float32)], 1)
        o = np.argpartition(cd, k - 1, axis=1)[:, :k]
        best_d = np.take_along_axis(cd, o, 1); best_i = np.take_along_axis(ci, o, 1)
    return best_i


def recall(I, gt):
    return float(np.mean([len(set(a[:K].tolist()) & set(b.tolist())) / K for a, b in zip(I, gt)]))


def rerank(cand, xb, xq, chunk=200):
    out = np.zeros((len(xq), K), np.int64)
    for s in range(0, len(xq), chunk):
        C = cand[s:s + chunk]; V = xb[C]; q = xq[s:s + chunk]
        d = ((V - q[:, None, :]) ** 2).sum(-1)
        out[s:s + chunk] = np.take_along_axis(C, np.argsort(d, axis=1)[:, :K], 1)
    return out


def kmeans(x, k, iters=15, seed=0):
    rng = np.random.RandomState(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        a = assign(x, c)
        for j in range(k):
            m = a == j
            if m.any():
                c[j] = x[m].mean(0)
    return c


def assign(x, c, chunk=100000):
    cn = (c ** 2).sum(1)
    out = np.empty(len(x), np.uint32)
    for s in range(0, len(x), chunk):
        b = x[s:s + chunk]
        out[s:s + chunk] = np.argmin(cn[None, :] - 2.0 * (b @ c.T), axis=1)
    return out


def resident_after_load(path):
    code = ("import gc,psutil,rabitqlib;gc.collect();p=psutil.Process();r0=p.memory_info().rss;"
            f"ix=rabitqlib.IvfIndex.load({path!r});gc.collect();r1=p.memory_info().rss;print('RSSDELTA',r1-r0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    return int([l for l in out.splitlines() if l.startswith("RSSDELTA")][0].split()[1])


def run(ds, method, nq):
    import rabitqlib
    xb, xq = load(ds, nq)
    n, d = xb.shape
    gt = topk_l2(xb, xq, K)
    ncl = 1 if method == "rabitq_scan" else 64
    sample = xb[np.random.RandomState(0).choice(n, min(100000, n), replace=False)]
    cent = (xb.mean(0, keepdims=True) if ncl == 1 else kmeans(sample, ncl)).astype(np.float32)
    cid = np.zeros(n, np.uint32) if ncl == 1 else assign(xb, cent)
    t0 = time.time()
    ix = rabitqlib.IvfIndex(d, n, ncl, 1, "l2")
    ix.build(xb, cent, cid, num_threads=8)
    build_s = time.time() - t0
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter(); res = ix.search(xq, K, ncl, num_threads=1); best = min(best, time.perf_counter() - t0)
    I = np.asarray(res[0]).astype(np.int64)
    rec = recall(I, gt)
    I100 = np.asarray(ix.search(xq, 100, ncl, num_threads=1)[0]).astype(np.int64)
    rec_rr = recall(rerank(I100, xb, xq), gt)
    tmp = os.path.join(OUT, f"_tmp_rq_{ds}_{method}.idx"); ix.save(tmp)
    size = os.path.getsize(tmp) / n; resident = resident_after_load(tmp) / n; os.remove(tmp)
    return dict(dataset=ds, method=method, n=n, d=d, nq=len(xq), nominal_B=d / 8.0, serialised_B=round(size, 2),
                resident_B=round(resident, 2), recall=round(rec, 4), recall_rerank100=round(rec_rr, 4),
                qps=round(len(xq) / best, 1), build_s=round(build_s, 1), clusters=ncl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", default="")
    ap.add_argument("--nq", type=int, default=2000)
    a = ap.parse_args()
    if a.method:
        print("RESULT " + json.dumps(run(a.dataset, a.method, a.nq)), flush=True)
        return
    rows = []
    for m in ("rabitq_scan", "rabitq_ivf"):
        out = subprocess.run([sys.executable, __file__, "--dataset", a.dataset, "--method", m, "--nq", str(a.nq)], capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(m, "FAILED", out.stderr[-400:]); rows.append(dict(dataset=a.dataset, method=m, error=out.stderr[-200:])); continue
        r = json.loads(line[0][7:]); rows.append(r)
        print(f"{m:12s} recall {r['recall']:.4f} rerank100 {r['recall_rerank100']:.4f} qps {r['qps']:8.1f} stored {r['serialised_B']:7.1f} B/vec resident {r['resident_B']:7.1f} (D/8 = {r['nominal_B']:.0f})", flush=True)
    json.dump(rows, open(os.path.join(OUT, f"rabitq_{a.dataset}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
