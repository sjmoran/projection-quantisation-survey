#!/usr/bin/env python3
"""
Reproducible recall--latency--memory benchmark for the projection--quantisation survey.

For each method family the harness measures the three axes of Definition (the lens):
  * recall@10        -- quality of the projection + quantisation,
  * queries/second   -- efficiency of the organisation structure,
  * bytes/vector     -- the compression axis (measured from the serialised index).

A single engine (FAISS) is used for every method so the comparison is fair and the
result is reproducible from one command. Standard ANN-Benchmarks datasets are used;
they ship with exact ground-truth neighbours, so no separate ground-truth computation
is needed. Output: a per-operating-point CSV and a LaTeX snippet for tab:empirical.

Usage:
    python run_benchmark.py --dataset sift-128-euclidean
    python run_benchmark.py --dataset glove-100-angular
    python run_benchmark.py --smoke            # tiny synthetic data, no download

Datasets (auto-downloaded to ./data):
    sift-128-euclidean   1,000,000 x 128  (classical SIFT descriptors, L2)
    glove-100-angular      1,183,514 x 100 (word embeddings, cosine)
"""
import argparse
import csv
import os
import shutil
import time
import urllib.request

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None
import faiss

ANN_BENCH_URL = "https://ann-benchmarks.com/{}.hdf5"
KNOWN_METRIC = {"sift-128-euclidean": "euclidean", "glove-100-angular": "angular"}
K = 10  # recall@K


# --------------------------------------------------------------------------- data
def download(name, data_dir):
    path = os.path.join(data_dir, name + ".hdf5")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        url = ANN_BENCH_URL.format(name)
        print(f"[data] downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        tmp = path + ".part"
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as out:
            shutil.copyfileobj(r, out)
        os.replace(tmp, path)
    return path


def load_dataset(name, data_dir):
    if h5py is None:
        raise SystemExit("h5py is required for real datasets (pip install h5py)")
    path = download(name, data_dir)
    with h5py.File(path, "r") as f:
        xb = np.ascontiguousarray(f["train"], dtype=np.float32)
        xq = np.ascontiguousarray(f["test"], dtype=np.float32)
        gt = np.ascontiguousarray(f["neighbors"], dtype=np.int64)
        metric = str(f.attrs.get("distance", KNOWN_METRIC.get(name, "euclidean")))
    return xb, xq, gt, metric


def make_smoke():
    rng = np.random.RandomState(0)
    xb = rng.randn(20000, 64).astype(np.float32)
    xq = rng.randn(1000, 64).astype(np.float32)
    idx = faiss.IndexFlatL2(64)
    idx.add(xb)
    _, gt = idx.search(xq, 100)
    return xb, xq, gt.astype(np.int64), "euclidean"


def load_emb(path):
    """Use a BEIR embedding corpus (from embed_beir.py) as an ANN benchmark: documents as the
    base, queries as the queries, exact float top-100 as ground truth, cosine (angular) metric."""
    z = np.load(path)
    xb = np.ascontiguousarray(z["demb"], dtype=np.float32)
    xq = np.ascontiguousarray(z["qemb"], dtype=np.float32)
    idx = faiss.IndexFlatIP(xb.shape[1])
    idx.add(xb)
    _, gt = idx.search(xq, 100)
    return xb, xq, gt.astype(np.int64), "angular"


# ----------------------------------------------------------------------- helpers
def normalize(x, metric):
    x = x.copy()
    if metric == "angular":
        faiss.normalize_L2(x)
    return x


def faiss_metric(metric):
    return faiss.METRIC_INNER_PRODUCT if metric == "angular" else faiss.METRIC_L2


def recall_at_k(I, gt, k=K):
    hits = 0
    for i in range(I.shape[0]):
        hits += len(set(I[i, :k].tolist()) & set(gt[i, :k].tolist()))
    return hits / (I.shape[0] * k)


def bytes_per_vector(index, n, binary=False):
    fn = "/tmp/_bench_idx.faiss"
    (faiss.write_index_binary if binary else faiss.write_index)(index, fn)
    sz = os.path.getsize(fn)
    os.remove(fn)
    return sz / n


def timed_search(index, xq, k, n_threads=1):
    faiss.omp_set_num_threads(n_threads)
    t0 = time.perf_counter()
    _, I = index.search(xq, k)
    qps = xq.shape[0] / (time.perf_counter() - t0)
    return I, qps


# ------------------------------------------------------------------------ methods
def run_flat(xb, xq, gt, metric, rows):
    index = (faiss.IndexFlatIP if metric == "angular" else faiss.IndexFlatL2)(xb.shape[1])
    index.add(xb)
    I, qps = timed_search(index, xq, K)
    rows.append(dict(method="Exact (flat)", param="-", recall=recall_at_k(I, gt),
                     qps=qps, bpv=bytes_per_vector(index, xb.shape[0])))


def run_hnsw(xb, xq, gt, metric, rows, M=32, efc=200, ef_sweep=(16, 32, 64, 128, 256)):
    index = faiss.IndexHNSWFlat(xb.shape[1], M, faiss_metric(metric))
    index.hnsw.efConstruction = efc
    index.add(xb)
    bpv = bytes_per_vector(index, xb.shape[0])
    for ef in ef_sweep:
        index.hnsw.efSearch = ef
        I, qps = timed_search(index, xq, K)
        rows.append(dict(method="HNSW", param=f"efSearch={ef}", recall=recall_at_k(I, gt),
                         qps=qps, bpv=bpv))


def run_ivfpq(xb, xq, gt, metric, rows, nprobe_sweep=(1, 4, 8, 16, 32, 64, 128)):
    d, n = xb.shape[1], xb.shape[0]
    # ~d/8 sub-quantisers: a genuine product quantiser (several dims per sub-space),
    # not the degenerate one-dim-per-sub-space case that reduces to scalar quantisation.
    m = min((mm for mm in range(1, d + 1) if d % mm == 0), key=lambda mm: abs(mm - d // 8))
    nlist = max(1, int(4 * np.sqrt(n)))
    quant = (faiss.IndexFlatIP if metric == "angular" else faiss.IndexFlatL2)(d)
    index = faiss.IndexIVFPQ(quant, d, nlist, m, 8, faiss_metric(metric))
    index.train(xb)
    index.add(xb)
    bpv = bytes_per_vector(index, n)
    for nprobe in nprobe_sweep:
        index.nprobe = nprobe
        I, qps = timed_search(index, xq, K)
        rows.append(dict(method="IVF-PQ", param=f"m={m},nprobe={nprobe}",
                         recall=recall_at_k(I, gt), qps=qps, bpv=bpv))


def _rerank(Icand, xb, xq, metric, k=K):
    """Exact re-ranking of the Hamming candidates with the full-precision vectors."""
    I = np.full((xq.shape[0], k), -1, dtype=np.int64)
    for i in range(xq.shape[0]):
        c = Icand[i][Icand[i] >= 0]
        if c.size == 0:
            continue
        if metric == "angular":
            order = np.argsort(-(xb[c] @ xq[i]))[:k]
        else:
            order = np.argsort(((xb[c] - xq[i]) ** 2).sum(1))[:k]
        sel = c[order]
        I[i, :sel.size] = sel
    return I


def _binary_sweep(label, P, mean, xb, xq, gt, metric, rows, nbits, cand_sweep):
    """Binarise by sign(P^T (x - mean)), Hamming-filter the top candidates, exact re-rank."""
    def codes(x):
        z = (x - mean) if mean is not None else x
        return np.ascontiguousarray(np.packbits(z @ P > 0, axis=1))
    index = faiss.IndexBinaryFlat(nbits)
    index.add(codes(xb))
    cq = codes(xq)
    for cand in cand_sweep:
        faiss.omp_set_num_threads(1)
        t0 = time.perf_counter()
        _, Icand = index.search(cq, cand)
        I = _rerank(Icand, xb, xq, metric)
        qps = xq.shape[0] / (time.perf_counter() - t0)
        rows.append(dict(method=label, param=f"K={nbits},cand={cand}",
                         recall=recall_at_k(I, gt), qps=qps, bpv=nbits / 8))


def run_lsh(xb, xq, gt, metric, rows, nbits=None, cand_sweep=(10, 50, 100, 200, 500)):
    """Data-oblivious sign-random-projection codes + re-rank (the LSH floor)."""
    d = xb.shape[1]
    nbits = nbits or max(64, (d // 8) * 8)
    P = np.random.RandomState(0).randn(d, nbits).astype(np.float32)
    _binary_sweep("LSH+rerank", P, None, xb, xq, gt, metric, rows, nbits, cand_sweep)


def train_itq(xb, nbits, n_iter=50, seed=0):
    """Iterative Quantisation (Gong & Lazebnik): PCA to nbits dims, then an orthogonal
    rotation that minimises the quantisation error. Returns (mean, combined D x nbits map)."""
    mean = xb.mean(0).astype(np.float32)
    Xc = xb - mean
    _, vecs = np.linalg.eigh(Xc.T @ Xc)
    W = vecs[:, ::-1][:, :nbits]                       # top-nbits principal directions
    V = Xc @ W
    R = np.linalg.qr(np.random.RandomState(seed).randn(nbits, nbits))[0]
    for _ in range(n_iter):
        B = np.sign(V @ R); B[B == 0] = 1
        U, _, Vt = np.linalg.svd(V.T @ B)              # orthogonal Procrustes update
        R = U @ Vt
    return mean, (W @ R).astype(np.float32)


def run_itq(xb, xq, gt, metric, rows, nbits=None, cand_sweep=(10, 50, 100, 200, 500)):
    """Learned binary code (ITQ) + re-rank, at the same code length as the LSH baseline."""
    d = xb.shape[1]
    nbits = nbits or max(64, (d // 8) * 8)
    mean, P = train_itq(xb, nbits)
    _binary_sweep("ITQ+rerank", P, mean, xb, xq, gt, metric, rows, nbits, cand_sweep)


def run_grh(xb, xq, gt, metric, rows, nbits=None, cand_sweep=(10, 50, 100, 200, 500),
            n_train=20000, knn=50, n_iter=1, lam=1.0):
    """Graph Regularised Hashing (Moran & Lavrenko, ECIR 2015): alternate (i) regularising
    the codes over a similarity graph, b_i <- sign(sum_{j in N(i)} b_j), with (ii) re-fitting
    a linear out-of-sample hash function W. The graph here is the metric k-NN of a training
    subset; in the fully supervised setting it would be built from class labels."""
    d, n = xb.shape[1], xb.shape[0]
    nbits = nbits or max(64, (d // 8) * 8)
    rng = np.random.RandomState(0)
    idx = rng.choice(n, size=min(n_train, n), replace=False)
    Xt = xb[idx]
    mean = Xt.mean(0).astype(np.float32)
    Xc = Xt - mean
    nn = (faiss.IndexFlatIP if metric == "angular" else faiss.IndexFlatL2)(d)
    nn.add(Xt)
    _, NI = nn.search(Xt, knn + 1)                          # k-NN graph (row 0 is self)
    B = np.sign(Xc @ rng.randn(d, nbits).astype(np.float32)).astype(np.float32)
    B[B == 0] = 1
    W = None
    for _ in range(n_iter):
        Bg = np.zeros_like(B)                               # (i) graph-regularisation step
        for j in range(knn + 1):
            Bg += B[NI[:, j]]
        Bg -= Bg.mean(0, keepdims=True)                     # enforce E3 balance: removes the
        B = np.sign(Bg); B[B == 0] = 1                      #   constant mode that a must-link-
        A = Xc.T @ Xc + lam * np.eye(d, dtype=np.float32)   #   only graph would collapse toward
        W = np.linalg.solve(A, Xc.T @ B).astype(np.float32) # (ii) linear hash-function step
        B = np.sign(Xc @ W); B[B == 0] = 1
    _binary_sweep("GRH+rerank", W, mean, xb, xq, gt, metric, rows, nbits, cand_sweep)


METHODS = {"flat": run_flat, "hnsw": run_hnsw, "ivfpq": run_ivfpq,
           "lsh": run_lsh, "itq": run_itq, "grh": run_grh}


# --------------------------------------------------------------------------- main
def summarise(rows, target=0.90):
    """For each method: the operating point nearest the target recall (>= target if any),
    plus the maximum recall achieved and its QPS."""
    out = {}
    for r in rows:
        out.setdefault(r["method"], []).append(r)
    summary = []
    for method, pts in out.items():
        best = max(pts, key=lambda p: p["recall"])
        feasible = [p for p in pts if p["recall"] >= target] or pts
        op = min(feasible, key=lambda p: abs(p["recall"] - target))
        summary.append(dict(method=method, bpv=best["bpv"],
                            op_recall=op["recall"], op_qps=op["qps"],
                            max_recall=best["recall"], max_qps=best["qps"]))
    order = {"Exact (flat)": 0, "HNSW": 1, "IVF-PQ": 2,
             "LSH+rerank": 3, "ITQ+rerank": 4, "GRH+rerank": 5}
    return sorted(summary, key=lambda s: order.get(s["method"], 9))


def emit_latex(summary, dataset, out_path):
    lines = [
        "% Auto-generated by benchmark/run_benchmark.py -- do not edit by hand.",
        f"% Dataset: {dataset}.  Single-thread FAISS.  Operating point = recall@10 nearest 0.90.",
        "\\begin{tabular}{@{}p{2.9cm} p{2.3cm} p{1.9cm} p{2.2cm}@{}}",
        "\\toprule",
        "\\textbf{Family} & \\textbf{Bytes / vec} & \\textbf{Recall@10} & \\textbf{QPS} \\\\",
        "\\midrule",
    ]
    for s in summary:
        lines.append(f"{s['method']} & {s['bpv']:.0f} & {s['op_recall']:.3f} & "
                     f"{s['op_qps']:,.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="sift-128-euclidean")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic data, no download")
    ap.add_argument("--emb", help="path to a BEIR embedding .npz (from embed_beir.py)")
    args = ap.parse_args()

    if args.smoke:
        xb, xq, gt, metric = make_smoke()
        name = "smoke"
    elif args.emb:
        xb, xq, gt, metric = load_emb(args.emb)
        name = os.path.basename(args.emb).replace(".npz", "").replace("beir_", "")
    else:
        xb, xq, gt, metric = load_dataset(args.dataset, args.data_dir)
        name = args.dataset
    if metric == "angular":
        xb, xq = normalize(xb, metric), normalize(xq, metric)
    print(f"[data] {name}: base={xb.shape}, queries={xq.shape}, metric={metric}")

    rows = []
    for key in args.methods:
        t0 = time.perf_counter()
        METHODS[key](xb, xq, gt, metric, rows)
        print(f"[run ] {key:8s} done in {time.perf_counter()-t0:.1f}s")

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, f"{name}_points.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "param", "recall", "qps", "bpv"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[out ] per-point curve -> {csv_path}")
    emit_latex(summarise(rows), name, os.path.join(args.out_dir, f"{name}_table.tex"))


if __name__ == "__main__":
    main()
