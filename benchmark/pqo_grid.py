#!/usr/bin/env python3
"""PQO factorial grid (design in PQO_GRID_PREREG.md, committed before any result).

For each cached embedding set, every P (identity, random rotation, PCA basis) x Q (float32, SQ8, PQ with D/8 bytes)
x O (scan, IVF over the same non-residual codes, HNSW M=32) cell is built once and scored with recall@10 against
the exact float inner-product ranking. All indexes use L2 on unit-norm vectors (identical ranking to inner product,
and FAISS HNSW over product codes builds a poor graph under inner product; see the paper's scope paragraph).
Output rows are appended to results/pqo/grid_all.csv; finished (set, P, Q, O) cells are skipped on a rerun.

Usage (arm64 python with faiss):  python3 pqo_grid.py [--only SET_SUBSTRING] [--sets N]
"""
import argparse, csv, glob, os, sys, time
import numpy as np
import faiss

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("GRID_OUT") or os.path.join(HERE, "results", "pqo", "grid_all.csv")
CACHE = os.path.expanduser("~/.cache/bitbudget")
K = 10
FIELDS = ["set", "embedder", "corpus", "n", "d", "nq", "P", "Q", "O", "recall", "index_B", "build_s", "search_s", "error"]


def load(path):
    z = np.load(path, allow_pickle=True)
    X = np.ascontiguousarray(z["demb"], dtype=np.float32)
    Q = np.ascontiguousarray(z["qemb"], dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
    return X, Q


def ground_truth(X, Q):
    ix = faiss.IndexFlatIP(X.shape[1]); ix.add(X)
    return ix.search(Q, K)[1]


def projection(name, X):
    d = X.shape[1]
    if name == "identity":
        return None
    if name == "rot":
        A = np.random.RandomState(0).randn(d, d).astype(np.float64)
        R, _ = np.linalg.qr(A)
        return R.astype(np.float32)
    if name == "pca":
        C = np.cov(X.astype(np.float64), rowvar=False)
        w, V = np.linalg.eigh(C)
        return np.ascontiguousarray(V[:, ::-1]).astype(np.float32)          # descending variance, orthonormal, no centring
    raise ValueError(name)


def make_index(Qn, O, d, n):
    m = d // 8
    nlist = int(min(4096, round(4 * np.sqrt(n))))
    if O == "scan":
        return {"f32": lambda: faiss.IndexFlatL2(d),
                "sq8": lambda: faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2),
                "pq": lambda: faiss.IndexPQ(d, m, 8)}[Qn](), 0, None
    if O == "ivf":
        quant = faiss.IndexFlatL2(d)
        if Qn == "f32":
            ix = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_L2)
        elif Qn == "sq8":
            ix = faiss.IndexIVFScalarQuantizer(quant, d, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2, False)
        else:
            ix = faiss.IndexIVFPQ(quant, d, nlist, m, 8)
            ix.by_residual = False                                             # same stored codes as the scan
        return ix, min(128, nlist), quant                                     # caller keeps the quantiser alive
    if O == "hnsw":
        if Qn == "f32":
            ix = faiss.IndexHNSWFlat(d, 32)
        elif Qn == "sq8":
            ix = faiss.IndexHNSWSQ(d, faiss.ScalarQuantizer.QT_8bit, 32)
        else:
            ix = faiss.IndexHNSWPQ(d, m, 32)
        ix.hnsw.efConstruction = 200
        return ix, 512, None
    raise ValueError(O)


def run_cell(X, Qry, GT, P, Qn, O):
    n, d = X.shape
    R = projection(P, X)
    Xp = X if R is None else np.ascontiguousarray(X @ R)
    Qp = Qry if R is None else np.ascontiguousarray(Qry @ R)
    ix, effort, _keep = make_index(Qn, O, d, n)
    t0 = time.time()
    if not ix.is_trained:
        ix.train(Xp)
    ix.add(Xp)
    build = time.time() - t0
    if O == "ivf":
        ix.nprobe = effort
    if O == "hnsw":
        ix.hnsw.efSearch = effort
    t1 = time.time()
    I = ix.search(Qp, K)[1]
    search = time.time() - t1
    rec = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / K for a, b in zip(I, GT)]))
    size = faiss.serialize_index(ix).size
    return rec, size / n, build, search


def done_cells():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {(r["set"], r["P"], r["Q"], r["O"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--sets", type=int, default=0)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(CACHE, "emb_*.npz")))
    sizes = {f: np.load(f, allow_pickle=True)["demb"].shape[0] * np.load(f, allow_pickle=True)["demb"].shape[1] for f in files}
    files = sorted(files, key=lambda f: sizes[f])                                 # smallest first
    if args.only:
        files = [f for f in files if args.only in f]
    if args.sets:
        files = files[:args.sets]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    done = done_cells()
    with open(OUT, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        for f in files:
            name = os.path.basename(f)[4:-4]
            emb, corpus = name.rsplit("_", 1)
            X, Qry = load(f)
            n, d = X.shape
            GT = ground_truth(X, Qry)
            print(f"[{name}] n={n} d={d} nq={len(Qry)}", flush=True)
            for P in ("identity", "rot", "pca"):
                for Qn in ("f32", "sq8", "pq"):
                    for O in ("scan", "ivf", "hnsw"):
                        if (name, P, Qn, O) in done:
                            continue
                        row = dict(set=name, embedder=emb, corpus=corpus, n=n, d=d, nq=len(Qry), P=P, Q=Qn, O=O, error="")
                        try:
                            rec, ib, bs, ss = run_cell(X, Qry, GT, P, Qn, O)
                            row.update(recall=round(rec, 5), index_B=round(ib, 2), build_s=round(bs, 2), search_s=round(ss, 3))
                        except Exception as ex:                                  # a failed cell is recorded, never dropped
                            row.update(recall="", index_B="", build_s="", search_s="", error=str(ex)[:120])
                        w.writerow(row); fh.flush()
                        print(f"  {P:8s} {Qn:4s} {O:5s} recall={row['recall']} B/vec={row['index_B']} {row['error']}", flush=True)


if __name__ == "__main__":
    main()
