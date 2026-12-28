#!/usr/bin/env python3
"""
Supervised hashing track on CIFAR-10 (class-based ground truth, mean average precision).

This is the regime the SIFT track cannot show: where *supervision* helps. Two images are
relevant if they share a class label, and methods are scored by class-mAP over a Hamming
ranking of the database (the standard supervised-hashing protocol). It contrasts the
unsupervised baselines (LSH, ITQ) with two supervised methods: Graph Regularised Hashing
(GRH), given a genuine *signed* label graph (same-class must-link, different-class
cannot-link), and Supervised Hashing with Kernels (KSH), here in its spectral form (a
kernel map to anchors, then the leading generalised eigenvectors of the supervised
similarity matrix). Each learner returns an encoder closure, so linear and kernel hash
functions share the same evaluation path.

Usage:
    python run_cifar_supervised.py            # downloads CIFAR-10 (~163 MB) to ./data
    python run_cifar_supervised.py --smoke    # synthetic clustered data, no download

Output: results/cifar_map.csv and results/cifar_table.tex (mAP per method per code length).
"""
import argparse
import csv
import os
import pickle
import shutil
import tarfile
import time
import urllib.request

import numpy as np
import faiss

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


# --------------------------------------------------------------------------- data
def download_cifar(data_dir):
    extract_dir = os.path.join(data_dir, "cifar-10-batches-py")
    if not os.path.isdir(extract_dir):
        os.makedirs(data_dir, exist_ok=True)
        path = os.path.join(data_dir, "cifar-10-python.tar.gz")
        if not os.path.exists(path):
            print(f"[data] downloading {CIFAR_URL}")
            req = urllib.request.Request(CIFAR_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as r, open(path + ".part", "wb") as out:
                shutil.copyfileobj(r, out)
            os.replace(path + ".part", path)
        with tarfile.open(path) as t:
            t.extractall(data_dir)
    return extract_dir


def load_cifar(data_dir):
    d = download_cifar(data_dir)
    X, y = [], []
    for b in ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4",
              "data_batch_5", "test_batch"]:
        with open(os.path.join(d, b), "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        X.append(batch[b"data"])
        y += list(batch[b"labels"])
    return np.vstack(X).astype(np.float32), np.asarray(y, dtype=np.int64)


def make_smoke():
    rng = np.random.RandomState(0)
    centres = rng.randn(10, 64) * 2.0
    y = rng.randint(0, 10, size=12000)
    return (centres[y] + rng.randn(12000, 64) * 1.5).astype(np.float32), y


def pca_features(X, dim, sample=10000, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.choice(X.shape[0], size=min(sample, X.shape[0]), replace=False)
    pca = faiss.PCAMatrix(X.shape[1], min(dim, X.shape[1]))
    pca.train(np.ascontiguousarray(X[idx]))
    return pca.apply(X)


def cnn_features(Xraw, path="data/cifar_cnn_feats.npz"):
    """Load ResNet-18 features precomputed by extract_cnn_features.py. They are produced in a
    separate, torch-only process because faiss and torch both bundle OpenMP and crash when
    imported together on macOS."""
    if not os.path.exists(path):
        raise SystemExit("CNN features not found. Run `python extract_cnn_features.py` first "
                         "(a separate torch-only process), then re-run with --features cnn.")
    F = np.load(path)["X"].astype(np.float32)
    print(f"[feat] loaded CNN features {F.shape} from {path}")
    return F


def split(y, n_query_per_class=100, n_train=5000, seed=0):
    rng = np.random.RandomState(seed)
    q, db = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        q += list(idx[:n_query_per_class])
        db += list(idx[n_query_per_class:])
    db = np.asarray(db)
    t = rng.choice(db, size=min(n_train, len(db)), replace=False)
    return np.asarray(q), db, t


# --------------------------------------------------------------- hash-function learners
# Each learner returns an encoder: encode(X) -> packed uint8 Hamming codes.
def _pack(bits):
    return np.ascontiguousarray(np.packbits(bits, axis=1))


def linear_encoder(mean, W):
    return lambda X: _pack((X - mean) @ W > 0)


def learn_lsh(Xt, yt, nbits, seed=0):
    d = Xt.shape[1]
    W = np.random.RandomState(seed).randn(d, nbits).astype(np.float32)
    return linear_encoder(np.zeros(d, np.float32), W)


def learn_itq(Xt, yt, nbits, n_iter=50, seed=0):
    mean = Xt.mean(0).astype(np.float32)
    Xc = Xt - mean
    _, V = np.linalg.eigh(Xc.T @ Xc)
    Wp = V[:, ::-1][:, :nbits]
    Y = Xc @ Wp
    R = np.linalg.qr(np.random.RandomState(seed).randn(nbits, nbits))[0]
    for _ in range(n_iter):
        B = np.sign(Y @ R); B[B == 0] = 1
        U, _, Vt = np.linalg.svd(Y.T @ B)
        R = U @ Vt
    return linear_encoder(mean, (Wp @ R).astype(np.float32))


def learn_grh(Xt, yt, nbits, knn=50, n_iter=5, lam=1.0, seed=0):
    """Supervised GRH: a SIGNED label graph (same-class must-link, different-class cannot-link)
    regularises the codes, alternating with a linear hash-function fit. The cannot-link edges
    keep the diffusion balanced, so no extra stabiliser is needed."""
    rng = np.random.RandomState(seed)
    mean = Xt.mean(0).astype(np.float32)
    Xc = Xt - mean
    nt, d = Xt.shape
    same = {c: np.where(yt == c)[0] for c in np.unique(yt)}
    diff = {c: np.where(yt != c)[0] for c in np.unique(yt)}
    ML = np.stack([rng.choice(same[yt[i]], knn) for i in range(nt)])
    CL = np.stack([rng.choice(diff[yt[i]], knn) for i in range(nt)])
    B = np.sign(Xc @ rng.randn(d, nbits).astype(np.float32)).astype(np.float32)
    B[B == 0] = 1
    W = None
    for _ in range(n_iter):
        Bg = np.zeros_like(B)
        for j in range(knn):
            Bg += B[ML[:, j]] - B[CL[:, j]]          # pull same-class, push different-class
        B = np.sign(Bg); B[B == 0] = 1
        A = Xc.T @ Xc + lam * np.eye(d, dtype=np.float32)
        W = np.linalg.solve(A, Xc.T @ B).astype(np.float32)
        B = np.sign(Xc @ W); B[B == 0] = 1
    return linear_encoder(mean, W)


# NOTE: GRH and DPSH use all 5,000 labelled images; KSH is fit on a 2,000-image subset (n_train) with 300 anchors.
def learn_ksh(Xt, yt, nbits, n_train=2000, n_anchors=300, seed=0):
    """Supervised Hashing with Kernels (Liu et al., 2012), spectral form: an RBF kernel map
    to anchor points, then the leading generalised eigenvectors of the supervised similarity
    matrix S (S_ij = +1 same class, -1 otherwise). This is the spectral relaxation that
    initialises KSH, without the subsequent sigmoid gradient refinement."""
    rng = np.random.RandomState(seed)
    sub = rng.choice(len(yt), size=min(n_train, len(yt)), replace=False)
    Xk, yk = Xt[sub].astype(np.float64), yt[sub]
    anchors = Xk[rng.choice(len(yk), size=min(n_anchors, len(yk)), replace=False)]

    def sqdist(X):
        return (X ** 2).sum(1, keepdims=True) - 2 * X @ anchors.T + (anchors ** 2).sum(1)

    sigma2 = np.mean(sqdist(Xk))                          # RBF bandwidth heuristic
    Kf = np.exp(-sqdist(Xk) / (2 * sigma2))
    kmean = Kf.mean(0, keepdims=True)
    Kf -= kmean
    S = (yk[:, None] == yk[None, :]).astype(np.float64) * 2 - 1
    Bm = Kf.T @ Kf + 1e-4 * np.eye(Kf.shape[1])
    Li = np.linalg.inv(np.linalg.cholesky(Bm))           # for the generalised symmetric eig
    # KSH learns the bits SEQUENTIALLY against a residue (a boosting procedure): each bit is
    # the leading generalised eigenvector of Kf^T R Kf, and R = nbits*S - sum of the rank-1
    # Grams of the bits already chosen, so later bits target the pairs earlier ones got wrong.
    # This lets KSH use far more bits than rank(S) (~#classes), unlike a one-shot spectral fit.
    R = nbits * S
    W = np.zeros((Kf.shape[1], nbits))
    for k in range(nbits):
        _, U = np.linalg.eigh(Li @ (Kf.T @ (R @ Kf)) @ Li.T)
        w = Li.T @ U[:, -1]                              # leading (largest-eigenvalue) vector
        b = np.sign(Kf @ w); b[b == 0] = 1
        W[:, k] = w
        R = R - np.outer(b, b)                           # remove this bit's contribution
    W = W.astype(np.float32)
    af = anchors.astype(np.float32)
    s2 = np.float32(sigma2)
    km = kmean.astype(np.float32)

    def encode(X):
        sq = (X ** 2).sum(1, keepdims=True) - 2 * X @ af.T + (af ** 2).sum(1)
        return _pack((np.exp(-sq / (2 * s2)) - km) @ W > 0)
    return encode


LEARNERS = [("LSH (unsup.)", learn_lsh), ("ITQ (unsup.)", learn_itq),
            ("GRH (sup.)", learn_grh), ("KSH (sup.)", learn_ksh)]


def load_deep_codes(nbits, seed, qy, dby, out_dir="results"):
    """Load Hamming codes for the deep (DPSH) baseline, precomputed by the torch-only
    train_deep_hash.py. Returns (qcodes, dbcodes) packed uint8, or None if absent. The split is
    the same deterministic one, so we assert the database/query sizes line up before scoring."""
    path = os.path.join(out_dir, f"deep_codes_{nbits}_seed{seed}.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    assert int(d["n_query"]) == len(qy) and int(d["n_db"]) == len(dby), (
        f"deep codes in {path} do not match the current split "
        f"(q {int(d['n_query'])} vs {len(qy)}, db {int(d['n_db'])} vs {len(dby)})")
    return d["qcodes"], d["dbcodes"]


# -------------------------------------------------------------------------- evaluation
def class_map(qcodes, dbcodes, qy, dby, nbits):
    index = faiss.IndexBinaryFlat(nbits)
    index.add(dbcodes)
    _, I = index.search(qcodes, dbcodes.shape[0])       # full Hamming ranking
    aps = []
    for i in range(qcodes.shape[0]):
        rel = (dby[I[i]] == qy[i]).astype(np.float64)
        n_rel = rel.sum()
        if n_rel == 0:
            continue
        prec = np.cumsum(rel) / (np.arange(len(rel)) + 1.0)
        aps.append((prec * rel).sum() / n_rel)
    return float(np.mean(aps))


def _bits(encode, X, nbits):
    return np.unpackbits(encode(X), axis=1)[:, :nbits]


def per_bit_mi(bits, y, nclass):
    """Mutual information I(bit_k; Y) in bits, for each bit column against the class label."""
    N, K = bits.shape
    mi = np.zeros(K)
    for k in range(K):
        b = bits[:, k]
        joint = np.vstack([np.bincount(y[b == 0], minlength=nclass),
                           np.bincount(y[b == 1], minlength=nclass)]).astype(np.float64) / N
        pb, pc = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
        denom = pb @ pc
        m = joint > 0
        mi[k] = float(np.sum(joint[m] * np.log2(joint[m] / denom[m])))
    return mi


def run_diagnostics(Xq, Xdb, Xt, yq, ydb, yt, nbits, nclass, out_dir, seed=0, deep=False):
    """Measure whether bits beyond the class-information ceiling are noise: per-bit class MI,
    mAP as a function of prefix length k, and the same-/different-class Hamming gap d'(k).
    Bits are ordered most-class-informative-first so prefixes are meaningful across methods."""
    rng = np.random.RandomState(seed)
    ks = list(range(8, nbits + 1, 8))
    ia, ib = rng.randint(0, len(ydb), 50000), rng.randint(0, len(ydb), 50000)
    same = ydb[ia] == ydb[ib]
    rows = []

    def diag_method(name, dbb, qbb):
        """Order a method's bits by class-MI, then record mAP(k), d'(k) and cumulative MI(k)."""
        mi = per_bit_mi(dbb, ydb, nclass)
        order = np.argsort(-mi)                                  # most informative bits first
        dbb, qbb, mi_s = dbb[:, order], qbb[:, order], mi[order]
        for k in ks:
            qp = np.ascontiguousarray(np.packbits(qbb[:, :k], axis=1))
            dp = np.ascontiguousarray(np.packbits(dbb[:, :k], axis=1))
            mapk = class_map(qp, dp, yq, ydb, k)
            h = (dbb[ia, :k] != dbb[ib, :k]).sum(1).astype(np.float64)
            ds, dd = h[same].mean(), h[~same].mean()
            dprime = (dd - ds) / np.sqrt(0.5 * (h[same].var() + h[~same].var()) + 1e-9)
            rows.append(dict(method=name, k=k, mAP=round(mapk, 4), d_same=round(ds, 2),
                             d_diff=round(dd, 2), dprime=round(float(dprime), 3),
                             cum_bit_mi=round(float(mi_s[:k].sum()), 3)))
        print(f"[diag] {name:14s} bits with I(bit;Y)>0.01: "
              f"{int((mi_s > 0.01).sum()):2d}/{nbits}   top-5 per-bit MI={np.round(mi_s[:5], 3)}")

    for name, learn in LEARNERS:
        enc = learn(Xt, yt, nbits)
        diag_method(name, _bits(enc, Xdb, nbits), _bits(enc, Xq, nbits))
    if deep:
        codes = load_deep_codes(nbits, seed, yq, ydb, out_dir)   # precomputed DPSH codes
        if codes is None:
            print(f"[diag] no deep codes for K={nbits}; run train_deep_hash.py -- skipping DPSH")
        else:
            dbb = np.unpackbits(codes[1], axis=1)[:, :nbits]
            qbb = np.unpackbits(codes[0], axis=1)[:, :nbits]
            diag_method("DPSH (deep)", dbb, qbb)
    with open(os.path.join(out_dir, "cifar_diagnostics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "k", "mAP", "d_same", "d_diff",
                                          "dprime", "cum_bit_mi"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\n[diag] mAP by prefix length k (bits ordered by class-MI):")
    print("  " + "method".ljust(14) + "".join(f"k={k}".rjust(8) for k in ks))
    for name, _ in LEARNERS:
        mr = [r["mAP"] for r in rows if r["method"] == name]
        print("  " + name.ljust(14) + "".join(f"{m:8.3f}" for m in mr))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--feature-dim", type=int, default=256)
    ap.add_argument("--features", choices=["pca", "cnn"], default="pca",
                    help="pca: PCA of raw pixels (light); cnn: ResNet-18 features (stronger)")
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--bits", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--diagnostics", action="store_true",
                    help="measure per-bit class MI, mAP(k), and the same/diff Hamming gap")
    ap.add_argument("--deep", action="store_true",
                    help="also score the deep (DPSH) baseline from train_deep_hash.py, if its "
                         "codes are present in results/deep_codes_*_seed0.npz")
    args = ap.parse_args()

    if args.smoke:
        X, y = make_smoke()
    else:
        Xraw, y = load_cifar(args.data_dir)
        X = cnn_features(Xraw) if args.features == "cnn" else pca_features(Xraw, args.feature_dim)
    print(f"[data] {'smoke' if args.smoke else 'cifar-10'} ({args.features}): "
          f"X={X.shape}, classes={len(np.unique(y))}")

    qi, dbi, ti = split(y, n_train=args.n_train)
    Xq, Xdb, Xt = X[qi], X[dbi], X[ti]
    yq, ydb, yt = y[qi], y[dbi], y[ti]
    print(f"[data] queries={len(qi)}, database={len(dbi)}, train={len(ti)}")

    rows, table = [], {}
    method_order = [n for n, _ in LEARNERS]
    for name, learn in LEARNERS:
        table[name] = {}
        for nbits in args.bits:
            t0 = time.perf_counter()
            encode = learn(Xt, yt, nbits)
            m = class_map(encode(Xq), encode(Xdb), yq, ydb, nbits)
            table[name][nbits] = m
            rows.append(dict(method=name, bits=nbits, mAP=round(m, 4)))
            print(f"[run ] {name:14s} K={nbits:3d}  mAP={m:.4f}  ({time.perf_counter()-t0:.1f}s)")

    if args.deep:
        name = "DPSH (deep)"
        table[name] = {}
        for nbits in args.bits:
            codes = load_deep_codes(nbits, 0, yq, ydb, args.out_dir)
            if codes is None:
                print(f"[deep] no codes for K={nbits}; run train_deep_hash.py first -- skipping")
                continue
            m = class_map(codes[0], codes[1], yq, ydb, nbits)
            table[name][nbits] = m
            rows.append(dict(method=name, bits=nbits, mAP=round(m, 4)))
            print(f"[run ] {name:14s} K={nbits:3d}  mAP={m:.4f}  (deep codes)")
        if table[name]:
            method_order.append(name)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "cifar_map.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "bits", "mAP"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    cols = " ".join("c" for _ in args.bits)
    lines = ["% Auto-generated by benchmark/run_cifar_supervised.py.",
             "% CIFAR-10, class-based ground truth, mean average precision over a Hamming ranking.",
             f"\\begin{{tabular}}{{@{{}}l {cols}@{{}}}}", "\\toprule",
             "\\textbf{Method} & " + " & ".join(f"mAP@{b}" for b in args.bits) + " \\\\", "\\midrule"]
    for name in method_order:
        lines.append(name + " & " + " & ".join(f"{table[name][b]:.3f}" for b in args.bits) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(args.out_dir, "cifar_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    if args.diagnostics:
        run_diagnostics(Xq, Xdb, Xt, yq, ydb, yt, max(args.bits),
                        len(np.unique(y)), args.out_dir, deep=args.deep)


if __name__ == "__main__":
    main()
