#!/usr/bin/env python3
"""Label-trained float control for the CIFAR-10 supervised comparison.

The hashing comparison scores supervised codes (trained on 5,000 labelled images) against an unsupervised
float ranking that uses no labels. This control trains a LABEL-using float representation on the same
5,000 labelled images (linear discriminant analysis, 9 dimensions) and ranks the same 59,000-image
database for the same 1,000 queries, scored by class-based mAP over the full ranking. The unsupervised float
ranks by cosine, the angular geometry that the sign codes approximate; the LDA rows rank by Euclidean distance.
Rows: unsupervised 512-d float (2,048 B); LDA 9-d float (36 B); LDA truncated to its first 2 components (8 B).
Same split (seed 0) and features as run_cifar_supervised.py.
"""
import os, sys, csv
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
import faiss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_cifar_supervised as R
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

HERE = os.path.dirname(os.path.abspath(__file__))


def float_map(Q, D, qy, dy, cosine=False):
    if cosine:  # rank by angle, the geometry the sign codes approximate
        Q, D = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (Q, D))
    idx = (faiss.IndexFlatIP if cosine else faiss.IndexFlatL2)(D.shape[1]); idx.add(np.ascontiguousarray(D, dtype=np.float32))
    _, I = idx.search(np.ascontiguousarray(Q, dtype=np.float32), D.shape[0])
    aps = []
    for i in range(Q.shape[0]):
        rel = (dy[I[i]] == qy[i]).astype(np.float64)
        n = rel.sum()
        if n:
            aps.append(((np.cumsum(rel) / (np.arange(len(rel)) + 1.0)) * rel).sum() / n)
    return float(np.mean(aps))


Xraw, y = R.load_cifar(os.path.join(HERE, "data"))
X = R.cnn_features(Xraw, path=os.path.join(HERE, "data", "cifar_cnn_feats.npz"))
qi, dbi, ti = R.split(y, n_train=5000)
Xq, Xdb, Xt = X[qi], X[dbi], X[ti]
yq, ydb, yt = y[qi], y[dbi], y[ti]
rows = []
rows.append(("unsupervised float (512-d, cosine)", 4 * X.shape[1], float_map(Xq, Xdb, yq, ydb, cosine=True)))
lda = LinearDiscriminantAnalysis(n_components=9).fit(Xt, yt)
Zq, Zdb = lda.transform(Xq).astype(np.float32), lda.transform(Xdb).astype(np.float32)
rows.append(("LDA float (9-d, label-trained)", 4 * 9, float_map(Zq, Zdb, yq, ydb)))
rows.append(("LDA float, first 2 dims (8 B)", 8, float_map(Zq[:, :2], Zdb[:, :2], yq, ydb)))
for r in rows:
    print(f"{r[0]:34s} {r[1]:5d} B   mAP = {r[2]:.3f}")
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "cifar_float_control.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["method", "bytes", "mAP"]); w.writerows(rows)
