#!/usr/bin/env python3
"""
Deep supervised hashing baseline on CIFAR-10, for the supervised track of the paper's "A
Reproducible Measurement". This trains a DPSH-style hash head (Li, Wang & Kang, 2016: pairwise
likelihood + a quantisation penalty) on top of the SAME frozen 512-d ResNet-18 features and the
SAME 5,000-label training split that GRH receives in run_cifar_supervised.py (KSH is fit on a 2,000-image subset of it with 300 anchors), so the
comparison isolates the hashing *objective* rather than the representation. It is therefore a
two-stage deep hash (a deep objective over fixed features), not an end-to-end fine-tuned one;
that boundary is stated in the paper.

This is a TORCH-ONLY process: it imports neither faiss nor run_cifar_supervised (which imports
faiss), because torch and faiss each bundle OpenMP and hard-crash together on macOS. It writes
packed Hamming codes to results/deep_codes_{nbits}_seed{seed}.npz; the faiss-side evaluation
(run_cifar_supervised.py --deep, cifar_pareto_seeds.py) reads them and scores class-mAP through
exactly the same metric path as every other method, so the numbers sit beside the rest.

Usage (with the interpreter that has torch):
    python3 train_deep_hash.py --bits 16 32 64 --seeds 0          # main mAP table
    python3 train_deep_hash.py --bits 64 --seeds 0 1 2            # pareto seed sweep
"""
import argparse
import os
import pickle
import tarfile

import numpy as np
import torch
import torch.nn as nn

CIFAR_DIR = "data/cifar-10-batches-py"


# --- data: copied (not imported) from run_cifar_supervised.py to keep faiss out of this process
def load_labels(data_dir="data"):
    d = os.path.join(data_dir, "cifar-10-batches-py")
    if not os.path.isdir(d):
        tgz = os.path.join(data_dir, "cifar-10-python.tar.gz")
        with tarfile.open(tgz) as t:
            t.extractall(data_dir)
    y = []
    for b in ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4",
              "data_batch_5", "test_batch"]:
        with open(os.path.join(d, b), "rb") as f:
            y += list(pickle.load(f, encoding="bytes")[b"labels"])
    return np.asarray(y, dtype=np.int64)


def cnn_features(path="data/cifar_cnn_feats.npz"):
    if not os.path.exists(path):
        raise SystemExit("CNN features not found. Run `python extract_cnn_features.py` first.")
    return np.load(path)["X"].astype(np.float32)


def split(y, n_query_per_class=100, n_train=5000, seed=0):
    """Identical to run_cifar_supervised.split so the codes align with the faiss-side metric."""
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


# --- the deep hash head and the DPSH objective
class HashHead(nn.Module):
    """A small MLP hash head over fixed features: 512 -> 512 -> nbits. The continuous output u is
    binarised by its sign; the quantisation penalty in the loss pulls u towards the hypercube."""
    def __init__(self, d_in, nbits):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Linear(512, nbits),
        )

    def forward(self, x):
        return self.net(x)


def dpsh_loss(u, y, eta):
    """DPSH: pairwise maximum-likelihood over same/different-class pairs, plus a quantisation
    penalty. theta_ij = 0.5 u_i.u_j; the Bernoulli likelihood of s_ij is sigma(theta_ij), giving
    the per-pair negative log-likelihood log(1+exp(theta)) - s*theta (numerically stabilised)."""
    s = (y[:, None] == y[None, :]).float()                  # same-class similarity in {0,1}
    theta = 0.5 * (u @ u.t())
    nll = torch.clamp(theta, min=0) - s * theta + torch.log1p(torch.exp(-torch.abs(theta)))
    quant = (u - u.sign()).pow(2).mean()                    # ||u - b||^2, b = sign(u)
    return nll.mean() + eta * quant


def train_one(Xt, yt, nbits, device, epochs=120, bs=1000, lr=1e-3, eta=0.1, seed=0):
    torch.manual_seed(seed)
    head = HashHead(Xt.shape[1], nbits).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-5)
    Xt_t = torch.from_numpy(Xt).to(device)
    yt_t = torch.from_numpy(yt).to(device)
    n = Xt.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    head.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if idx.numel() < 4:
                continue
            opt.zero_grad()
            loss = dpsh_loss(head(Xt_t[idx]), yt_t[idx], eta)
            loss.backward()
            opt.step()
        if (ep + 1) % 40 == 0:
            print(f"    [bits={nbits} seed={seed}] epoch {ep+1:3d}  loss={loss.item():.4f}")
    return head


@torch.no_grad()
def encode(head, X, device, bs=4096):
    """Pack sign(head(x)) into uint8 Hamming codes, the same layout np.packbits produces."""
    head.eval()
    bits = []
    for i in range(0, X.shape[0], bs):
        u = head(torch.from_numpy(X[i:i + bs]).to(device))
        bits.append((u > 0).cpu().numpy())
    return np.ascontiguousarray(np.packbits(np.vstack(bits), axis=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    y = load_labels()
    X = cnn_features()
    print(f"[deep] CIFAR-10 ResNet-18 feats X={X.shape}, device={device}")

    for seed in args.seeds:
        q, db, t = split(y, seed=seed)
        # standardise on the TRAINING statistics; apply the same affine to query/db (no leakage).
        mu, sd = X[t].mean(0), X[t].std(0) + 1e-6
        Xt = ((X[t] - mu) / sd).astype(np.float32)
        Xq = ((X[q] - mu) / sd).astype(np.float32)
        Xdb = ((X[db] - mu) / sd).astype(np.float32)
        yt = y[t].astype(np.int64)
        for nbits in args.bits:
            head = train_one(Xt, yt, nbits, device, epochs=args.epochs, seed=seed)
            qc, dc = encode(head, Xq, device), encode(head, Xdb, device)
            out = os.path.join(args.out_dir, f"deep_codes_{nbits}_seed{seed}.npz")
            np.savez(out, qcodes=qc, dbcodes=dc, nbits=nbits, seed=seed,
                     n_query=len(q), n_db=len(db))
            print(f"[deep] wrote {out}  (q={qc.shape}, db={dc.shape})")


if __name__ == "__main__":
    main()
