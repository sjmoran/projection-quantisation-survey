"""Bit-trie ANN prototype: port of the van Emde Boas / PATRICIA radix-trie family to compact codes.

The sorted code array *is* the trie: a node is a contiguous range of codes sharing a bit prefix.
Search = coarse-to-fine (MSB->LSB) beam descent; at each bit we may follow the matching child and,
at extra "confidence cost" |projected coord|, the sibling. After descent we rerank the surviving
candidates. Unsupervised (random rotation + sign, RaBitQ-style), one knob (beam), no stored float
needed to route -- the headline memory claim vs HNSW.

numpy-only so it runs anywhere (no torch/faiss OpenMP clash on macOS). Same code drops onto the
90M BigANN harness for the real recall@10-vs-memory plot.
"""
import numpy as np


class BitTrieIndex:
    def __init__(self, n_bits=64, seed=0):
        assert n_bits <= 64, "prototype packs into one uint64; use word-array for >64"
        self.b = n_bits
        self.seed = seed

    def fit(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        n, d = X.shape
        rng = np.random.RandomState(self.seed)
        # unsupervised random rotation (RaBitQ's choice); project to b dims
        R = rng.randn(d, self.b).astype(np.float32)
        R, _ = np.linalg.qr(R) if self.b <= d else (R, None)
        P = X @ R                                   # (n, b) projected coords
        # coarse-to-fine: order bit-planes by variance so the MSB is most discriminative (Matryoshka)
        order = np.argsort(-P.var(axis=0))
        self.R = R[:, order]
        P = P[:, order]
        bits = (P > 0).astype(np.uint64)            # sign code
        weights = (np.uint64(1) << np.arange(self.b - 1, -1, -1, dtype=np.uint64))  # MSB first
        codes = bits @ weights                      # (n,) uint64 packed, MSB = highest-variance bit
        order_idx = np.argsort(codes, kind="stable")
        self.codes = codes[order_idx]               # sorted: the implicit trie
        self.docids = order_idx.astype(np.int64)    # leaf -> original id
        self.X = X                                  # kept only for optional float rerank (cold/disk at scale)
        self.n, self.d = n, d
        return self

    def _descend(self, qbits, qconf, beam, depth):
        """Confidence-ordered beam over the sorted codes. Stop at `depth` bits so each surviving
        prefix is still a fat bucket (the coarse-to-fine / anytime property). Returns [lo,hi) ranges."""
        b = self.b
        # each beam entry: (cost, lo, hi, prefix_int, depth)
        state = [(0.0, 0, self.n, 0, 0)]
        for t in range(depth):
            shift = b - t - 1
            nxt = []
            for cost, lo, hi, pre, _ in state:
                # within [lo,hi) all share top-t bits == pre; bit t splits 0s then 1s
                thresh = (pre << (b - t)) | (1 << shift)          # plain Python ints
                m = lo + int(np.searchsorted(self.codes[lo:hi], np.uint64(thresh), "left"))
                qb = int(qbits[t]); c = float(qconf[t])
                left = (lo, m, (pre << 1))            # bit t = 0
                right = (m, hi, (pre << 1) | 1)       # bit t = 1
                for child_bit, (clo, chi, cpre) in ((0, left), (1, right)):
                    if chi <= clo:
                        continue
                    add = 0.0 if child_bit == qb else c   # sibling costs its margin
                    nxt.append((cost + add, clo, chi, cpre, t + 1))
            nxt.sort(key=lambda e: e[0])
            state = nxt[:beam]
        return state

    def query(self, q, topk=10, beam=64, depth=28, rerank="asym"):
        q = np.asarray(q, dtype=np.float32)
        p = q @ self.R
        qbits = (p > 0).astype(int)
        qconf = np.abs(p)
        ranges = self._descend(qbits, qconf, beam, depth)
        cand = np.concatenate([self.docids[lo:hi] for _, lo, hi, _, _ in ranges]) if ranges else np.empty(0, np.int64)
        if cand.size == 0:
            return cand
        if rerank == "float":                         # DiskANN-style: float kept cold for rerank only
            s = self.X[cand] @ q
        else:                                         # asymmetric: float query vs sign code, NO float stored
            shifts = np.arange(self.b - 1, -1, -1, dtype=np.uint64)
            sign = np.where(((self.codes_full(cand)[:, None] >> shifts) & np.uint64(1)) > 0, 1.0, -1.0)
            s = sign @ (q @ self.R)
        return cand[np.argsort(-s)[:topk]]

    def codes_full(self, cand):
        # map original docids back to their packed code (for asym rerank)
        inv = np.empty(self.n, np.int64); inv[self.docids] = np.arange(self.n)
        return self.codes[inv[cand]]

    # ---- honest memory accounting (bytes that must be in RAM to route) ----
    def index_bytes(self):
        return self.codes.nbytes + self.docids.nbytes      # codes + leaf ids (trie is implicit in sort)

    @staticmethod
    def hnsw_bytes(n, d, M=32):
        return n * d * 4 + n * M * 4 * 2                    # float vectors + graph edges (both levels approx)


def _recall_at_k(pred, gt, k=10):
    return np.mean([len(set(p[:k]) & set(g[:k])) / k for p, g in zip(pred, gt)])


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    n, d, nq, K = 100_000, 128, 500, 10
    # clustered data so neighbourhoods are meaningful
    centers = rng.randn(200, d).astype(np.float32) * 4
    X = (centers[rng.randint(0, 200, n)] + rng.randn(n, d).astype(np.float32))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = X[rng.choice(n, nq, replace=False)] + 0.1 * rng.randn(nq, d).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    gt = [np.argsort(-(X @ q))[:K] for q in Q]

    idx = BitTrieIndex(n_bits=64, seed=0).fit(X)
    print(f"N={n} d={d} b=64")
    print(f"  bit-trie index RAM : {idx.index_bytes()/1e6:7.1f} MB  (codes+ids, no float)")
    print(f"  HNSW float+graph   : {BitTrieIndex.hnsw_bytes(n,d)/1e6:7.1f} MB  (estimate, M=32)")
    print(f"  memory ratio       : {BitTrieIndex.hnsw_bytes(n,d)/idx.index_bytes():7.1f}x")
    print("  (route on codes in RAM; rerank=float = DiskANN-style cold float, rerank=asym = no float at all)")
    for depth in (16, 24, 32):
        for beam in (32, 128, 512):
            ncand = []
            def run(rr):
                preds = []
                for q in Q:
                    r = idx.query(q, topk=K, beam=beam, depth=depth, rerank=rr)
                    preds.append(r)
                return preds
            predf = run("float")
            # candidate-set size for this setting (probe one query)
            rr_ranges = idx._descend((Q[0] @ idx.R > 0).astype(int), np.abs(Q[0] @ idx.R), beam, depth)
            nc = int(sum(hi - lo for _, lo, hi, _, _ in rr_ranges))
            rf = _recall_at_k(predf, gt, K)
            ra = _recall_at_k(run("asym"), gt, K)
            print(f"  depth={depth:2d} beam={beam:4d}  cand~{nc:6d}  recall@{K}: float={rf:.3f}  asym={ra:.3f}")
