#!/usr/bin/env python3
"""Repeated independent builds of the H1 indexes (design in PQO_BUILDS_PREREG.md, committed before any build).

For each dataset and build seed s: PQ scan, HNSW over float32 and over PQ, IVF over float32 and over PQ (residual codes, the paper's setting).
A build changes the PQ training sample and k-means seed, the IVF training sample and k-means seed, and the order vectors are added to HNSW.
Writes results/pqo/builds_matched_<dataset>.json (one row per build, resumable).
The protocol correction is recorded in PQO_BUILDS_CORRECTION.md. Legacy SIFT
results with separately trained codebooks remain in builds_sift.json.

Usage (arm64 python with faiss):  python3 pqo_builds.py --dataset quora-minilm|sift|quora-mxbai [--n N] [--seeds 0,1,2]
"""
import argparse, hashlib, json, os, platform, sys, time
import numpy as np
import faiss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pqo_rqs as P

OUT = os.environ.get("BUILDS_OUT_DIR") or os.path.join(HERE, "results", "pqo")
K = P.K
NQ = 2000
PROTOCOL = "shared-pq-v2"


def recall_ids(I, gt):
    return P.recall(I, gt)


def shared_pq_hnsw(pq, degree=32):
    """Copy a trained scan codebook; HNSW must not train a second quantiser."""
    ix = faiss.IndexHNSWPQ(pq.d, pq.pq.M, degree, pq.pq.nbits, pq.metric_type)
    storage = faiss.downcast_index(ix.storage)
    faiss.copy_array_to_vector(faiss.vector_to_array(pq.pq.centroids), storage.pq.centroids)
    # IndexHNSWPQ.train normally prepares symmetric distances for graph building.
    storage.pq.compute_sdc_table()
    storage.is_trained = True
    ix.is_trained = True
    return ix


def original_ids(ids, perm):
    """Undo insertion order without turning FAISS's missing-id sentinel into a hit."""
    return np.where(ids >= 0, perm[np.clip(ids, 0, len(perm) - 1)], -1)


def query_hits(ids, gt):
    return [len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids[:, :K], gt[:, :K])]


def build_once(xb, xq, gt, seed, pq_m):
    n, d = xb.shape
    faiss.omp_set_num_threads(P.BUILD_THREADS)
    fm = faiss.METRIC_L2
    rec = {"protocol": PROTOCOL, "per_query_hits": {}}
    t0 = time.time()

    def progress(message):
        print(f"seed {seed}: {message} [{time.time() - t0:.1f}s]", flush=True)

    def record(name, ids):
        hits = query_hits(ids, gt)
        rec["per_query_hits"][name] = hits
        rec[name] = sum(hits) / (len(gt) * K)
        progress(f"{name} recall={rec[name]:.5f}")

    # PQ scan
    progress("training the shared PQ codebook")
    pq = faiss.IndexPQ(d, pq_m, 8, fm); pq.pq.cp.seed = 1000 + seed
    pq.train(P.sample(xb, 100000, seed=seed)); pq.add(xb)
    record("pq_scan", pq.search(xq, K)[1])
    scan_codes = faiss.vector_to_array(pq.codes).reshape(n, pq.code_size)
    rec["codebook_sha256"] = hashlib.sha256(faiss.vector_to_array(pq.pq.centroids).tobytes()).hexdigest()
    rec["codes_sha256"] = hashlib.sha256(scan_codes.tobytes()).hexdigest()
    pq.reset()  # retain the trained codebook, release the scan's stored codes
    # Ground truth was computed by the exact float32 scan on these same queries.
    record("f32_scan", gt)
    # HNSW over float32 and PQ, vectors added in a seeded permutation (the graph depends on insertion order)
    perm = np.random.RandomState(500 + seed).permutation(n)
    for name, make in (("hnsw_f32", lambda: faiss.IndexHNSWFlat(d, 32, fm)), ("hnsw_pq", lambda: shared_pq_hnsw(pq))):
        ix = make(); ix.hnsw.efConstruction = 200
        for st in range(0, n, 50000):                      # permuted insertion order without a second copy of the data
            ix.add(np.ascontiguousarray(xb[perm[st:st + 50000]]))
            progress(f"{name} added {min(st + 50000, n)}/{n}")
        if name == "hnsw_pq":
            storage = faiss.downcast_index(ix.storage)
            graph_codes = faiss.rev_swig_ptr(storage.codes.data(), storage.codes.size()).reshape(n, pq.code_size)
            for st in range(0, n, 50000):
                if not np.array_equal(graph_codes[st:st + 50000], scan_codes[perm[st:st + 50000]]):
                    raise RuntimeError("HNSW and scan do not store identical PQ codes")
            rec["same_codes_verified"] = True
            del graph_codes, storage
        ix.hnsw.efSearch = 512
        I = ix.search(xq, K)[1]
        record(name, original_ids(I, perm))
        del ix
    del pq, scan_codes
    # IVF over float32 and PQ (residual), nlist = 4 sqrt(n), nprobe = 128
    nlist = int(4 * np.sqrt(n))
    for name, make in (("ivf_f32", lambda q: faiss.IndexIVFFlat(q, d, nlist, fm)), ("ivf_pq", lambda q: faiss.IndexIVFPQ(q, d, nlist, pq_m, 8, fm))):
        quant = faiss.IndexFlatL2(d); ix = make(quant); ix.cp.seed = 3000 + seed
        if name == "ivf_pq":
            ix.pq.cp.seed = 4000 + seed
        progress(f"training {name}")
        ix.train(P.sample(xb, 200000, seed=seed)); ix.add(xb); ix.nprobe = 128
        record(name, ix.search(xq, K)[1])
        del ix, quant
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("quora-minilm", "sift", "quora-mxbai"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=0, help="smoke test: first n base vectors")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    if len(set(seeds)) != len(seeds) or not set(seeds) <= {0, 1, 2}:
        ap.error("use distinct pre-specified seeds from 0,1,2")
    print(f"{a.dataset}: loading data; protocol={PROTOCOL}", flush=True)
    xb, xq, metric = P.load(a.dataset)
    if a.n:
        xb = xb[:a.n]
    xq = xq[:NQ]
    print(f"{a.dataset}: exact ground truth for {len(xq)} queries", flush=True)
    gt = P.exact_gt(xb, xq, metric)
    n, d = xb.shape
    pq_m = d // 8
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, f"builds_matched_{a.dataset}{'_smoke' if a.n else ''}.json")
    rows = json.load(open(f)) if os.path.exists(f) else []
    if any((r.get("protocol"), r.get("dataset"), r.get("n"), r.get("d"), r.get("nq"), r.get("same_codes_verified"))
           != (PROTOCOL, a.dataset, n, d, len(xq), True) for r in rows):
        raise RuntimeError("existing results do not match this run's protocol or dimensions")
    done = {r["seed"] for r in rows}
    if len(done) != len(rows):
        raise RuntimeError("duplicate build seeds in existing results")
    source_hash = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    for s in seeds:
        if s in done:
            continue
        r = build_once(xb, xq, gt, s, pq_m)
        r.update(dataset=a.dataset, seed=s, n=n, d=d, nq=len(xq), faiss_version=faiss.__version__,
                 numpy_version=np.__version__, machine=platform.machine(), build_threads=P.BUILD_THREADS,
                 runner_sha256=source_hash)
        rows.append(r)
        with open(f + ".tmp", "w") as out:
            json.dump(rows, out, indent=1)
        os.replace(f + ".tmp", f)
        print(f"{a.dataset} seed {s}: " + " ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float) and k != "seconds") + f"  [{r['seconds']}s]", flush=True)


if __name__ == "__main__":
    main()
