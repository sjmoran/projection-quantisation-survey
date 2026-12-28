#!/usr/bin/env python3
"""A packed D/8-byte sign code scored by a real-valued query (bead sn-article-template-9rg).

The paper's asymmetric sign code was scored from +-1 float32 vectors (`IndexFlatIP` over `B`), so its stored object was
32 times its nominal D/8 bytes. Here the same ITQ code (seed 0; centred, rotated, sign) is stored as D/8 packed bytes in a
FAISS product-quantiser index whose 256 centroids per 8-dimensional subvector are the +-1 sign patterns. Encoding picks the
nearest centroid, which is the sign vector, and the asymmetric distance table makes the scan rank by sum_i q_i * s_i, exactly the
+-1 inner product. Methods, each measured in its own subprocess so that resident memory is isolated:

  float32      IndexFlatL2 over the vectors
  pq           IndexPQ, m = D/8 subquantisers x 8 bits (D/8 bytes)
  sign_float   ITQ code scored as +-1 float32 vectors (the paper's earlier implementation; nominal D/8 bytes)
  sign_packed  ITQ code packed to D/8 bytes, real-valued query (new)
  sign_hamming ITQ code packed to D/8 bytes, binary query, Hamming distance
  pqm<M>       product quantiser with M subquantisers (to match the stored bytes of another method)

Per method: recall@10 against the exact L2 neighbours, recall with a top-100 re-rank (the shared numpy re-ranker of pqo_rqs.py),
single-thread queries per second (best of 3), serialised bytes per vector, in-memory code bytes per vector, and the resident
set size of the index as a serving process holds it: the index is written to disk and read back in a fresh process, and
the RSS difference (psutil) is divided by the number of vectors. (Measuring the build in place is unreliable: macOS keeps freed
pages in the process, so transients inflate it and reuse of freed pages can hide the index.)
Usage:  python3 pqo_packed.py --dataset quora-minilm|sift|quora-mxbai [--nq 2000]
"""
import argparse, gc, json, os, subprocess, sys, time
import numpy as np
import faiss
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pqo_rqs as P                       # load, exact_gt, recall, rerank, timed, sample, rb.train_itq
import run_benchmark as rb

OUT = os.path.join(HERE, "results", "pqo")
METHODS = ("float32", "pq", "sign_float", "sign_packed", "sign_hamming")
K = P.K


def itq(xb, d, ds):
    """ITQ at D bits, seed 0, trained on a 100k subsample (as in the paper); cached per dataset."""
    f = os.path.join(OUT, f"itq_{ds}_seed0.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["mu"], z["W"]
    mu, W = rb.train_itq(P.sample(xb, 100000), d, seed=0)
    np.savez(f, mu=mu, W=W)
    return mu, W


def sign_centroids(m):
    pat = np.array([[1.0 if (c >> k) & 1 else -1.0 for k in range(8)] for c in range(256)], dtype=np.float32)
    return np.ascontiguousarray(np.tile(pat[None], (m, 1, 1)))


def rss():
    gc.collect()
    return psutil.Process().memory_info().rss


def resident_after_load(path, binary):
    """Fresh process: import, record RSS, load the serialised index, record RSS again. Returns the bytes added."""
    code = ("import os,sys,gc,psutil,faiss;faiss.omp_set_num_threads(1);gc.collect();p=psutil.Process();r0=p.memory_info().rss;"
            f"ix=(faiss.read_index_binary if {binary!r} else faiss.read_index)({path!r});gc.collect();r1=p.memory_info().rss;"
            "print('RSSDELTA',r1-r0,ix.ntotal)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    line = [l for l in out.splitlines() if l.startswith("RSSDELTA")]
    d, n = line[0].split()[1:]
    return int(d) / int(n)


def run_method(ds, method, nq):
    xb, xq, metric = P.load(ds)
    xq = xq[:nq]
    n, d = xb.shape
    m = d // 8
    gt = P.exact_gt(xb, xq, metric)
    faiss.omp_set_num_threads(P.BUILD_THREADS)
    mu = W = None
    if method.startswith("sign"):
        mu, W = itq(xb, d, ds)
    t_build = time.time()
    code_B = None
    if method == "float32":
        ix = faiss.IndexFlatL2(d); ix.add(xb); code_B = 4.0 * d
        q, qb = xq, None
    elif method == "pq":
        ix = faiss.IndexPQ(d, m, 8); ix.train(P.sample(xb)); ix.add(xb); code_B = float(m)
        q = xq
    elif method.startswith("pqm"):                    # product quantiser with m subquantisers, to match another method's stored bytes
        mm = int(method[3:])
        ix = faiss.IndexPQ(d, mm, 8); ix.train(P.sample(xb)); ix.add(xb); code_B = float(mm)
        q = xq
    elif method == "sign_float":
        z = ((xb - mu) @ W).astype(np.float32)
        B = np.where(z > 0, 1.0, -1.0).astype(np.float32); del z
        ix = faiss.IndexFlatIP(d); ix.add(B); del B; code_B = 4.0 * d
        q = ((xq - mu) @ W).astype(np.float32)
    elif method == "sign_packed":
        ix = faiss.IndexPQ(d, m, 8)
        faiss.copy_array_to_vector(sign_centroids(m).ravel(), ix.pq.centroids)
        ix.is_trained = True
        z = ((xb - mu) @ W).astype(np.float32)
        ix.add(z); del z
        code_B = float(m)
        q = ((xq - mu) @ W).astype(np.float32)
    elif method == "sign_hamming":
        ix = faiss.IndexBinaryFlat(d)
        for s in range(0, n, 100000):
            z = (xb[s:s + 100000] - mu) @ W
            ix.add(np.ascontiguousarray(np.packbits(z > 0, axis=1)))
        code_B = d / 8.0
        zq = (xq - mu) @ W
        q = np.ascontiguousarray(np.packbits(zq > 0, axis=1))
    else:
        raise SystemExit(method)
    build_s = time.time() - t_build
    binary = method == "sign_hamming"
    tmp = os.path.join(OUT, f"_tmp_{ds}_{method}.index")
    (faiss.write_index_binary if binary else faiss.write_index)(ix, tmp)
    serialised = os.path.getsize(tmp) / n
    resident = resident_after_load(tmp, binary)
    os.remove(tmp)
    faiss.omp_set_num_threads(1)
    (res, qps) = P.timed(lambda: ix.search(q, K), nq=len(xq))
    I = res[1]
    rec = P.recall(I, gt)
    I100 = ix.search(q, 100)[1]
    rec_rr = P.recall(P.rerank(I100, xb, xq, metric), gt)
    return dict(dataset=ds, method=method, n=n, d=d, nq=len(xq), nominal_B=d / 8.0 if method.startswith("sign") else code_B,
                code_B=code_B, serialised_B=round(serialised, 2), resident_B=round(resident, 2), recall=round(rec, 4),
                recall_rerank100=round(rec_rr, 4), qps=round(qps, 1), build_s=round(build_s, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", default="")
    ap.add_argument("--nq", type=int, default=2000)
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. venv (never overwrites the untagged result)")
    ap.add_argument("--methods", default=",".join(METHODS), help="comma-separated subset or extension (rabitq_scan, rabitq_ivf, faiss_rabitq)")
    a = ap.parse_args()
    if a.method:
        print("RESULT " + json.dumps(run_method(a.dataset, a.method, a.nq)), flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for m in a.methods.split(","):
        out = subprocess.run([sys.executable, __file__, "--dataset", a.dataset, "--method", m, "--nq", str(a.nq)],
                             capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(f"{m}: FAILED\n{out.stderr[-500:]}", flush=True)
            rows.append(dict(dataset=a.dataset, method=m, error=out.stderr[-200:]))
            continue
        r = json.loads(line[0][7:]); rows.append(r)
        print(f"{r['method']:13s} recall {r['recall']:.4f} rerank100 {r['recall_rerank100']:.4f} qps {r['qps']:9.1f} "
              f"serialised {r['serialised_B']:8.1f} B/vec resident {r['resident_B']:8.1f} B/vec (nominal {r['nominal_B']:.0f})", flush=True)
    json.dump(rows, open(os.path.join(OUT, f"packed_{a.dataset}{('_' + a.tag) if a.tag else ''}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
