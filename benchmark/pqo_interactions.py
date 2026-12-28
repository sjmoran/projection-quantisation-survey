#!/usr/bin/env python3
"""Fixed-topology graph construction × query-distance experiment.
Protocol: PQO_INTERACTION_PROTOCOL.md. Requires FAISS 1.13.2 and NumPy.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import faiss
import numpy as np
import pqo_rqs as P
from pqo_builds import shared_pq_hnsw, original_ids, query_hits

HERE = Path(__file__).resolve().parent
PROTOCOL = 'construction-query-v1'
EFFORTS = (16, 64, 256, 512)
VECTOR_FIELDS = ('assign_probas','cum_nneighbor_per_level','levels','offsets','neighbors')
SCALAR_FIELDS = ('entry_point','max_level','efConstruction','efSearch','check_relative_distance','search_bounded_queue')


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def topology_digest(index):
    h=hashlib.sha256()
    for field in VECTOR_FIELDS:
        h.update(faiss.vector_to_array(getattr(index.hnsw,field)).tobytes())
    h.update(str((index.hnsw.entry_point,index.hnsw.max_level)).encode())
    return h.hexdigest()


def copy_topology(source, target):
    """Keep target storage and replace only the complete HNSW topology/configuration."""
    if source.ntotal != target.ntotal or source.d != target.d:
        raise ValueError('Topology swap requires identical item IDs and dimensions')
    for field in VECTOR_FIELDS:
        faiss.copy_array_to_vector(faiss.vector_to_array(getattr(source.hnsw,field)),getattr(target.hnsw,field))
    for field in SCALAR_FIELDS:
        setattr(target.hnsw,field,getattr(source.hnsw,field))
    if topology_digest(source) != topology_digest(target):
        raise AssertionError('Topology copy changed graph')


def traced_search(index, queries, gt_graph, effort):
    """Accept-all callback records scored level-zero candidates, not upper-layer work."""
    index.hnsw.efSearch=effort
    expected_d,expected_i=index.search(queries,10)
    coverage=[]; counts=[]; trace_samples=[]
    for j,query in enumerate(queries):
        seen=set()
        def record(idx):
            seen.add(idx)
            return True
        selector=faiss.PyCallbackIDSelector(record)
        params=faiss.SearchParametersHNSW()
        params.efSearch=effort
        params.check_relative_distance=index.hnsw.check_relative_distance
        params.sel=selector
        d,ids=index.search(query.reshape(1,-1),10,params=params)
        np.testing.assert_array_equal(ids[0],expected_i[j])
        np.testing.assert_allclose(d[0],expected_d[j],rtol=1e-6,atol=1e-6)
        if not set(ids[0]) <= seen:
            raise AssertionError('Returned result missing from traced candidates')
        coverage.append(len(seen.intersection(gt_graph[j])))
        counts.append(len(seen))
        if j<3:
            trace_samples.append(sorted(seen))
    return expected_i,coverage,counts,trace_samples


def evaluate(index, queries, gt, perm, effort):
    index.hnsw.efSearch=effort
    index.search(queries,10)  # warm-up; timing excludes the callback
    times=[]; counters=[]
    for _ in range(3):
        faiss.cvar.hnsw_stats.reset()
        t=time.perf_counter();dist,ids=index.search(queries,10)
        times.append(time.perf_counter()-t)
        counters.append(int(faiss.cvar.hnsw_stats.ndis))
    if len(set(counters))!=1:
        raise AssertionError('Native search work changed between timing repeats')
    inverse=np.argsort(perm)
    traced,coverage,visits,samples=traced_search(index,queries,inverse[gt],effort)
    np.testing.assert_array_equal(traced,ids)
    hits=query_hits(original_ids(ids,perm),gt)
    if any(a>b for a,b in zip(hits,coverage)):
        raise AssertionError('Native recall exceeds candidate coverage')
    size=len(faiss.serialize_index(index))
    storage=faiss.downcast_index(index.storage)
    storage_size=len(faiss.serialize_index(storage))
    return dict(effort=effort, native_hits=hits, candidate_hits=coverage,
                candidates=visits, trace_samples=samples, trace_verified=True,
                native_recall=sum(hits)/(10*len(gt)),candidate_coverage=sum(coverage)/(10*len(gt)),
                native_seconds=times,median_ms_per_query=float(np.median(times))*1000/len(gt),
                ndis_per_query=counters[0]/len(gt),index_bytes=size,
                storage_bytes=storage_size,graph_bytes=size-storage_size)


def run_build(xb,xq,gt,seed):
    faiss.omp_set_num_threads(1)
    n,d=xb.shape
    perm=np.random.RandomState(500+seed).permutation(n)
    ordered=np.ascontiguousarray(xb[perm])
    pq=faiss.IndexPQ(d,d//8,8)
    pq.pq.cp.seed=1000+seed
    start=time.perf_counter()
    pq.train(np.ascontiguousarray(xb[np.random.RandomState(seed).permutation(n)]))
    train_seconds=time.perf_counter()-start
    f=faiss.IndexHNSWFlat(d,32)
    q=shared_pq_hnsw(pq,degree=32)
    build_times={}
    for name,index in [('F',f),('Q',q)]:
        index.hnsw.efConstruction=200
        start=time.perf_counter()
        index.add(ordered)
        build_times[name]=time.perf_counter()-start
        print(f'seed {seed}: built {name} in {build_times[name]:.1f}s',flush=True)
    np.testing.assert_array_equal(faiss.vector_to_array(f.hnsw.levels),faiss.vector_to_array(q.hnsw.levels))
    fq=faiss.clone_index(q);copy_topology(f,fq)
    qf=faiss.clone_index(f);copy_topology(q,qf)
    np.testing.assert_array_equal(faiss.vector_to_array(faiss.downcast_index(q.storage).codes),
                                  faiss.vector_to_array(faiss.downcast_index(fq.storage).codes))
    # Float query configurations must have exactly the same database representation too.
    np.testing.assert_array_equal(faiss.vector_to_array(faiss.downcast_index(f.storage).codes),
                                  faiss.vector_to_array(faiss.downcast_index(qf.storage).codes))
    cells={'FF':f,'FQ':fq,'QF':qf,'QQ':q}
    result=dict(seed=seed,training_seconds=train_seconds,build_seconds=build_times,
                graph_hashes={key:topology_digest(value) for key,value in cells.items()},
                levels_identical=True,storage_identical=True,
                codebook_sha256=digest(faiss.vector_to_array(pq.pq.centroids)),
                codes_sha256=digest(faiss.vector_to_array(faiss.downcast_index(q.storage).codes)),cells={})
    order=list(cells);order=order[seed%4:]+order[:seed%4]
    result['cell_order']=order
    for effort in EFFORTS:
        for key in order:
            row=evaluate(cells[key],xq,gt,perm,effort)
            result['cells'][f'{key}_{effort}']=row
            print(f'seed {seed}: {key} ef={effort} native={row["native_recall"]:.4f} coverage={row["candidate_coverage"]:.4f}',flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,choices=('sift','quora-minilm','quora-mxbai'))
    parser.add_argument('--seeds',default='0,1,2')
    args=parser.parse_args()
    seeds=[int(s) for s in args.seeds.split(',')]
    if len(set(seeds))!=len(seeds) or not set(seeds)<={0,1,2}:parser.error('use distinct seeds 0,1,2')
    if faiss.__version__!='1.13.2':raise RuntimeError('Tracing validated for FAISS 1.13.2 only')
    xb,xq,metric=P.load(args.dataset)
    selection=np.random.RandomState(20261005).choice(len(xb),100000,replace=False)
    xb=np.ascontiguousarray(xb[selection]);xq=np.ascontiguousarray(xq[:1000])
    gt=P.exact_gt(xb,xq,metric)
    metadata=dict(protocol=PROTOCOL,dataset=args.dataset,n=len(xb),d=xb.shape[1],nq=len(xq),
                  faiss_version=faiss.__version__,numpy_version=np.__version__,machine=platform.machine(),
                  subset_sha256=digest(selection),database_sha256=digest(xb),queries_sha256=digest(xq),
                  truth_sha256=digest(gt),runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  protocol_sha256=hashlib.sha256((HERE/'PQO_INTERACTION_PROTOCOL.md').read_bytes()).hexdigest())
    path=HERE/'results'/'pqo'/f'interactions_{args.dataset}.json'
    rows=json.loads(path.read_text()) if path.exists() else []
    for row in rows:
        if any(row.get(k)!=v for k,v in metadata.items()):raise RuntimeError('Existing run metadata mismatch')
    done={r['seed'] for r in rows}
    if len(done)!=len(rows):raise RuntimeError('Duplicate seeds')
    for seed in seeds:
        if seed in done:continue
        row=run_build(xb,xq,gt,seed);row.update(metadata);rows.append(row)
        temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(rows,indent=1)+'\n');temp.replace(path)
        print(f'Saved {args.dataset} seed {seed}',flush=True)


if __name__=='__main__':main()
