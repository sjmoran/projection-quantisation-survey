#!/usr/bin/env python3
"""Re-evaluate random signs with ITQ's exact shared threshold-calibration mean."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import faiss
import numpy as np
import pqo_rqs as P

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'pqo'
PROTOCOL = 'shared-calibration-v1'


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shared_calibration(xb, cached_mean, sample_size=100000):
    selection = np.random.RandomState(0).choice(len(xb), min(sample_size, len(xb)), replace=False)
    mean = xb[selection].mean(0).astype(np.float32)
    if not np.array_equal(mean, cached_mean):
        raise ValueError('ITQ cache mean does not match the declared common calibration sample')
    return selection, mean


def hits(ids, gt):
    return np.rint(P.perq(ids, gt) * 10).astype(np.int32).tolist()


def legacy_value(rows, name, param, seed):
    found = [r for r in rows if r['P'] == name and r['param'] == param and int(r['seed']) == seed]
    if len(found) != 1:
        raise ValueError(f'Expected one archived row for {name}/{param}/{seed}')
    return float(found[0]['recall'])


def assert_archive_hits(actual, expected, aggregate):
    np.testing.assert_array_equal(actual, np.rint(expected * 10).astype(np.int32))
    if abs(sum(actual) / (10 * len(actual)) - aggregate) > 1e-12:
        raise ValueError('Reproduced hits disagree with archived CSV aggregate')


def binary_eval(xb, xq, gt, mean, directions, metric, rerank=True):
    codes = P.binary_codes(xb, directions, mean)
    queries = P.binary_codes(xq, directions, mean)
    idx = faiss.IndexBinaryFlat(xb.shape[1]); idx.add(codes)
    native = hits(idx.search(queries, 10)[1], gt)
    result = dict(native_hits=native, native_recall=sum(native)/(10*len(gt)), codes_sha256=digest(codes))
    if rerank:
        ids = idx.search(queries, 100)[1]
        rr = hits(P.rerank(ids, xb, xq, metric), gt)
        result.update(rerank_hits=rr, rerank_recall=sum(rr)/(10*len(gt)))
    return result


def asymmetric_eval(xb, xq, gt, mean, directions, metric, expected_codes_hash):
    projected = (xb - mean) @ directions
    codes = np.ascontiguousarray(np.packbits(projected > 0, axis=1))
    if digest(codes) != expected_codes_hash:
        raise ValueError('Asymmetric scoring changed database signs')
    signs = np.where(projected > 0, 1.0, -1.0).astype(np.float32)
    del projected, codes
    idx = faiss.IndexFlatIP(xb.shape[1]); idx.add(signs)
    del signs
    queries = ((xq - mean) @ directions).astype(np.float32)
    native = hits(idx.search(queries, 10)[1], gt)
    rr = hits(P.rerank(idx.search(queries, 100)[1], xb, xq, metric), gt)
    return dict(native_hits=native, native_recall=sum(native)/(10*len(gt)),
                rerank_hits=rr, rerank_recall=sum(rr)/(10*len(gt)), codes_sha256=expected_codes_hash)


def run(dataset):
    if faiss.__version__ != '1.13.2':
        raise RuntimeError('Archive compatibility specified for FAISS 1.13.2')
    xb, xq, metric = P.load(dataset)
    xq = np.ascontiguousarray(xq[:10000])
    if len(xq) != 10000:
        raise ValueError('Need all 10000 original queries')
    cache_path = OUT / f'itq_{dataset}_seed0.npz'
    cache = np.load(cache_path)
    selection, common_mean = shared_calibration(xb, cache['mu'])
    full_mean = xb.mean(0).astype(np.float32)
    legacy = []
    archives = [cache_path, OUT / f'{dataset}_boot.npz']
    for part in ('rqp', 'rqp2', 'boot'):
        meta_path = OUT / f'{dataset}_{part}.json'
        meta = json.loads(meta_path.read_text())
        for key, value in dict(dataset=dataset, n=len(xb), d=xb.shape[1], nq_rqp=10000,
                               k=10, seeds=list(range(5)), nbits=xb.shape[1], faiss=faiss.__version__).items():
            if meta[key] != value:
                raise ValueError(f'Incompatible archive metadata: {key}')
        archives.append(meta_path)
        if part != 'boot':
            csv_path = OUT / f'{dataset}_{part}.csv'
            legacy += list(csv.DictReader(csv_path.open()))
            archives.append(csv_path)
    print(dataset + ': recomputing exact ground truth', flush=True)
    gt = P.exact_gt(xb, xq, metric)
    faiss.omp_set_num_threads(1)
    metadata = dict(protocol=PROTOCOL, dataset=dataset, n=len(xb), d=xb.shape[1], nq=len(xq), k=10,
                    seeds=list(range(5)), calibration_n=len(selection), faiss_version=faiss.__version__,
                    numpy_version=np.__version__, machine=platform.machine(), search_threads=1,
                    database_sha256=digest(xb), queries_sha256=digest(xq), truth_sha256=digest(gt),
                    selection_sha256=digest(selection), common_mean_sha256=digest(common_mean),
                    cached_itq_mean_sha256=digest(cache['mu']), full_mean_sha256=digest(full_mean),
                    max_abs_mean_difference=float(np.max(np.abs(common_mean-full_mean))),
                    source_hashes={p.name:file_hash(p) for p in (Path(__file__), HERE/'PQO_CALIBRATION_PROTOCOL.md', HERE/'pqo_rqs.py', HERE/'run_benchmark.py')},
                    archive_hashes={p.name:file_hash(p) for p in archives})
    path = OUT / f'calibration_{dataset}.json'
    result = json.loads(path.read_text()) if path.exists() else dict(metadata=metadata, checks={}, rows=[])
    if result['metadata'] != metadata:
        raise ValueError('Existing calibration results have different provenance')
    def save():
        temp=path.with_suffix('.json.tmp'); temp.write_text(json.dumps(result, indent=1)+'\n'); temp.replace(path)
    if not result['checks']:
        boot = np.load(OUT/f'{dataset}_boot.npz')
        print(dataset + ': validating archived seed-zero ITQ and random full-mean hits', flush=True)
        itq = binary_eval(xb,xq,gt,common_mean,cache['W'],metric,rerank=False)
        assert_archive_hits(itq['native_hits'],boot['itq_sym'],legacy_value(legacy,'ITQ','hamming',0))
        random = np.random.RandomState(0).randn(xb.shape[1],xb.shape[1]).astype(np.float32)
        full = binary_eval(xb,xq,gt,full_mean,random,metric,rerank=False)
        assert_archive_hits(full['native_hits'],boot['lshc_sym'],legacy_value(legacy,'LSH-centred','hamming',0))
        zero = binary_eval(xb,xq,gt,None,cache['W'],metric,rerank=False)
        if abs(zero['native_recall']-legacy_value(legacy,'ITQ-zero','hamming',0)) > 1e-12:
            raise ValueError('Cached ITQ-zero does not reproduce its archived CSV')
        result['checks'] = dict(common_mean_matches_cached_itq=True, archived_itq_sym_hits_exact=True,
                               archived_random_fullmean_sym_hits_exact=True, archived_itq_zero_recall_exact=True,
                               itq_seed0_sym=itq, random_fullmean_seed0_sym=full)
        save()
    done={(r['seed'],r['scoring']) for r in result['rows']}
    for seed in range(5):
        directions=np.random.RandomState(seed).randn(xb.shape[1],xb.shape[1]).astype(np.float32)
        for scoring in ('symmetric','asymmetric'):
            if (seed,scoring) in done:
                continue
            start=time.perf_counter()
            if scoring=='symmetric':
                row=binary_eval(xb,xq,gt,common_mean,directions,metric)
            else:
                symmetric=next(r for r in result['rows'] if r['seed']==seed and r['scoring']=='symmetric')
                row=asymmetric_eval(xb,xq,gt,common_mean,directions,metric,symmetric['codes_sha256'])
            oldname='LSH-centred' if scoring=='symmetric' else 'LSH-centred-asym'
            row.update(seed=seed,scoring=scoring,mean_sha256=digest(common_mean),directions_sha256=digest(directions),
                       legacy_fullmean_native=legacy_value(legacy,oldname,'hamming',seed),
                       legacy_fullmean_rerank=legacy_value(legacy,oldname,'rerank100',seed))
            result['rows'].append(row);save()
            print(f'{dataset} seed={seed} {scoring}: recall={row["native_recall"]:.5f} rr={row["rerank_recall"]:.5f}; {time.perf_counter()-start:.1f}s',flush=True)
    print('Completed '+str(path),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,choices=('sift','quora-minilm'))
    run(parser.parse_args().dataset)
