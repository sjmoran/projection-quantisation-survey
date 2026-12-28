#!/usr/bin/env python3
"""Derived audit: analytical memory sizes and separate HNSW recall departures.
No new experiment or decision rule. --check verifies the generated artifacts.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from pqo_builds_analyse import DS, METHODS, quants, validate_rows

HERE = Path(__file__).resolve().parent


def departures(row):
    r = {m: Fraction(sum(row['per_query_hits'][m]), 10 * row['nq']) for m in METHODS}
    ef = r['f32_scan'] - r['hnsw_f32']
    eq = r['pq_scan'] - r['hnsw_pq']
    assert ef - eq == quants(row)['d_hnsw']
    return ef, eq


def render(rows):
    validate_rows(rows)
    memory, diagnostic, records = [], [], {}
    fs, qs = [], []
    for ds, title, _, n, d in DS:
        m = d // 8
        nlist = int(4 * n ** .5)
        sizes = dict(d=d, m=m, nlist=nlist, pq_centroids_B=4*256*d,
                     adc_one_query_B=4*m*256, adc_batch_2000_B=2000*4*m*256,
                     hnsw_sdc_B=4*m*256**2, ivf_precomputed_B=4*nlist*m*256)
        memory.append(title + ' & ' + str(m) + ' & ' + ' & '.join(
            format(sizes[k]/unit, '.2f') for k, unit in [
                ('pq_centroids_B',1024),('adc_one_query_B',1024),
                ('adc_batch_2000_B',1024**2),('hnsw_sdc_B',1024**2),
                ('ivf_precomputed_B',1024**2)]) + r' \\')
        records[ds] = dict(memory=sizes, builds=[])
        for row in sorted(rows[ds],key=lambda r:r['seed']):
            ef,eq=departures(row);fs.append(ef);qs.append(eq)
            records[ds]['builds'].append(dict(seed=row['seed'],e_float=float(ef),e_pq=float(eq),delta=float(ef-eq)))
            vals=[row['hnsw_f32'],row['pq_scan'],row['hnsw_pq'],ef,eq,ef-eq]
            diagnostic.append(title + ' & ' + str(row['seed']) + ' & ' + ' & '.join(
                '$'+format(float(v),'.5f')+'$' for v in vals) + r' \\')
    mem=r'''\begin{table*}[!t]
\centering\footnotesize
\caption{Analytical PQ storage and lookup-table sizes for the measured dimensions ($m=D/8$, eight-bit subquantisers; KiB and MiB use powers of $1024$); these are array sizes, not measured process peaks. Centroids are included in the serialised index; query tables and runtime caches are separate. IVF cache size assumes the conventional residual-L2 precomputed table is enabled.}
\label{tab:pqo_memory_audit}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}l r r r r r r@{}}
\toprule
Data & $m$ & PQ centroids & ADC/query & ADC/$2{,}000$ queries & HNSW SDC & IVF cache \\
 & & KiB & KiB & MiB & MiB & MiB \\
\midrule
'''+ '\n'.join(memory)+r'''
\bottomrule
\end{tabular}
\end{table*}
'''
    diag=r'''\begin{table*}[!t]
\centering\footnotesize
\caption{Separate departures from exhaustive-scan recall in the nine builds. $e_f=1-R_{H,f}$ and $e_q=R_{S,q}-R_{H,q}$; the same-code loss test checks $\Delta=e_f-e_q$, and a small $\Delta$ alone does not bound either departure. Negative $e_q$ means the approximate search happened to retrieve more exact neighbours than the exhaustive quantised ranking; that ranking is not a universal ceiling on recall against the float32 ground truth.}
\label{tab:pqo_hnsw_departures}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}l r r r r r r r@{}}
\toprule
Data & Seed & $R_{H,f}$ & $R_{S,q}$ & $R_{H,q}$ & $e_f$ & $e_q$ & $\Delta$ \\
\midrule
'''+ '\n'.join(diagnostic)+r'''
\bottomrule
\end{tabular}
\end{table*}
'''
    macros=[]
    for label,value in [('FloatDepartureMax',max(fs)),('PqDepartureMin',min(qs)),('PqDepartureMax',max(qs))]:
        macros.append(r'\newcommand{\audit'+label+'}{'+format(float(value),'.5f')+'}')
    return {'pqo_memory_audit.tex':mem,'pqo_hnsw_departures.tex':diag,
            'pqo_review_numbers.tex':'\n'.join(macros)+'\n',
            'pqo_review_audit.json':json.dumps(records,indent=2,sort_keys=True)+'\n'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    rows={ds:json.loads((HERE/'results'/'pqo'/('builds_matched_'+ds+'.json')).read_text()) for ds,*_ in DS}
    for name,content in render(rows).items():
        p=HERE.parent/'supp'/name
        if args.check:
            if not p.exists() or p.read_text()!=content: raise SystemExit('Stale artifact: '+str(p))
        else: p.write_text(content)
    print('PASS: memory arithmetic and all nine HNSW decompositions verified' if args.check else 'Wrote four review-audit artifacts')

if __name__=='__main__': main()
