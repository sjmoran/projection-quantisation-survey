#!/usr/bin/env python3
"""Generate shared-calibration tables, contrasts and provenance checks (stdlib)."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import statistics
from pqo_builds_analyse import percentile

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'/'pqo'
DATASETS=(('sift','SIFT1M','Sift'),('quora-minilm','Quora','Quora'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_interval(left,right,reps=5000):
    if len(left)!=len(right) or not left:
        raise ValueError('Need nonempty paired query arrays')
    delta=[a-b for a,b in zip(left,right)]
    counts=Counter(delta);rng=random.Random(0)
    values=list(counts);weights=list(counts.values());den=10*len(delta)
    samples=[sum(rng.choices(values,weights=weights,k=len(delta)))/den for _ in range(reps)]
    return dict(mean=sum(delta)/den,lo=percentile(samples,.025),hi=percentile(samples,.975))


# Later revisions of a pinned source, each reviewed to leave the calibration path unchanged.
# pqo_rqs.py 85c518... -> 37cde7...: adds --reps2 (timed repetitions for the RQ1/2 sweeps,
# default 2 as before) and reports it in the run metadata; calibration does not call those sweeps.
REVIEWED_SUCCESSORS={'85c51886e2e0e64edbe3b879bbbc05966031af517d0346966f841dd7590334bb':
                     {'37cde7ba594fb9f65bf66656a3ba2188b006ae73c5e43e7906bd5ca0bf2ee276'}}


def validate(result,check_files=True):
    meta=result['metadata']
    if meta['protocol']!='shared-calibration-v1' or meta['nq']!=10000 or meta['seeds']!=list(range(5)):
        raise ValueError('Wrong calibration protocol')
    if meta['common_mean_sha256']!=meta['cached_itq_mean_sha256']:
        raise ValueError('Calibration means differ')
    if check_files:
        for name,digest in meta['source_hashes'].items():
            if sha(HERE/name)!=digest and sha(HERE/name) not in REVIEWED_SUCCESSORS.get(digest,()):raise ValueError('Changed source: '+name)
        for name,digest in meta['archive_hashes'].items():
            if sha(OUT/name)!=digest:raise ValueError('Changed legacy archive: '+name)
    rows=result['rows']
    expected={(s,q) for s in range(5) for q in ('symmetric','asymmetric')}
    if len(rows)!=10 or {(r['seed'],r['scoring']) for r in rows}!=expected:
        raise ValueError('Need all five paired scoring seeds')
    for r in rows:
        if r['mean_sha256']!=meta['common_mean_sha256']:raise ValueError('Row uses another mean')
        for kind in ('native','rerank'):
            hits=r[kind+'_hits']
            if len(hits)!=10000 or any(not isinstance(v,int) or not 0<=v<=10 for v in hits):raise ValueError('Invalid query hits')
            if abs(sum(hits)/100000-r[kind+'_recall'])>1e-12:raise ValueError('Recall mismatch')
    for seed in range(5):
        pair=[r for r in rows if r['seed']==seed]
        if pair[0]['codes_sha256']!=pair[1]['codes_sha256'] or pair[0]['directions_sha256']!=pair[1]['directions_sha256']:
            raise ValueError('Scoring contrast changed codes/directions')
    checks=result['checks']
    for key in ('common_mean_matches_cached_itq','archived_itq_sym_hits_exact','archived_random_fullmean_sym_hits_exact','archived_itq_zero_recall_exact'):
        if checks.get(key) is not True:raise ValueError('Failed provenance check '+key)


def old_values(rows,name,param):
    selected=sorted((r for r in rows if r['P']==name and r['param']==param),key=lambda r:int(r['seed']))
    expected=[0] if name=='PCA-sign' else list(range(5))
    if [int(r['seed']) for r in selected]!=expected:raise ValueError('Missing or duplicate legacy seeds: '+name)
    return [float(r['recall']) for r in selected]


def cell(values):
    avg=statistics.mean(values)
    return f'${avg:.3f}$' if len(values)==1 else f'${avg:.3f} \\pm {statistics.stdev(values):.3f}$'


def render(results):
    order=[]  # second attribution order; kept apart so the original macro file is unchanged
    summary={'protocol':'shared-calibration-v1','datasets':{}}
    macros=[];impact=[];intervals=[];main=[];csvbuf=io.StringIO();writer=csv.writer(csvbuf,lineterminator='\n')
    writer.writerow(['dataset','seed','scoring','selection','common_mean_recall','legacy_full_mean_recall','difference'])
    main_data={}
    for ds,label,tag in DATASETS:
        result=results[ds];validate(result)
        legacy=[]
        for part in ('rqp','rqp2'):
            legacy+=list(csv.DictReader((OUT/f'{ds}_{part}.csv').open()))
        rows=sorted(result['rows'],key=lambda r:(r['seed'],r['scoring']))
        data={}
        def macro(name,value):macros.append(r'\newcommand{\cal'+tag+name+'}{'+value+'}')
        for scoring in ('symmetric','asymmetric'):
            selected=[r for r in rows if r['scoring']==scoring]
            for kind in ('native','rerank'):
                new=[r[kind+'_recall'] for r in selected];old=[r['legacy_fullmean_'+kind] for r in selected]
                differences=[a-b for a,b in zip(new,old)]
                key=scoring+'_'+kind
                data[key]=dict(mean=statistics.mean(new),sd=statistics.stdev(new),legacy_mean=statistics.mean(old),
                               mean_change=statistics.mean(differences),max_abs_change=max(map(abs,differences)))
                for r,a,b in zip(selected,new,old):writer.writerow([ds,r['seed'],scoring,kind,a,b,a-b])
                impact.append(label+' & '+('sym' if scoring=='symmetric' else 'asym')+' & '+('top-10' if kind=='native' else 're-rank')+' & '
                              +f'${statistics.mean(old):.5f}$ & ${statistics.mean(new):.5f}$ & ${statistics.mean(differences):+.5f}$ & ${max(map(abs,differences)):.5f}$'+r' \\')
                suffix=('RandomSym' if scoring=='symmetric' else 'RandomAsym')+('' if kind=='native' else 'Rr')
                macro(suffix,f'{statistics.mean(new):.3f}');macro(suffix+'Sd',f'{statistics.stdev(new):.3f}')
        checks=result['checks'];common0=next(r for r in rows if r['seed']==0 and r['scoring']=='symmetric')['native_hits']
        data['direction_seed0']=paired_interval(checks['itq_seed0_sym']['native_hits'],common0)
        data['calibration_seed0']=paired_interval(common0,checks['random_fullmean_seed0_sym']['native_hits'])
        for key,title,suffix in [('direction_seed0','ITQ $-$ random, shared mean','DirectionSeedZero'),('calibration_seed0','random shared $-$ full mean','CalibrationSeedZero')]:
            ci=data[key];intervals.append(label+' & '+title+f' & ${ci["mean"]:+.5f}$ & $[{ci["lo"]:+.5f},{ci["hi"]:+.5f}]$'+r' \\')
            for statistic,ending in [('mean',''),('lo','Lo'),('hi','Hi')]:macro(suffix+ending,f'{ci[statistic]:.5f}')
        for kind,param,suffix in [('native','hamming','ThresholdShare'),('rerank','rerank100','ThresholdShareRr')]:
            base=statistics.mean(old_values(legacy,'LSH-uncentred',param));itq=statistics.mean(old_values(legacy,'ITQ',param))
            common=data['symmetric_'+kind]['mean']
            if itq==base:raise ValueError('Undefined threshold share')
            share=100*(common-base)/(itq-base)
            data[suffix]=share;macro(suffix,f'{share:.0f}')
            # Other order: change the projection first (uncentred LSH -> ITQ at zero), then the thresholds.
            itq0=statistics.mean(old_values(legacy,'ITQ-zero',param))
            order.append(r'\newcommand{\cal'+tag+suffix+'ProjFirst}{'+f'{100*(itq-itq0)/(itq-base):.0f}'+'}')
            macro('DirectionMean'+('' if kind=='native' else 'Rr'),f'{itq-common:.5f}')
        data['max_abs_calibration_change']=max(data[s+'_'+k]['max_abs_change'] for s in ('symmetric','asymmetric') for k in ('native','rerank'))
        macro('MaxCalibrationChange',f'{data["max_abs_calibration_change"]:.5f}')
        summary['datasets'][ds]=data
        main_data[ds]=(legacy,rows)
    # Preserve the main table's historical row order and label. Only random mean rows change.
    for ds,label,tag in reversed(DATASETS):
        legacy,rows=main_data[ds]
        desc=[('random','zero','sym','LSH-uncentred'),('random','shared','sym',None),('PCA','full','sym','PCA-sign'),
              ('ITQ','zero','sym','ITQ-zero'),('ITQ','shared','sym','ITQ'),('random','shared','asym',None),('ITQ','shared','asym','ITQ-asym')]
        for i,(p,threshold,scoring,name) in enumerate(desc):
            values=[old_values(legacy,name,param) for param in ('hamming','rerank100')] if name else [
                [r[k+'_recall'] for r in rows if r['scoring']==('symmetric' if scoring=='sym' else 'asymmetric')] for k in ('native','rerank')]
            main.append(('Quora' if ds=='quora-minilm' else 'SIFT1M') if i==0 else '')
            main[-1]+=' & '+p+' & '+threshold+' & '+scoring+' & '+' & '.join(cell(v) for v in values)+r' \\'
        tag='Quora' if ds=='quora-minilm' else 'Sift'  # PQ reference row; macros come from pqo_tables.py
        main.append(r' & PQ & -- & asym & $\qtk'+tag+r'PqNo$ & $\qtk'+tag+r'PqRr$ \\')
        main.append(r'\midrule')
    main[-1]=r'\bottomrule'
    def table(caption,label,columns,header,body,wide=True):
        env='table*' if wide else 'table'
        return '\n'.join([r'\begin{'+env+r'}[!t]',r'\centering\footnotesize',r'\caption{'+caption+'}',r'\label{'+label+'}',
                         r'\setlength{\tabcolsep}{'+('3' if wide else '2.5')+'pt}',r'\begin{tabular}{'+columns+'}',r'\toprule',header+r' \\',r'\midrule',*body,
                         r'\bottomrule' if not body or body[-1]!=r'\bottomrule' else '',r'\end{tabular}',r'\end{'+env+'}',''])
    return {
      'pqo_calibration_summary.json':json.dumps(summary,indent=2,sort_keys=True)+'\n',
      'pqo_calibration_numbers.tex':'\n'.join(macros)+'\n',
      'pqo_calibration_order_numbers.tex':'\n'.join(order)+'\n',
      'pqo_calibration.csv':csvbuf.getvalue(),
      'pqo_calibration_impact.tex':table(r'Effect of shared versus full-database calibration for random projections. Full uses the complete-database mean and shared is the ITQ training-sample mean; means use five direction seeds and $10{,}000$ queries on each complete database. The maximum is over seeds; both sets of values are released.',
          'tab:pqo_calibration_impact','@{}l l l r r r r@{}',r'Data & Score & Selection & Full mean & Shared mean & Mean change & Max. absolute change',impact),
      'pqo_calibration_intervals.tex':table(r'Seed-zero symmetric-scoring contrasts with paired $95\%$ query-bootstrap intervals ($5{,}000$ resamples, seed $0$). The ITQ and full-mean random per-query hits reproduce the stored values exactly. Intervals condition on this direction seed and database; they are not intervals over independently sampled corpora or training seeds.',
          'tab:pqo_calibration_intervals','@{}l l r r@{}',r'Data & Contrast & Difference & $95\%$ interval',intervals),
      'pqo_calibration_rqp.tex':table(r'Q1 and Q2: recall@$10$ against exact float neighbours at $D/8$ nominal bytes per vector, exhaustive scan, $10{,}000$ queries, mean $\pm$ s.d. over five seeds. Sign rows use one bit per dimension and the PQ rows asymmetric distances; random and ITQ share one calibration sample, and re-ranking reads the top $100$ from a float store. PCA and PQ rows are single runs, and gaps quoted in the text are computed from unrounded values.',
          'tab:pqo_rqp','@{}l l l l c c@{}',r'Data & $p$ & Mean & Query & Scan only & + re-rank',main,wide=False)
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    results={ds:json.loads((OUT/f'calibration_{ds}.json').read_text()) for ds,_,_ in DATASETS}
    files=render(results)
    for name,content in files.items():
        path=HERE.parent/'supp'/name
        if args.check:
            if not path.exists() or path.read_text()!=content:raise SystemExit('Stale calibration artifact: '+name)
        else:path.write_text(content)
    print('PASS: shared calibration, five seeds per dataset, provenance and seven artifacts verified' if args.check else 'Wrote seven shared-calibration artifacts')


if __name__=='__main__':main()
