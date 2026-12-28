#!/usr/bin/env python3
"""Generate the fixed-topology factorial analysis (stdlib; plots use matplotlib)."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import random
import statistics
from pqo_builds_analyse import percentile

HERE=Path(__file__).resolve().parent
DATASETS=(('sift','SIFT1M subset','Sift',128),('quora-minilm','Quora/MiniLM subset','Mini',384),('quora-mxbai','Quora/mxbai subset','Mxbai',1024))
EFFORTS=(16,64,256,512)
CELLS=('FF','FQ','QF','QQ')
KEYS=('construction_float','construction_pq','interaction')


def contrasts(cells,effort):
    arrays=[cells[f'{cell}_{effort}']['candidate_hits'] for cell in CELLS]
    if len(set(map(len,arrays)))!=1 or not arrays[0]:raise ValueError('Unpaired candidate hits')
    tuples=[(qf-ff,qq-fq,qq-fq-qf+ff) for ff,fq,qf,qq in zip(*arrays)]
    return {k:Fraction(sum(t[i] for t in tuples),10*len(tuples)) for i,k in enumerate(KEYS)},tuples


def bootstrap(tuples,reps=5000):
    counts=Counter(tuples);population=list(counts);weights=list(counts.values())
    rng=random.Random(0);samples={k:[] for k in KEYS};den=10*len(tuples)
    for _ in range(reps):
        a=b=c=0
        for x,y,z in rng.choices(population,weights=weights,k=len(tuples)):
            a+=x;b+=y;c+=z
        for key,v in zip(KEYS,(a,b,c)):samples[key].append(v/den)
    return {k:[percentile(v,.025),percentile(v,.975)] for k,v in samples.items()}


def validate(rows):
    for ds,_,_,d in DATASETS:
        rs=rows[ds]
        if sorted(r['seed'] for r in rs)!=[0,1,2]:raise ValueError('Need all three builds: '+ds)
        for field in ('subset_sha256','database_sha256','queries_sha256','truth_sha256','runner_sha256','protocol_sha256'):
            if len({r[field] for r in rs})!=1:raise ValueError('Inconsistent '+field)
        for field,name in [('runner_sha256','pqo_interactions.py'),('protocol_sha256','PQO_INTERACTION_PROTOCOL.md')]:
            if rs[0][field]!=hashlib.sha256((HERE/name).read_bytes()).hexdigest():raise ValueError('Changed '+name)
        for r in rs:
            if (r['protocol'],r['n'],r['nq'],r['d'],r['faiss_version'])!=('construction-query-v1',100000,1000,d,'1.13.2'):
                raise ValueError('Wrong protocol or shape')
            if not r['levels_identical'] or not r['storage_identical']:raise ValueError('Failed control')
            hashes=r['graph_hashes']
            if hashes['FF']!=hashes['FQ'] or hashes['QF']!=hashes['QQ']:raise ValueError('Topology not held fixed')
            if set(r['cells'])!={f'{c}_{e}' for c in CELLS for e in EFFORTS}:raise ValueError('Missing cell')
            for effort in EFFORTS:
                for first,second in [('FF','QF'),('FQ','QQ')]:
                    left=r['cells'][f'{first}_{effort}'];right=r['cells'][f'{second}_{effort}']
                    if left['index_bytes']!=right['index_bytes'] or left['storage_bytes']!=right['storage_bytes']:
                        raise ValueError('Construction contrast changed serialized query storage')
            for cell in r['cells'].values():
                if not cell['trace_verified']:raise ValueError('Unverified trace')
                for name in ('native_hits','candidate_hits','candidates'):
                    if len(cell[name])!=1000:raise ValueError('Wrong query count')
                for a,b,n in zip(cell['native_hits'],cell['candidate_hits'],cell['candidates']):
                    if not all(isinstance(v,int) for v in (a,b,n)) or not 0<=a<=b<=10 or n<10:
                        raise ValueError('Invalid hits/coverage')
                for name,field in [('native_hits','native_recall'),('candidate_hits','candidate_coverage')]:
                    if abs(sum(cell[name])/10000-cell[field])>1e-12:raise ValueError('Recall mismatch')
                if cell['index_bytes']!=cell['storage_bytes']+cell['graph_bytes']:raise ValueError('Storage accounting mismatch')


def number(x):return f'{float(x):+.4f}'


def render(rows):
    validate(rows)
    summary={'protocol':'construction-query-v1','datasets':{}}
    primary=[];sweep=[];resources=[];macros=[];csvbuf=io.StringIO();writer=csv.writer(csvbuf,lineterminator='\n')
    writer.writerow(['dataset','seed','construction','query_distance','efSearch','native_recall','candidate_coverage','mean_candidates','ndis_per_query','native_ms','index_bytes','storage_bytes','graph_bytes'])
    for ds,title,tag,d in DATASETS:
        rs=sorted(rows[ds],key=lambda r:r['seed']);out=[]
        for row in rs:
            builds={}
            for effort in EFFORTS:
                values,tuples=contrasts(row['cells'],effort)
                builds[str(effort)]={**{k:float(v) for k,v in values.items()},'ci95':bootstrap(tuples)}
            out.append({'seed':row['seed'],'efforts':builds})
            v=builds['64']
            primary.append(title+' & '+str(row['seed'])+' & '+' & '.join(
                '$'+number(v[k])+r'\;['+number(v['ci95'][k][0])+','+number(v['ci95'][k][1])+']$' for k in KEYS)+r' \\')
            for key,cell in sorted(row['cells'].items()):
                writer.writerow([ds,row['seed'],key[0],key[1],cell['effort'],cell['native_recall'],cell['candidate_coverage'],
                                 statistics.mean(cell['candidates']),cell['ndis_per_query'],cell['median_ms_per_query'],
                                 cell['index_bytes'],cell['storage_bytes'],cell['graph_bytes']])
        means={}
        for effort in EFFORTS:
            means[str(effort)]={}
            for cell in CELLS:
                vals=[r['cells'][f'{cell}_{effort}'] for r in rs]
                means[str(effort)][cell]={k:{'mean':statistics.mean(v[k] for v in vals),'min':min(v[k] for v in vals),'max':max(v[k] for v in vals)}
                                        for k in ('candidate_coverage','native_recall','ndis_per_query','median_ms_per_query','index_bytes')}
            sweep.append(title+' & '+str(effort)+' & '+' & '.join(
                f"${means[str(effort)][cell]['native_recall']['mean']:.4f}/{means[str(effort)][cell]['candidate_coverage']['mean']:.4f}$" for cell in CELLS)+r' \\')
        summary['datasets'][ds]={'builds':out,'means':means}
        native_gain=statistics.mean(r['cells']['FQ_64']['native_recall']-r['cells']['QQ_64']['native_recall'] for r in rs)
        resource_values=[statistics.mean(r['build_seconds'][k] for r in rs) for k in ('F','Q')]
        resource_values += [statistics.mean(r['cells'][k+'_64']['index_bytes']/r['n'] for r in rs) for k in ('FF','FQ')]
        latency=[means['64'][k]['median_ms_per_query']['mean'] for k in ('FQ','QQ')]
        distances=[means['64'][k]['ndis_per_query']['mean'] for k in ('FQ','QQ')]
        resource_pairs=[' / '.join(f'{v:.2f}' for v in resource_values[:2]),
                        ' / '.join(f'{v:.2f}' for v in resource_values[2:]),
                        ' / '.join(f'{v:.3f}' for v in latency),
                        ' / '.join(f'{v:.0f}' for v in distances)]
        resources.append(title+' & '+' & '.join(resource_pairs)+' & $'+number(native_gain)+r'$ \\')
        macros.append(r'\newcommand{\cross'+tag+'DistanceRatio}{'+f'{distances[0]/distances[1]:.2f}'+'}')
        macros.append(r'\newcommand{\cross'+tag+'LatencyIncrease}{'+f'{100*(latency[0]/latency[1]-1):.0f}'+'}')
        macros.append(r'\newcommand{\cross'+tag+'PqNativeGain}{'+number(native_gain)+'}')
        for key,suffix in zip(KEYS,('BuildFloat','BuildPq','Interaction')):
            vals=[b['efforts']['64'][key] for b in out]
            for stat,v in [('Mean',statistics.mean(vals)),('Min',min(vals)),('Max',max(vals))]:
                macros.append(r'\newcommand{\cross'+tag+suffix+stat+'}{'+number(v)+'}')
        for cell in CELLS:
            for key,suffix in [('candidate_coverage','Coverage'),('native_recall','Recall')]:
                macros.append(r'\newcommand{\cross'+tag+cell+suffix+'}{'+f'{means["64"][cell][key]["mean"]:.4f}'+'}')
    def table(caption,label,columns,header,body):
        return '\n'.join([r'\begin{table*}[!t]',r'\centering\footnotesize',r'\caption{'+caption+'}',r'\label{'+label+'}',
                          r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{'+columns+'}',r'\toprule',header+r' \\',r'\midrule',
                          *body,r'\bottomrule',r'\end{tabular}',r'\end{table*}',''])
    return {'pqo_interactions_summary.json':json.dumps(summary,indent=2,sort_keys=True)+'\n',
            'pqo_interactions_numbers.tex':'\n'.join(macros)+'\n',
            'pqo_interactions_primary.tex':table(
                r'Graph-construction effects on level-zero candidate coverage, conditional on query distance, at the primary $\mathit{efSearch}=64$ on fixed $100{,}000$-item subsets with $1{,}000$ queries per build: $\Delta\mathrm{cov}_f=\mathrm{cov}(q,f)-\mathrm{cov}(f,f)$, $\Delta\mathrm{cov}_q=\mathrm{cov}(q,q)-\mathrm{cov}(f,q)$ and $\Gamma=\Delta\mathrm{cov}_q-\Delta\mathrm{cov}_f$. Each entry is a point estimate and paired $95\%$ query-bootstrap interval ($5{,}000$ resamples, seed $0$), conditional on that build.',
                'tab:pqo_interactions_primary','@{}l r r r r@{}',r'Data & Seed & $\Delta\mathrm{cov}_f$ & $\Delta\mathrm{cov}_q$ & $\Gamma$',primary),
            'pqo_interactions_sweep.tex':table(
                r'Native recall / level-zero candidate coverage, means of three builds. Cell labels are construction distance followed by query distance: $f$ float32, $q$ PQ. Every build, distance count, latency and stored size is in the released CSV and result files.',
                'tab:pqo_interactions_sweep','@{}l r r r r r@{}',r'Data & $\mathit{efSearch}$ & $ff$ & $fq$ & $qf$ & $qq$',sweep),
            'pqo_interactions_resources.tex':table(
                r'Construction, storage and native query costs, means of three builds. Build and bytes columns give float/PQ values, and both construction policies have the same serialised size within a query representation; native query columns give float-built/PQ-query ($fq$) versus PQ-built/PQ-query ($qq$) values at $\mathit{efSearch}=64$, and the final column is the native PQ-query recall gain from float-built rather than PQ-built topology at that effort. Runtime caches and workspace are additional (Table~\ref{tab:pqo_memory_audit}); build peak RSS is unmeasured.',
                'tab:pqo_interactions_resources','@{}l r r r r r@{}',r'Data & Build $f$/$q$ (s) & $f$/$q$ (B/item) & $fq$/$qq$ (ms) & $fq$/$qq$ distances & Recall gain',resources),
            'pqo_interactions.csv':csvbuf.getvalue()}


def plots(summary):
    import os
    os.environ.setdefault('MPLCONFIGDIR','/tmp/pqo-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
    fig,axes=plt.subplots(1,3,figsize=(7.1,2.05),sharey=True)
    colours=['#2166ac','#b35806']
    for ax,(ds,title,_,_) in zip(axes,DATASETS):
        builds=summary['datasets'][ds]['builds']
        for key,label,colour,marker in zip(KEYS[:2],['Float query distances','PQ query distances'],colours,['o','s']):
            vals=[[b['efforts'][str(e)][key] for b in builds] for e in EFFORTS]
            ax.plot(EFFORTS,[100*statistics.mean(v) for v in vals],label=label,color=colour,marker=marker,ms=3)
            ax.fill_between(EFFORTS,[100*min(v) for v in vals],[100*max(v) for v in vals],color=colour,alpha=.18)
        ax.axhline(0,color='black',lw=.6);ax.axvline(64,color='black',lw=.6,ls=':')
        ax.set_xscale('log',base=2);ax.set_xticks(EFFORTS,labels=[str(e) for e in EFFORTS]);ax.set_title(title.replace(' subset',''),fontsize=9)
        ax.set_xlabel('efSearch');ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('PQ-built − float-built\ncoverage (percentage points)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.55,1.04),ncol=2,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,0,1,.92),pad=.4)
    paths=[]
    target=HERE.parent/'figs'/'pqo_interactions.pdf';fig.savefig(target,bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig);paths.append(target)
    fig,axes=plt.subplots(2,3,figsize=(7.1,4.2))
    styles={'FF':('#333333','o'),'FQ':('#2166ac','s'),'QF':('#4d9221','^'),'QQ':('#b35806','D')}
    for j,(ds,title,_,_) in enumerate(DATASETS):
        means=summary['datasets'][ds]['means']
        for cell,(colour,marker) in styles.items():
            for row,xkey,ykey in [(0,'median_ms_per_query','native_recall'),(1,'ndis_per_query','candidate_coverage')]:
                ax=axes[row,j]
                ax.plot([means[str(e)][cell][xkey]['mean'] for e in EFFORTS],
                        [means[str(e)][cell][ykey]['mean'] for e in EFFORTS],label=cell.lower(),color=colour,marker=marker,ms=3)
                ax.spines[['top','right']].set_visible(False)
        axes[0,j].set_title(title.replace(' subset',''),fontsize=9)
        axes[0,j].set_xlabel('Native latency (ms/query)');axes[1,j].set_xlabel('FAISS distances/query')
    axes[0,0].set_ylabel('Native recall@10');axes[1,0].set_ylabel('Candidate coverage')
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,0,1,.93),pad=.6)
    target=HERE.parent/'figs'/'pqo_interactions_cost.pdf';fig.savefig(target,bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig);paths.append(target)
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    rows={ds:json.loads((HERE/'results'/'pqo'/f'interactions_{ds}.json').read_text()) for ds,*_ in DATASETS}
    files=render(rows)
    for name,content in files.items():
        path=HERE.parent/'supp'/name
        if args.check:
            if not path.exists() or path.read_text()!=content:raise SystemExit('Stale artifact: '+str(path))
        else:path.write_text(content)
    manifest=HERE.parent/'supp'/'pqo_interactions_figures.json'
    source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.check:
        saved=json.loads(manifest.read_text())
        if saved['renderer_sha256']!=source_hash:raise SystemExit('Changed plot renderer')
        for name,digest in saved['figures'].items():
            if hashlib.sha256((HERE.parent/'figs'/name).read_bytes()).hexdigest()!=digest:raise SystemExit('Stale figure '+name)
    else:
        manifest.write_text(json.dumps({'renderer_sha256':source_hash,'figures':plots(json.loads(files['pqo_interactions_summary.json']))},indent=2)+'\n')
    print('PASS: all nine factorial builds, six data artifacts and two figures verified' if args.check else 'Wrote factorial analysis and figures')


if __name__=='__main__':main()
