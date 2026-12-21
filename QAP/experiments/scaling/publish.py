"""Release immutable, independently verifiable review/source/checkpoint snapshots."""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import *


TABLES=('quality.csv','structure.csv','activity.csv','exclusivity.csv','tails.csv','candidates.csv',
        'routers.csv','validation_pairs.csv.gz','training_counts.csv.gz','selection_lock.json','complete.json')

def reference():
    s=pd.read_csv(REF/'aggregate.csv').iloc[0]
    assert (s.helpful_edges,s.eligible_edges)==(21684,22108)
    assert [round(s[k],4) for k in ('qap_nmse','corrected_fanout','corrected_reuse','median_exclusivity')]==[.7225,.2597,.2186,.4180]
    return s

def report(dest,done,blocks=OUT):
    ref=reference()
    rq=pd.read_csv(REF/'quality.csv').query("method=='qap'")
    fields=['qap_nmse','helpful_fraction','corrected_fanout','corrected_reuse','median_exclusivity','supported_writes']
    rows=[['1.5B',*[ref[k] for k in fields]]]
    q=pd.DataFrame(columns=rq.columns)
    sensitivity=[]
    if done:
        def joined(name):return pd.concat([pd.read_csv(blocks/str(b)/name) for b in done],ignore_index=True)
        q=joined('quality.csv').query("method=='qap'")
        assert (q['sample']=='matched').all()
        structure=joined('structure.csv')
        exclusivity=joined('exclusivity.csv')
        for sample in ('expanded','matched'):
            g=structure[structure['sample']==sample]
            e=exclusivity.loc[exclusivity['sample']==sample,'exclusivity']
            edges=g.edges.sum()
            helpful=g.helpful.sum()
            stats=[helpful/edges if edges else np.nan,g.fanout.mean(),g.reuse.mean(),e.median(),len(e)]
            sensitivity.append(dict(sample=sample,positions=int(g.positions.iloc[0]),blocks=len(g),
                       edges=int(edges),helpful=int(helpful),**dict(zip(fields[1:],stats))))
            if sample=='expanded':
                rows.append(['7B',q.query('cap==4').nmse.mean(),*stats])
        activity=joined('activity.csv')
        activity.to_csv(dest/'support_by_sample.csv',index=False)
    else:
        rows.append(['7B']+[np.nan]*6)
        pd.DataFrame(columns=['block','side','sample','positions','eligible','capable','active_event_coverage',
                              'train_dead','test_unobserved','supported_pairs']).to_csv(dest/'support_by_sample.csv',index=False)
    pd.DataFrame(sensitivity,columns=['sample','positions','blocks','edges','helpful',*fields[1:]]).to_csv(dest/'structural_sensitivity.csv',index=False)
    table=pd.DataFrame(rows,columns=['model',*fields])
    table['reconstruction_positions']=9600
    table['structural_positions']=[9600,22500]
    table.to_csv(dest/'comparison.csv',index=False)
    fig,axs=plt.subplots(2,3,figsize=(11,6.5),layout='constrained')
    for b,ax in zip(LAYERS,axs.flat):
        for name,d,marker in [('1.5B',rq,'o'),('7B',q,'s')]:
            part=d[d.block==b].sort_values('cap')
            ax.plot(part.degree,part.nmse,marker=marker,label=name)
            for (x,y),rep in part.groupby(['degree','nmse']):
                ax.annotate('/'.join(str(int(i)) for i in rep.cap),(x,y),xytext=(0,5 if name=='1.5B' else -11),textcoords='offset points',fontsize=8)
        ax.set(title=f'Block {b}',xlabel='Realized out-degree',ylabel='Test NMSE')
        ax.margins(.15,.2)
    axs.flat[0].legend()
    fig.savefig(dest/'depth.png',dpi=140)
    plt.close(fig)
    lines=['# Phase 6 Qwen MLP comparison','',f'7B coverage: {len(done)}/6 scored blocks. Reference coverage: 6/6. Completed block IDs: {done}.','',
           '| Model | Cap-4 NMSE | Helpful fraction | Fan-out | Reuse | Exclusivity | Supported writes |','|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| '+' | '.join([row[0]]+['unavailable' if pd.isna(x) else f'{x:.4f}' for x in row[1:-1]]+[str(row[-1])])+' |')
    lines.extend(['','The primary table uses the original 9,600 tokens for all reconstruction. Structural columns use 9,600 tokens for 1.5B and 22,500 tokens for 7B. Both samples use absolute minima of 48 focal firings and 10 per selected neighbor.'])
    if done:
        lines.extend(['','### 7B structural sensitivity at cap 4','',
            '| Sample | Tokens | Helpful / eligible edges | Corrected fan-out | Corrected reuse | Exclusivity | Supported writes |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        for r in sensitivity:
            vals=['unavailable' if pd.isna(r[k]) else f'{r[k]:.4f}' for k in ('corrected_fanout','corrected_reuse','median_exclusivity')]
            lines.append('| '+' | '.join([r['sample'],str(r['positions']),f"{r['helpful']:,} / {r['edges']:,}",*vals,str(r['supported_writes'])])+' |')
        lines.extend(['','[Block and dictionary support for both samples](support_by_sample.csv) includes eligible and capable feature counts, the fraction of activation events represented, training-dead features, features unseen in each test sample and supported pairs. The samples share 100 documents and all 9,600 matched tokens. Their differences measure sensitivity to increasing within-document sampling.'])
        lines+=['','| 7B sample | Side | Eligible | Capable | Activation events covered | Training-dead | Unseen in sample | Supported pairs |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for (sample,side),part in activity.groupby(['sample','side']):
            events=part.active_events.sum()
            coverage=f'{part.eligible_events.sum()/events:.1%}' if events else 'unavailable'
            lines.append(f'| {sample} | {"read" if side=="z" else "write"} | {part.eligible.sum():,} | {part.capable.sum():,} | {coverage} | {part.train_dead.sum():,} | {part.test_unobserved.sum():,} | {part.supported_pairs.sum():,} |')
        lines+=['','Counts sum block-specific features or pairs. Coverage is the share of positive SAE firings belonging to eligible focal features. Training-dead counts use the single frozen training split.']
        if len(done)==6:
            lines.append(f'The equal-block 7B minus 1.5B NMSE difference was {rows[1][1]-rows[0][1]:+.4f}.')
    lines.extend(['','![Depth comparison](depth.png)','',
        'NMSE uses the native test-coordinate mean. NMSE and capable-feature two-neighbor rates are averaged equally by available block. Helpful deletion pools eligible signed edges. Exclusivity pools supported writes with both validation-ranked neighbors firing at least ten times on write-active test positions.',
        '', 'The top-16 budget covers 0.333% of 4,800 features versus 0.781% of 2,048. Dictionary expansion is 1.339× versus 1.333×. Backbone and dictionary size change together. Block activity tables include realized sparsity and training-dead features. A positive deletion effect refers to the predictor.',
        '', 'Partial rows describe only completed blocks. The completion record in status.json identifies any missing blocks.'])
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n')

def publish(status,cache=False):
    done=[b for b in LAYERS if (OUT/str(b)/'complete.json').is_file()]
    report(OUT,done)
    write(OUT/'status.json',dict(status=status,done=done,missing=[b for b in LAYERS if b not in done]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Recompute the scaling comparison from saved block tables.")
    parser.add_argument("output", type=Path)
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=False)
    saved = HERE/'results'
    report(directory, read(saved/'status.json')['done'], saved/'blocks')
