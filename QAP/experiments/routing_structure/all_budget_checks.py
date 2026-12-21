"""Check the completed budget sweep against the published partial sweep and native codes."""
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse

from data import BUDGETS, LAYERS, OUT, RATES, codes_path, pilot, read, write


def compare_on_keys(old, new, keys, columns):
    old=old.set_index(keys)[columns].sort_index()
    new=new.set_index(keys)[columns]
    assert old.index.is_unique and new.index.is_unique
    pd.testing.assert_frame_equal(old,new.loc[old.index],check_dtype=False,check_exact=False,
                                  atol=1e-12,rtol=1e-10)


def verify_extension(source,primary,supported):
    cells={(l,b,bp) for l in LAYERS for b in BUDGETS for bp in RATES}
    group=['block','budget','bp']
    for name,extra in [
        ('deletion_summary.csv',[]),('budget_comparison.csv',['direction']),
        ('tail_summary.csv',['direction','T']),('pair_summary.csv',['direction','cohort']),
        ('pairs.csv.gz',['direction','cohort','feature']),
        ('heatmap_bins.csv.gz',['direction','panel','T','lower']),('tails.csv.gz',['direction','feature','T']),
        ('deletion.csv.gz',['read','write']),('sensitivity.csv',['analysis','metric','direction','T','cohort'])]:
        original=pd.read_csv(OUT/name)
        extended=pd.read_csv(source/name)
        keys=group+extra
        values=[c for c in original if c not in keys]
        if name=='sensitivity.csv':
            assert set(extended.bp.unique())==set(RATES)-{primary}
        elif name in ('budget_comparison.csv','heatmap_bins.csv.gz','tails.csv.gz'):
            assert set(zip(extended.block,extended.budget,extended.bp))=={k for k in cells if k[2]==primary}
        else:
            assert set(zip(extended.block,extended.budget,extended.bp))==cells
        # Prior endpoint rows deliberately omitted joint observations and metrics.
        if name in ('pairs.csv.gz','pair_summary.csv'):
            compare_on_keys(original[original.budget==4],extended,keys,values)
            keep=[c for c in values if c not in ('joint','E','x','y','median_E','median_x','median_y')]
            compare_on_keys(original[original.budget!=4],extended,keys,keep)
        else:
            compare_on_keys(original,extended,keys,values)
        # The two ceiling labels for block 3 identify the same fitted matrix.
        block=extended[extended.block==3]
        left=block[block.budget==4].drop(columns='budget')
        right=block[block.budget==16].drop(columns='budget')
        assert len(left)==len(right)
        compare_on_keys(left,right,[k for k in keys if k!='budget'],values)
    pairs=pd.read_csv(source/'pairs.csv.gz')
    heat=pd.read_csv(source/'heatmap_bins.csv.gz')
    tails=pd.read_csv(source/'tail_summary.csv')
    for l,b,bp in cells:
        level=pairs[(pairs.block==l)&(pairs.budget==b)&(pairs.bp==bp)]
        assert set(zip(level.direction,level.cohort))=={('out','ordinary'),('out','high'),('in','ordinary')}
        level=tails[(tails.block==l)&(tails.budget==b)&(tails.bp==bp)]
        for direction in ('in','out'):
            curve=level[level.direction==direction]
            assert np.array_equal(curve['T'],np.arange(1,1+len(curve))) and len(curve)>=2
    for (l,b),g in heat.groupby(['block','budget']):
        assert set(zip(g.direction,g.panel))=={(d,p) for d in ('in','out') for p in ('raw','corrected','excess')}
    # Recover one supported pair per nonempty block, endpoint, orientation and cohort
    # directly from the frozen test codes, including the validation-defined high cutoff.
    checked=0
    for l in LAYERS:
        codes={s:sparse.load_npz(codes_path('test',l,s)).tocsc() for s in ('z','u')}
        rows=pairs[(pairs.block==l)&(pairs.bp==primary)&(pairs.budget!=4)&pairs.retained]
        for (_,direction,cohort),g in rows.groupby(['budget','direction','cohort']):
            r=g.iloc[0]
            s,d=('z','u') if direction=='out' else ('u','z')
            vals=codes[s][:,int(r.feature)].toarray().ravel()
            focal=vals>0
            if cohort=='high':focal &= vals>=r.high_cutoff
            hits=codes[d][:,[int(r.j1),int(r.j2)]].toarray()[focal]>0
            actual=[focal.sum(),*hits.sum(0),hits.all(1).sum()]
            np.testing.assert_array_equal(actual,[r.n,r.n1,r.n2,r.joint])
            checked+=1
    idx=pd.MultiIndex.from_product([LAYERS,BUDGETS],names=['block','budget'])
    stats=supported.groupby(['block','budget']).E.agg(n='size',q25=lambda s:s.quantile(.25),
          median='median',q75=lambda s:s.quantile(.75),zero=lambda s:(s==0).sum(),one=lambda s:(s==1).sum())
    stats=stats.reindex(idx)
    stats[['n','zero','one']]=stats[['n','zero','one']].fillna(0).astype(int)
    stats.to_csv(source/'exclusivity_summary.csv')
    for b in BUDGETS:
        paths=list((source/'figures'/f'budget_{b}').glob('*.png'))
        assert len(paths)==9
        for p in paths:
            with Image.open(p) as im:im.verify()
    write(source/'verification.json',dict(blocks=LAYERS,budgets=BUDGETS,cutoffs_bp=RATES,primary_bp=primary,
        complete_block_budget_cutoffs=len(cells),native_pair_recounts=checked,figures_verified=27,
        original_overlap_reproduced=True,block3_budget4_and_16_agree=True,
        selection_sha256=pilot.digest(OUT/'selection_lock.json'),neighbor_minimum=10,
        source_sha256={p.name:pilot.digest(p) for p in source.parents[1].glob('*.py')}))
