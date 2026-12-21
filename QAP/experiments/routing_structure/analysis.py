"""Run the scheduled Phase 2 cells, with a complete budget-4 cell first."""
from collections import defaultdict
from time import monotonic
import unittest

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from data import BUDGETS, LAYERS, N, OUT, PHASE1, RATES, SIDES, codes_path, load_sae, pilot, read, threshold, write
from common import native
from selection import ORIENTATIONS, freeze, positive_graph
from router import load_fit
from metrics import compact, deletion_table, heat_bins, neighbor_counts, score_pairs, tails


def adjacent(bp):
    return [rate for rate in RATES if abs(RATES.index(bp)-RATES.index(rate))==1]


def add(target,name,frame,**keys):
    target[name].append(frame.assign(**keys))


def pair_summary(frame):
    supported=frame[frame.retained]
    return dict(eligible=len(frame),capable=int((frame.degree>=2).sum()),selectable=int((frame.j1>=0).sum()),
                supported=len(supported),median_E=supported.E.median() if len(supported) else np.nan,
                median_x=supported.x.median() if len(supported) else np.nan,
                median_y=supported.y.median() if len(supported) else np.nan)


@torch.inference_mode()
def run(expanded=False, *, selections=OUT, destination=None, fit_loader=load_fit, graph_loader=positive_graph,
        compare_historical=True):
    import test_phase2
    tests=unittest.defaultTestLoader.loadTestsFromModule(test_phase2)
    test_count=tests.countTestCases()
    if not unittest.TextTestRunner(verbosity=1).run(tests).wasSuccessful():raise RuntimeError('Unit tests failed')
    if destination is None:
        destination = OUT/'all_budgets' if expanded else OUT
    destination.mkdir(exist_ok=True)
    start=monotonic()
    primary=read(OUT/'gate.json')['primary_bp']
    assert primary in RATES
    if not (selections/'selection_lock.json').exists():
        freeze()
    frozen=read(selections/'selection_lock.json')
    assert all(pilot.digest(selections/key)==value for key,value in frozen.items())
    timing=[dict(stage='load or freeze discovery selections, ranks and cutoffs',seconds=monotonic()-start)]
    choices=pd.read_csv(selections/'routers.csv')
    candidates=pd.read_csv(selections/'candidates.csv')
    assert set(zip(choices.block,choices.budget))=={(l,b) for l in LAYERS for b in BUDGETS}
    for r in choices.itertuples():
        ok=candidates[(candidates.block==r.block)&(candidates.degree<=r.budget)]
        assert r.router==ok.sort_values(['validation_mse','degree','router']).iloc[0].router
    rankings=pd.read_csv(selections/'validation_pairs.csv.gz').set_index(['block','router','direction','feature']).sort_index()
    high=pd.read_csv(OUT/'high_cutoffs.csv',float_precision='round_trip')
    training=pd.read_csv(OUT/'training_counts.csv.gz')
    historical=pd.read_csv(PHASE1/'curves.csv',float_precision='round_trip')
    saved_sweep=pd.read_csv(PHASE1/'budget_sweep.csv') if compare_historical else pd.DataFrame()
    for r in saved_sweep.itertuples():
        if r.budget in BUDGETS:
            m=choices[(choices.block==r.layer)&(choices.budget==r.budget)].iloc[0]
            assert m.router==r.fit_index and np.isclose(m.validation_mse,r.discovery_mse,rtol=1e-9,atol=1e-10)
    out=defaultdict(list)
    confirms=[]
    for layer in LAYERS:
        codes={side:sparse.load_npz(codes_path('test',layer,side)).toarray(order='F').T for side in SIDES}
        counts={s:training[(training.block==layer)&(training.side==s)].sort_values('feature') for s in SIDES}
        alive={s:counts[s].train_count.to_numpy()>0 for s in SIDES}
        freq={s:counts[s].test_count.to_numpy() for s in SIDES}
        for side in SIDES:np.testing.assert_array_equal(freq[side],(codes[side]>0).sum(1))
        y=native('test',layer,'u').double()
        h=torch.from_numpy(codes['z'].T.copy(order='C')).cuda().double()
        decoder=load_sae(layer,'u').D.double()
        deletion_cache={}; graph_cache={}
        for budget in (4,1,16):
            stage=monotonic()
            choice=choices[(choices.block==layer)&(choices.budget==budget)].iloc[0]
            index=int(choice.router)
            base=dict(block=layer,budget=budget,router=index,realized_degree=choice.degree)
            detailed = expanded or budget == 4
            rates=[primary]+(adjacent(primary) if detailed else [])
            deletion_start=monotonic()
            if index not in deletion_cache:
                A,bias=fit_loader(layer,index)
                edges,observed=deletion_table(h,y,decoder,A,bias,alive['z']&(freq['z']>0),alive['u'])
                check=dict(block=layer,router=index,test_mse=observed)
                if compare_historical:
                    ref=historical[historical.layer==layer].iloc[index]
                    np.testing.assert_allclose(observed,ref.test_mse,atol=1e-10,rtol=1e-9)
                    check['phase1_mse']=ref.test_mse
                confirms.append(check)
                deletion_cache[index]=edges
            for bp in rates:
                key=dict(**base,bp=bp)
                edge=deletion_cache[index]
                selected=edge[edge.source_support>=threshold(bp)]
                add(out,'deletion',selected,**key)
                out['deletion_summary'].append(dict(**key,edges=len(selected),sources=selected.read.nunique(),
                     mean=selected.D.mean(),median=selected.D.median(),positive=(selected.D>0).mean()))
            timing.append(dict(stage=f'deletion block {layer} budget {budget}',seconds=monotonic()-deletion_start))
            for direction in ORIENTATIONS:
                orientation_start=monotonic()
                s,d=('z','u') if direction=='out' else ('u','z')
                ranks=rankings.loc[(layer,index,direction)]
                if (index,direction) not in graph_cache:
                    graph=graph_loader(layer,index,alive[d],direction)
                    k=neighbor_counts(graph,codes[d])
                    degrees=np.diff(graph.indptr)
                    for f in np.unique([0,np.argmax(degrees),np.argmin(degrees)]):
                        ids=graph.indices[graph.indptr[f]:graph.indptr[f+1]]
                        direct=(codes[d][ids]>0).sum(0)
                        np.testing.assert_array_equal(k.getrow(f).toarray()[0],direct)
                    graph_cache[index,direction]=k,degrees
                k,degrees=graph_cache[index,direction]
                np.testing.assert_array_equal(ranks.degree.to_numpy(),degrees)
                cutoff=high[high.block==layer].sort_values('feature').cutoff.to_numpy()
                for bp in rates:
                    key=dict(**base,bp=bp,direction=direction)
                    features=np.flatnonzero(alive[s] & (freq[s]>=threshold(bp)))
                    pair=score_pairs(ranks,features,codes[s],codes[d],None,threshold(bp),detailed)
                    if direction=='in':pair[['x','y']]=np.nan
                    else:pair['E']=np.nan
                    add(out,'pairs',pair,**key,cohort='ordinary')
                    ps=pair_summary(pair)
                    metrics=compact(k,codes[s],features,degrees)
                    if detailed:
                        detail,summary,matrices=tails(k,codes[s],features,degrees)
                        t2=summary[summary['T']==2].iloc[0]
                        for stat,value in metrics.items():
                            np.testing.assert_allclose(t2[stat],value,atol=1e-12,equal_nan=True)
                        add(out,'tail_summary',summary,**key)
                        if bp==primary:
                            add(out,'tails',detail,**key)
                            add(out,'heatmap_bins',heat_bins(*matrices),**key)
                        if direction=='out':
                            upper=score_pairs(ranks,features,codes[s],codes[d],cutoff,threshold(bp),True)
                            upper['E']=np.nan
                            upper['high_cutoff']=cutoff[features]
                            np.testing.assert_array_equal(upper[['j1','j2']],pair[['j1','j2']])
                            assert (~upper.retained | pair.retained).all()
                            add(out,'pairs',upper,**key,cohort='high')
                            matched=pair[upper.retained]
                            for label,group in [('high',upper),('ordinary_on_high_survivors',matched)]:
                                out['pair_summary'].append(dict(**key,cohort=label,**pair_summary(group)))
                    out['pair_summary'].append(dict(**key,cohort='ordinary',**ps))
                    if bp==primary:
                        row=dict(**key,**metrics,selectable=ps['selectable'],supported=ps['supported'])
                        for stat in ('capable','selectable','supported'):
                            row[stat+'_fraction']=row[stat]/row['eligible']
                        row['selectable_among_capable']=row['selectable']/row['capable'] if row['capable'] else np.nan
                        row['supported_among_selectable']=row['supported']/row['selectable'] if row['selectable'] else np.nan
                        out['budget_comparison'].append(row)
                timing.append(dict(stage=f'tails and pairs {direction} block {layer} budget {budget}',seconds=monotonic()-orientation_start))
            timing.append(dict(stage=f'block {layer} budget {budget}',seconds=monotonic()-stage))
            print('Verified cell',layer,budget,flush=True)
            if layer==LAYERS[0] and budget==4:
                assert all(len(out[name]) for name in ('deletion','pairs','tails','heatmap_bins','budget_comparison'))
                print('Complete budget-4 smoke cell passed',flush=True)
    large={'deletion','pairs','heatmap_bins','tails'}
    for name,parts in out.items():
        frame=pd.concat(parts,ignore_index=True) if isinstance(parts[0],pd.DataFrame) else pd.DataFrame(parts)
        frame.to_csv(destination/(name+('.csv.gz' if name in large else '.csv')),index=False)
    pd.DataFrame(confirms).to_csv(destination/'mse_checks.csv',index=False)
    pd.DataFrame(timing).to_csv(destination/'runtime.csv',index=False)
    write(destination/'analysis_lock.json',dict(primary_bp=primary,detailed_budgets=list(BUDGETS) if expanded else [4],selection_lock_sha256=pilot.digest(selections/'selection_lock.json'),
         elapsed_seconds=monotonic()-start,smoke_block=LAYERS[0],smoke_budget=4,unit_tests=test_count))
