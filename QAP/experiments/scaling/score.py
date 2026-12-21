"""Phase 5 reconstruction and cap-4 structure with the 7B dictionary width."""
import numpy as np
import pandas as pd
import torch
from common import *
from metrics import positive_graph, deletion_table, neighbor_counts, score_pairs, tails
from router import load_fit


def measurements(target,prediction):
    variance = float((target-target.mean(0)).square().mean())
    mse = float((prediction-target).square().mean())
    return dict(mse=mse,test_variance=variance,nmse=mse/variance if variance else np.nan,
                positions=len(target),coordinates=target.shape[1])


def graph_metrics(block, r, raw, codes, counts, ranks, h, y, dec, A, bias):
    # Use the exact archived functions for signed deletion and positive-graph activity.
    def weights(layer,index):
        with np.load(raw/f'A_{layer}_{index}.npz') as a:
            return a['out'],a['src'],a['weight']
    alive = {s:counts[(counts.block==block)&(counts.side==s)].sort_values('feature').train_count.to_numpy()>0
             for s in ('z','u')}
    freq = {s:(c>0).sum(1) for s,c in codes.items()}
    cutoff = FOCAL_MINIMUM
    edges,obs = deletion_table(h,y,dec,A,bias,alive['z']&(freq['z']>=cutoff),alive['u'])
    dest,src,_ = weights(block,r.router)
    sample = dict(block=block,router=r.router,degree=r.degree,positions=len(y),cutoff=cutoff,
        edges=len(edges),helpful=int((edges.D>0).sum()),helpful_fraction=(edges.D>0).mean(),
        mean_deletion=edges.D.mean(),connected_reads=len(np.unique(src)),connected_writes=len(np.unique(dest)),
        connected_read_fraction=len(np.unique(src))/WIDTH,connected_write_fraction=len(np.unique(dest))/WIDTH)
    summaries,pairs=[],[]
    for direction,s,d in [('out','z','u'),('in','u','z')]:
        graph=positive_graph(block,r.router,alive[d],direction,weight_loader=weights)
        degrees=np.diff(graph.indptr)
        selected=np.flatnonzero(alive[s]&(freq[s]>=cutoff))
        rankings=ranks.loc[(block,r.router,direction)].sort_index()
        np.testing.assert_array_equal(degrees,rankings.degree.to_numpy())
        tag='fanout' if direction=='out' else 'reuse'
        sample[tag+'_train_alive']=int(alive[s].sum())
        sample[tag+'_test_observed']=int((alive[s]&(freq[s]>0)).sum())
        sample[tag+'_eligible']=len(selected)
        sample[tag+'_capable']=int((degrees[selected]>=2).sum())
        sample[tag+'_supported']=0
        sample[tag]=np.nan
        sample[tag+'_active_events']=int(freq[s].sum())
        sample[tag+'_eligible_events']=int(freq[s][selected].sum())
        sample[tag+'_active_event_coverage']=freq[s][selected].sum()/max(1,freq[s].sum())
        if not len(selected):
            continue
        neighbors=neighbor_counts(graph,codes[d])
        detail,summary,_=tails(neighbors,codes[s],selected,degrees)
        # Phase 2 defines background on all positions, including focal-active positions.
        background=np.zeros(len(summary))
        if len(detail):
            bg=detail.groupby('T').background.sum()/len(selected)
            background[bg.index.to_numpy()-1]=bg
        summary['background']=background
        np.testing.assert_allclose(summary.raw-summary.excess,background,atol=1e-12)
        summaries.append(summary.assign(block=block,direction=direction))
        sample[tag]=summary.loc[summary['T']==2,'corrected'].iloc[0]
        pair=score_pairs(rankings,selected,codes[s],codes[d],None,cutoff,True)
        sample[tag+'_supported']=int(pair.retained.sum())
        if direction=='in':
            pairs.extend(pair.loc[pair.retained,'E'].tolist())
    sample['median_exclusivity']=np.median(pairs) if pairs else np.nan
    return sample,summaries,pairs,obs


@torch.inference_mode()
def score(block,out):
    for name,expected in read(out/'selection_lock.json').items():
        assert digest(out/name)==expected
    choices=pd.read_csv(out/'routers.csv')
    assert set(choices.budget)=={1,4,16} and len(choices)==3
    ranks=pd.read_csv(out/'validation_pairs.csv.gz').set_index(['block','router','direction','feature']).sort_index()
    counts=pd.read_csv(out/'training_counts.csv.gz')
    samples=read(OUT/'test_samples.json')
    matched=np.asarray(samples['matched_rows'],dtype=np.int64)
    full_count=samples['expanded_count']
    assert len(np.unique(matched))==len(matched) and np.all((matched>=0)&(matched<full_count))
    codes,quality,activity={},{},[]
    for side in SIDES:
        target=native('test',block,side)
        assert len(target)==full_count
        sae=load_sae(block,side)
        code=torch.cat([sae.codes(x) for x in target.split(BATCH)])
        codes[side]=code.cpu().numpy().T
        dec=sae.D.double()
        subset=code[matched].double()
        pred=sae.center.double()+sae.scale.double()*(subset@dec)
        quality[side]=dict(block=block,method={'z':'read_sae','u':'write_sae'}[side],sample='matched',
                           **measurements(target[matched].double(),pred))
        del pred,subset,code
    # Reconstruction is evaluated only on the frozen positions, at every cap.
    h=torch.as_tensor(codes['z'][:,matched].T,device='cuda',dtype=torch.float64)
    y=target[matched].double()
    for r in choices.itertuples():
        A,bias=load_fit(block,r.router)
        result=measurements(y,bias+(h@A.T)@dec)
        quality[r.budget]=dict(block=block,method='qap',sample='matched',cap=r.budget,degree=r.degree,**result)
    del h,y
    primary=next(r for r in choices.itertuples() if r.budget==4)
    A,bias=load_fit(block,primary.router)
    structures,summaries,exclusivities=[],[],[]
    for sample,indices in [('matched',matched),('expanded',slice(None))]:
        observed={side:data[:,indices] for side,data in codes.items()}
        h=torch.as_tensor(observed['z'].T,device='cuda',dtype=torch.float64)
        y=target[indices].double()
        row,ts,es,replay=graph_metrics(block,primary,FIT,observed,counts,ranks,h,y,dec,A,bias)
        if sample=='matched':np.testing.assert_allclose(replay,quality[4]['mse'],atol=1e-10)
        structures.append(dict(sample=sample,**row))
        summaries.extend(t.assign(sample=sample) for t in ts)
        exclusivities.extend(dict(sample=sample,exclusivity=e) for e in es)
        for side,tag in [('z','fanout'),('u','reuse')]:
            test_freq=np.count_nonzero(observed[side]>0,axis=1)
            alive=row[tag+'_train_alive']
            avg=test_freq.sum()/len(y)
            activity.append(dict(block=block,side=side,sample=sample,positions=len(y),focal_minimum=FOCAL_MINIMUM,
                   marginal_minimum=10,width=WIDTH,hidden=HIDDEN,expansion=WIDTH/HIDDEN,
                   train_dead=WIDTH-alive,train_dead_fraction=(WIDTH-alive)/WIDTH,
                   test_unobserved=int((test_freq==0).sum()),mean_test_active=avg,test_active_fraction=avg/WIDTH,
                   mean_firings_per_feature=test_freq.mean(),eligible=row[tag+'_eligible'],
                   capable=row[tag+'_capable'],supported_pairs=row[tag+'_supported'],
                   active_events=row[tag+'_active_events'],eligible_events=row[tag+'_eligible_events'],
                   active_event_coverage=row[tag+'_active_event_coverage']))
        del h,y,observed
    pd.DataFrame(structures).to_csv(out/'structure.csv',index=False)
    pd.DataFrame(exclusivities,columns=['sample','exclusivity']).to_csv(out/'exclusivity.csv',index=False)
    tails_table=pd.concat(summaries,ignore_index=True) if summaries else pd.DataFrame(columns=['sample','T','block','direction','corrected','background'])
    tails_table.to_csv(out/'tails.csv',index=False)
    pd.DataFrame(quality.values()).to_csv(out/'quality.csv',index=False)
    pd.DataFrame(activity).to_csv(out/'activity.csv',index=False)
