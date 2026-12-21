"""Shared native reconstruction and Phase 2 graph metrics for the two frozen models."""
import argparse
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from settings import GEMMA, P1, P2, QRAW, QWEN, RAW, RESULTS, ROOT, WIDTH, load_sae, native, pilot, read, write
from data import threshold
from metrics import deletion_table, neighbor_counts, score_pairs, tails
from router import load_fit
from selection import positive_graph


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
    cutoff = threshold(50,len(y))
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
def score(model):
    qwen=model=='qwen'
    raw=QRAW if qwen else RAW
    archive=P2 if qwen else RESULTS/'gemma'
    out=RESULTS/model
    out.mkdir(exist_ok=True)
    choices=pd.read_csv(archive/'routers.csv')
    ranks=pd.read_csv(archive/'validation_pairs.csv.gz').set_index(['block','router','direction','feature']).sort_index()
    counts=pd.read_csv(archive/'training_counts.csv.gz')
    blocks=QWEN if qwen else GEMMA
    assert set(zip(choices.block,choices.budget))=={(b,c) for b in blocks for c in (1,4,16)}
    quality,structure,summaries,exclusivity=[],[],[],[]
    torch.set_float32_matmul_precision('highest')
    if qwen:
        manifest=read(P2/'manifest.json')
        assert manifest['model']==pilot.QWEN and manifest['model']['revision']=='8faed761d45a263340a0528343f099c05c9a4323'
        assert pilot.digest(P1/'frozen_path.json')==manifest['phase1_lock_sha256']
        assert pilot.digest(P2/'selection_lock.json')==manifest['selection_lock_sha256']
        for name,digest in read(P2/'selection_lock.json').items():
            assert pilot.digest(P2/name)==digest
        baseline=pd.read_csv(P2/'mse_checks.csv').set_index(['block','router'])
        snapshot=ROOT/'runs/data/model-hub/models--Qwen--Qwen2.5-1.5B/snapshots'/manifest['model']['revision']
        expected_weights='a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796'
        assert pilot.digest(snapshot/'model.safetensors')==expected_weights
    else:
        for name,digest in read(archive/'selection_lock.json').items():
            assert pilot.digest(archive/name)==digest
        for name,digest in read(raw/'test_native.json').items():
            assert pilot.digest(raw/name)==digest
    for block in blocks:
        codes={}
        for side in ('z','u'):
            path=raw/f'test_{block}_{side}.npy'
            if qwen:
                assert pilot.digest(path)==manifest['native_file_sha256'][path.name]
                assert pilot.digest(raw/f'sae_{block}_{side}.pt')==manifest['saes'][f'{block}_{side}']
            else:
                assert pilot.digest(raw/f'sae_{block}_{side}.pt')==read(out/f'sae_{block}_{side}.json')['sha256']
            target=native('test',block,side,raw).double()
            sae=load_sae(block,side,raw)
            if qwen:
                code=sparse.load_npz(ROOT/f'runs/phase2/test_{block}_{side}.npz').toarray(order='C')
            else:
                code=torch.cat([sae.codes(x.float()) for x in target.split(256)]).cpu().numpy()
            codes[side]=code.T
            latent=torch.as_tensor(code,device='cuda').double()
            dec=sae.D.double()
            pred=sae.center.double()+sae.scale.double()*(latent@dec)
            quality.append(dict(block=block,method='read_sae' if side=='z' else 'write_sae',
                                **measurements(target,pred)))
            if side=='z': h=latent
        for r in choices[choices.block==block].itertuples():
            assert pilot.digest(raw/f'A_{block}_{r.router}.npz')==r.sha256
            A,bias=load_fit(block,r.router,raw)
            assert int(torch.count_nonzero(A))==r.nonzero
            score_row=measurements(target,bias+(h@A.T)@dec)
            quality.append(dict(block=block,method='qap',cap=r.budget,degree=r.degree,**score_row))
            if qwen:
                expected=baseline.loc[block,r.router]
                np.testing.assert_allclose(score_row['mse'],expected.test_mse,atol=1e-10,rtol=1e-9)
            if r.budget==4:
                row,ts,es,mse=graph_metrics(block,r,raw,codes,counts,ranks,h,target,dec,A,bias)
                np.testing.assert_allclose(mse,score_row['mse'],atol=1e-10)
                structure.append(row)
                summaries.extend(ts)
                exclusivity.extend(es)
        print(model,block,'scored',flush=True)
    q=pd.DataFrame(quality)
    g=pd.DataFrame(structure)
    t=pd.concat(summaries,ignore_index=True) if summaries else pd.DataFrame(columns=['T','block','direction','raw','corrected','excess','background','eligible','capable'])
    if qwen:
        ref=pd.read_csv(P2/'tail_summary.csv')
        keys=['block','direction','T']
        cols=['raw','corrected','excess','eligible','capable']
        pd.testing.assert_frame_equal(t.set_index(keys)[cols].sort_index(),
            ref[(ref.bp==50)&(ref.budget==4)].set_index(keys)[cols].sort_index(),
            check_dtype=False,rtol=1e-9,atol=1e-11)
        dr=pd.read_csv(P2/'deletion_summary.csv').query('bp==50 and budget==4').sort_values('block')
        np.testing.assert_allclose(g[['edges','helpful_fraction','mean_deletion']],dr[['edges','positive','mean']],rtol=1e-9,atol=1e-10)
        expected=pd.read_csv(P2/'exclusivity_summary.csv')
        np.testing.assert_array_equal(g.reuse_supported,expected.sort_values('block').n)
        np.testing.assert_allclose(g.median_exclusivity,expected.sort_values('block')['median'],atol=1e-10)
        assert (g.helpful.sum(),g.edges.sum())==(21684,22108)
    totals=dict(model=model,blocks=len(blocks),qap_nmse=q[q.cap==4].nmse.mean(),helpful_fraction=g.helpful.sum()/g.edges.sum() if g.edges.sum() else np.nan,
                helpful_edges=g.helpful.sum(),eligible_edges=g.edges.sum(),corrected_fanout=g.fanout.mean(),
                corrected_reuse=g.reuse.mean(),median_exclusivity=np.median(exclusivity) if exclusivity else np.nan,
                supported_writes=len(exclusivity),nmse_blocks=q[q.cap==4].nmse.count(),
                fanout_blocks=g.fanout.count(),reuse_blocks=g.reuse.count())
    if qwen:
        assert round(100*totals['corrected_fanout'],1)==26.0 and round(100*totals['corrected_reuse'],1)==21.9
    if qwen:
        write(out/'checks.json',dict(model=manifest['model'],weights_sha256=expected_weights,selection_lock_sha256=manifest['selection_lock_sha256'],
            split_fingerprints=manifest['mask_sha256'],verified_selected_cells=len(choices),test_mse_replayed=True,
            both_deletion_signs_checked_where_present=True,phase2_primary_tail_grid_verified=True,
            block_exclusivity_and_support_verified=True))
    else:
        write(out/'checks.json',dict(selection_lock_sha256=pilot.digest(archive/'selection_lock.json'),
            verified_selected_cells=len(choices),native_test_fingerprints=read(raw/'test_native.json'),
            verified_sae_checkpoints=2*len(blocks),both_deletion_signs_checked_where_present=True,
            focal_cutoffs=g.cutoff.tolist(),pair_minimum=10))
    q.to_csv(out/'quality.csv',index=False)
    g.to_csv(out/'structure.csv',index=False)
    t.to_csv(out/'tails.csv',index=False)
    pd.DataFrame([totals]).to_csv(out/'aggregate.csv',index=False)
    choices.to_csv(out/'selections.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=['qwen','gemma'])
    score(parser.parse_args().model)
