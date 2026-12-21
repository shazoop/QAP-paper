"""Freeze discovery-only graph rankings, then reuse Phase 2 evaluation."""
from functools import partial

from correlation import HERE, LAYERS, RESULTS, WEIGHTS, WIDTH, codes_path, np, pd, pilot, read, sparse, torch, write
import analysis
import figures
from common import native, load_sae
from selection import positive_graph, validation_rankings
from router import load_fit

PHASE2=HERE.parent/'routing_structure/results'
GRAPH=RESULTS/'pearson_graph'


def weights(block,index):
    with np.load(WEIGHTS/f'pearson_{block}_{index}.npz') as f:
        return f['out'],f['src'],f['weight']


def pearson_fit(block,index):
    with np.load(WEIGHTS/f'pearson_{block}_{index}.npz') as f:
        a=torch.zeros((WIDTH,WIDTH),device='cuda',dtype=torch.float64)
        a[f['out'],f['src']]=torch.as_tensor(f['weight'],device='cuda')
        return a,torch.as_tensor(f['bias'],device='cuda')


def freeze():
    GRAPH.mkdir(exist_ok=True)
    choices=pd.read_csv(RESULTS/'pearson_selections.csv')
    pool=pd.read_csv(RESULTS/'pearson_candidates.csv')
    counts=pd.read_csv(PHASE2/'training_counts.csv.gz')
    rows=[]
    for block in LAYERS:
        val_r,val_w=((sparse.load_npz(codes_path('discovery',block,s))>0).astype(np.int32) for s in ('z','u'))
        co=(val_r.T@val_w).toarray()
        for r in choices[choices.block==block].drop_duplicates('router').itertuples():
            assert pilot.digest(WEIGHTS/f'pearson_{block}_{r.router}.npz')==r.sha256
            rows.extend(validation_rankings(block,r.router,counts,val_r,val_w,co,partial(positive_graph,weight_loader=weights)))
    pd.DataFrame(rows).to_csv(GRAPH/'validation_pairs.csv.gz',index=False)
    choices.to_csv(GRAPH/'routers.csv',index=False)
    pool.to_csv(GRAPH/'candidates.csv',index=False)
    write(GRAPH/'selection_lock.json',{f:pilot.digest(GRAPH/f) for f in ('routers.csv','candidates.csv','validation_pairs.csv.gz')})


@torch.inference_mode()
def replay():
    choices=pd.read_csv(PHASE2/'routers.csv')
    curves=pd.read_csv(HERE.parent/'reconstruction/results/curves.csv')
    records=[]
    for block in LAYERS:
        dec=load_sae(block,'u').D.double()
        h=torch.from_numpy(sparse.load_npz(codes_path('test',block,'z')).toarray()).cuda().double()
        u=native('test',block,'u').double()
        for r in choices[choices.block==block].itertuples():
            from common import RAW
            assert pilot.digest(RAW/f'A_{block}_{r.router}.npz')==r.sha256
            a,b=load_fit(block,r.router)
            mse=float(((h@a.T)@dec+b-u).square().mean())
            old=curves[curves.layer==block].iloc[r.router].test_mse
            np.testing.assert_allclose(mse,old,rtol=1e-9,atol=1e-10)
            records.append(dict(block=block,budget=r.budget,router=r.router,test_mse=mse,archived_mse=old,
                                degree=r.degree,sha256=r.sha256))
    pd.DataFrame(records).to_csv(RESULTS/'reconstruction_replay.csv',index=False)


def plots():
    bins=pd.read_csv(GRAPH/'heatmap_bins.csv.gz')
    for budget,subset in bins.groupby('budget'):
        folder=GRAPH/f'figures/budget_{budget}'
        folder.mkdir(parents=True,exist_ok=True)
        figures.heatmaps(subset,budget,folder)
    figures.sensitivity(read(PHASE2/'gate.json')['primary_bp'],GRAPH)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--plots', action='store_true')
    if not parser.parse_args().plots:
        torch.set_float32_matmul_precision('highest')
        for f,digest in read(PHASE2/'selection_lock.json').items():
            assert pilot.digest(PHASE2/f)==digest
        freeze()
        replay()
        analysis.run(True,selections=GRAPH,destination=GRAPH,fit_loader=pearson_fit,
                     graph_loader=partial(positive_graph,weight_loader=weights),compare_historical=False)
    plots()
