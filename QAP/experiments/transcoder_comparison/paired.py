"""Paired uncertainty across the 100 test documents, conditional on the saved fits."""
import numpy as np
import pandas as pd
from scipy import sparse

from features import load_final
from graph_metrics import GRAPH, LAYERS, PHASE2, RESULTS, codes_path, load_fit, load_sae, native, pearson_fit, torch
from transcoders import SEED


@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision('highest')
    positions = pd.read_csv(PHASE2/'positions.csv.gz')
    positions = positions[positions.split=='test'].sort_values('row')
    assert np.array_equal(positions.row,np.arange(9600))
    documents = positions.doc.to_numpy()
    assert positions.groupby('doc').size().eq(96).all()
    doc_ids = np.unique(documents)
    rng = np.random.default_rng(SEED+401)
    bootstrap = rng.integers(len(doc_ids),size=(10000,len(doc_ids)))
    summaries = []
    doc_scores = []
    for block in LAYERS:
        u=native('test',block,'u').double()
        z=native('test',block,'z')
        h=torch.from_numpy(sparse.load_npz(codes_path('test',block,'z')).toarray()).cuda().double()
        dec=load_sae(block,'u').D.double()
        model=load_final(block,'tc')
        tc=torch.cat([model.output_center+model.output_scale*(model.codes(x)@model.D+model.bias) for x in z.split(256)])
        def by_document(pred):
            losses=(u-pred).square().mean(dim=1).cpu().numpy()
            return pd.Series(losses,index=documents).groupby(level=0).mean().reindex(doc_ids).to_numpy()
        tc_losses=by_document(tc)
        for budget in (1,4,16):
            values={'transcoder':tc_losses}
            for kind,folder,loader in [('reconstruction',PHASE2,load_fit),('correlation',GRAPH,pearson_fit)]:
                choices=pd.read_csv(folder/'routers.csv')
                index=int(choices[(choices.block==block)&(choices.budget==budget)].iloc[0].router)
                A,b=loader(block,index)
                values[kind]=by_document(b+(h@A.T)@dec)
            for tag,scores in values.items():
                doc_scores.extend(dict(block=block,budget=budget,method=tag,doc=doc,mse=x) for doc,x in zip(doc_ids,scores))
            for left,right in [('correlation','reconstruction'),('transcoder','reconstruction'),('transcoder','correlation')]:
                differences=values[left]-values[right]
                lo,hi=np.quantile(differences[bootstrap].mean(axis=1),[.025,.975])
                summaries.append(dict(block=block,budget=budget,left=left,right=right,documents=len(doc_ids),
                                      positions=len(documents),difference=differences.mean(),lower95=lo,upper95=hi,
                                      replicates=len(bootstrap),seed=SEED+401))
    docs=pd.DataFrame(doc_scores)
    atomic=docs.groupby(['block','budget','method']).mse.mean().unstack()
    published=pd.read_csv(RESULTS/'paired_mse.csv').set_index(['block','budget'])
    for method in atomic:
        np.testing.assert_allclose(atomic[method],published[method+'_test_mse'],atol=1e-9,rtol=1e-7)
    docs.to_csv(RESULTS/'document_mse.csv.gz',index=False)
    pd.DataFrame(summaries).to_csv(RESULTS/'paired_intervals.csv',index=False)


if __name__=='__main__':
    run()
