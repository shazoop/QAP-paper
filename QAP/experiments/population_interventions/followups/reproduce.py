"""Rebuild the equal-edge comparisons from frozen data. Write only to followups/."""
from pathlib import Path
import hashlib
import json
import sys
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=HERE.parent/'results'
RUN=ROOT/'runs/population_interventions'
sys.path.insert(0,str(HERE.parent))
import verify
import scoring

TARGETS={0:(752,2671,94,571413),3:(725,3268,555,1827118),9:(1376,5113,489,668433),
         15:(1174,4399,849,825644),21:(756,2112,29,326857),27:(308,1642,887,893985)}
# Computed directly from the 22,108 saved edge scores, independent of the report.
ANCHORS={'all':(92.27,92.43,.7684,.6307),'inactive':(91.10,91.34,.8707,.7797)}
KEY=['block','read','write']


def digest(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    if not __debug__:
        raise ValueError('Run with assertions enabled')
    audit=dict(blocks={},tables={},statistic_unit='edge',python=platform.python_version(),
               packages={k:version(k) for k in ['numpy','scipy','pandas','torch']},
               input_files={str(p.relative_to(ROOT)):digest(p) for p in OLD.iterdir() if p.is_file()})
    positions=pd.read_csv(OLD/'positions.csv.gz')
    assert positions['row'].tolist()==list(range(9600))
    assert positions.doc.nunique()==100 and (positions.groupby('doc').size()==96).all()
    phase2=ROOT/'experiments/routing_structure/results'
    original=pd.read_csv(phase2/'positions.csv.gz').query("split=='test'").reset_index(drop=True)
    pd.testing.assert_frame_equal(positions,original)
    edges=pd.read_csv(OLD/'eligible_edges.csv',float_precision='round_trip')
    ref=pd.read_csv(phase2/'deletion.csv.gz',float_precision='round_trip').query('budget==4 and bp==50')
    cols=KEY+['router','weight','source_support','D']
    pd.testing.assert_frame_equal(edges[cols].sort_values(KEY).reset_index(drop=True),
        ref[cols].sort_values(KEY).reset_index(drop=True),check_exact=True,check_dtype=False)
    assert len(edges)==22108 and not edges.duplicated(KEY).any()
    audit['phase2_match']=True
    # Calling the read-only function avoids the original CLI's verification.json write.
    verify.main(audit)
    for b,target in TARGETS.items():
        check=audit['blocks'][b]
        check['expected']=dict(zip(['reads','positive','negative','observations'],target))
        assert all(check[k]==v for k,v in check['expected'].items())
    assert audit['total']==dict(reads=5091,edges=22108,deletions=526244,observations=5113450,
                               inactive=4550523,verified_native_projections=5113450)
    # Recover decoder norms for each recipient edge by write ID.
    norms=[]
    for b in TARGETS:
        d=verify.shared.state(b,'u')['D'].numpy().astype(float)
        norms.append(pd.DataFrame(dict(block=b,write=np.arange(len(d)),norm=np.linalg.norm(d,axis=1))))
    joined=edges.merge(pd.concat(norms),on=['block','write'],validate='many_to_one',how='left')
    assert (joined.norm>0).all()
    joined.to_csv(HERE/'metadata.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    # Recompute per-edge scores from positions, then compare against the pooled edge means.
    frames=[]
    for b in TARGETS:
        with np.load(RUN/f'block_{b}/observations.npz') as f:
            frames.append(scoring.score_edges(f,edges[edges.block==b]))
    edge=pd.concat(frames,ignore_index=True)
    blocks,overall,_=scoring.aggregate(edge)
    ref=pd.read_csv(OLD/'overall.csv',float_precision='round_trip')
    cols=['edge_sign','full_sign','edge_error','full_error']
    audit['means']={}
    for name,expected in ANCHORS.items():
        est=overall.set_index('subset').loc[name,cols].to_numpy(float)
        scores=edge.loc[edge.subset==name,cols]
        assert len(scores)==22108
        np.testing.assert_allclose(est,scores.mean().to_numpy(),rtol=0,atol=1e-12)
        for k in cols:
            actual=overall.set_index('subset').at[name,k+'_ci95']
            np.testing.assert_allclose(actual,1.96*scores[k].std(ddof=1)/np.sqrt(len(scores)),rtol=0,atol=1e-12)
        np.testing.assert_allclose(est,ref.set_index('subset').loc[name,cols].to_numpy(float),rtol=0,atol=1e-12)
        assert tuple(round(v,d) for v,d in zip(est,[2,2,4,4]))==expected
        audit['means'][name]=dict(expected=dict(zip(cols,expected)),observed=dict(zip(cols,est)))
    assert not edge.zero_y.sum() and (edge.denominator>0).all()
    assert dict(zip(overall.subset,overall.edges))['inactive']==22108
    assert overall.loc[overall.subset=='inactive','reads'].item()==5091
    audit['zero_responses']=int(edge[edge.subset=='all'].zero_y.sum())
    audit['undefined_errors']=int((edge.denominator==0).sum())
    audit['passed']=True
    print(audit['means'])
    (HERE/'reproduction.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
