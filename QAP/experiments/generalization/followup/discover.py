"""Discovery-only block 14 search for shared writes with a distinguishable second destination."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from settings import BATCH, RAW, RESULTS, WORK, load_sae, native, read, write, pilot
from router import load_fit

OUT = HERE/'results'
BLOCK = 14
ROUTER = 4


def inputs():
    docs = [d for d in read(RAW/'positions.json') if d['split']=='discovery']
    passages = {d['doc']:d['text'] for d in read(WORK/'passages.json') if d['split']=='discovery'}
    tokens=[]
    for d in docs:
        text=passages[d['doc']]
        for pos in d['positions']:
            a,b=d['offsets'][pos]
            tokens.append((d['doc'],pos,text[a:b].strip(),text[max(0,a-85):a],text[a:b]))
    return tokens


@torch.inference_mode()
def material():
    torch.set_float32_matmul_precision('highest')
    saes=[load_sae(BLOCK,s,RAW) for s in ('z','u')]
    codes=[torch.cat([sae.codes(x) for x in native('discovery',BLOCK,s,RAW).split(BATCH)]).cpu().numpy()
           for sae,s in zip(saes,('z','u'))]
    a,_=load_fit(BLOCK,ROUTER,RAW)
    return *codes,a.cpu().numpy(),*[F.normalize(sae.D).cpu().numpy() for sae in saes]


def screen():
    h,g,a,_,dec=material()
    tokens=inputs()
    ranks=pd.read_csv(RESULTS/'gemma/validation_pairs.csv.gz').query('block == @BLOCK and router == @ROUTER')
    incoming=ranks.query("direction == 'in'")
    outgoing=ranks.query("direction == 'out'").set_index('feature')
    candidates=[]
    for t in incoming.itertuples():
        w=t.feature
        if min(t.val_n1,t.val_n2)<10: continue
        for r,s in [(t.j1,t.j2),(t.j2,t.j1)]:
            dest=outgoing.loc[r]
            if min(dest.val_n1,dest.val_n2)<10 or w not in (dest.j1,dest.j2): continue
            v=int(dest.j2 if w==dest.j1 else dest.j1)
            ma=(h[:,r]>0)&(h[:,s]==0)
            mb=(h[:,s]>0)&(h[:,r]==0)
            hit_a=ma&(g[:,w]>0)&(g[:,v]>0)
            hit_b=mb&(g[:,w]>0)
            cos=float(dec[w]@dec[v])
            # Rank by repeatable native patterns on the two exclusive read cohorts.
            fractions=[hit_a.sum()/max(1,ma.sum()),hit_b.sum()/max(1,mb.sum())]
            score=min(fractions) if min(hit_a.sum(),hit_b.sum())>=5 and abs(cos)<.5 and a[v,s]==0 else 0.
            candidates.append(dict(r=r,s=s,w=w,v=v,n_a=ma.sum(),n_b=mb.sum(),joint_a=hit_a.sum(),
                                   w_b=hit_b.sum(),cos=cos,sv=a[v,s],score=score))
    table=pd.DataFrame(candidates).sort_values(['score','r','s','w','v'],ascending=[False,True,True,True,True])
    assert len(table)==568
    table.to_csv(OUT/'screen.csv',index=False)
    examples=[]
    for t in table.head(8).itertuples():
        for role,i,code in [('R',t.r,h),('S',t.s,h),('W',t.w,g),('V',t.v,g)]:
            for n in np.argsort(-code[:,i],kind='stable')[:8]:
                doc,pos,token,prefix,raw=tokens[n]
                examples.append(dict(rank=len(examples)//32+1,r=t.r,s=t.s,w=t.w,v=t.v,role=role,
                                     feature=i,doc=doc,pos=pos,prefix=prefix,token=raw,strength=code[n,i]))
    pd.DataFrame(examples).to_csv(OUT/'shortlist_examples.csv',index=False)
    print(table.head(8).to_string(index=False))
    for (rank,role),df in pd.DataFrame(examples).groupby(['rank','role'],sort=False):
        print(rank,role,' '.join(repr(x.strip()) for x in df.token))

if __name__=='__main__':
    screen()
