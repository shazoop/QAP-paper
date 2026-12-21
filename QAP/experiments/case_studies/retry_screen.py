"""Exploratory screen using the original pairs, new discovery contrasts, and token panels."""
from shared import *
R = OUT/'study_B_retry'
CACHE = ROOT/'runs/phase3/retry'
CACHE.mkdir(parents=True, exist_ok=True)
R.mkdir(exist_ok=True)
def screen():
    df=pd.read_csv(OUT/'candidates.csv').query("direction=='out'")
    wins=json.loads((RAW/'windows.json').read_text())['discovery']
    pos=pd.read_csv(P2/'positions.csv.gz').query("split=='discovery'").reset_index(drop=True)
    tokens=pos.token_id.to_numpy()
    records=[]
    for l in (27,0,3,9,15,21):
        h,g=[codes('discovery',l,s).toarray() for s in ['z','u']]
        a,_=fit(l)
        for p in df.query('block==@l').itertuples():
            r=p.focal; i,k=p.j1,p.j2
            eligible=(p.D1>0 and p.D2>0)
            row=dict(block=l,r=r,w1=i,w2=k,pass_deletion=eligible,test_n=p.n,test_first=p.n1-p.joint,test_second=p.n2-p.joint,test_both=p.joint,test_neither=p.n-p.n1-p.n2+p.joint)
            records.append(row)
            if not eligible:continue
            active=h[:,r]>0
            one=np.where(active&(g[:,i]>0)&(g[:,k]==0))[0]; two=np.where(active&(g[:,k]>0)&(g[:,i]==0))[0]
            row.update(d_first=len(one),d_second=len(two),d_both=int((active&(g[:,i]>0)&(g[:,k]>0)).sum()),d_neither=int((active&(g[:,i]==0)&(g[:,k]==0)).sum()))
            if min(len(one),len(two))<4:continue
            cuts=np.quantile(h[active,r],[.25,.5,.75])
            q=np.searchsorted(cuts,h[:,r])
            # Greedy nearest match, without reuse, reporting exact-token and unrestricted support.
            gap=np.abs(h[one,r,None]-h[two,r][None,:])
            tolerance=.15*np.maximum(h[one,r,None],h[two,r][None,:])
            valid=(gap<=tolerance)&(q[one,None]==q[two][None,:])
            def pairs(match):
                aa,bb=np.where(match); take=[];u=set();v=set()
                for col in np.argsort(gap[aa,bb],kind='stable'):
                    x,y=aa[col],bb[col]
                    if x not in u and y not in v:take.append((one[x],two[y]));u.add(x);v.add(y)
                return take
            matched=pairs(valid)
            exact=pairs(valid&(tokens[one,None]==tokens[two][None,:]))
            row.update(matched=len(matched),exact=len(exact))
            if not matched:continue
            xs,ys=np.array(matched).T
            for number,w,own,other in [(1,i,xs,ys),(2,k,ys,xs)]:
                js=a[w].indices
                weights=a[w].data
                diff=(h[own][:,js].mean(0)-h[other][:,js].mean(0))*weights
                diff[js==r]=-np.inf
                lead=int(js[np.argmax(diff)])
                effect=float(max(diff))
                focal_term=float(h[own,r].mean()*a[w,r])
                row.update({f'ctx{number}':lead,f'adv{number}':effect,f'focal{number}':focal_term})
            row['balance']=min(row['adv1']/row['focal1'],row['adv2']/row['focal2'])
            row['rank_score']=min(2,max(0,row['balance']))*np.log1p(len(matched))*np.log1p(len(exact)+1)
        print('screened',l,flush=True)
    s=pd.DataFrame(records).sort_values(['rank_score','block','r'],ascending=[False,True,True])
    s.to_csv(R/'search.csv.gz',index=False)
    # Discovery-only token evidence for the top two alternatives in each block and the originating case.
    best=s[s.rank_score>0].groupby('block').head(2)
    best=pd.concat([s.query('block==27 and r==340'),best]).drop_duplicates(['block','r'])
    panels=[]
    for p in best.itertuples():
        a,_=fit(p.block)
        h,g=[codes('discovery',p.block,side).toarray() for side in ('z','u')]
        groups={'focal':(h,p.r),'w1':(g,p.w1),'w2':(g,p.w2),'ctx1':(h,int(p.ctx1)),'ctx2':(h,int(p.ctx2))}
        for label,(arr,j) in groups.items():
            order=np.argsort(-arr[:,j],kind='stable');docs=set()
            for n in order:
                w=wins[n//96]; ix=w['positions'][n%96]
                if w['doc'] in docs:continue
                docs.add(w['doc'])
                panels.append(dict(block=p.block,r=p.r,role=label,feature=j,prefix=TOK.decode(w['ids'][max(0,ix-24):ix]),token=TOK.decode([w['ids'][ix]]),activation=arr[n,j],doc=w['doc']))
                if len(docs)==6:break
    pd.DataFrame(panels).to_csv(R/'discovery_examples.csv',index=False)
if __name__=='__main__':screen()
