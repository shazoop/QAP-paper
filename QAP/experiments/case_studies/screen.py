from shared import *
def audit():
    w=json.loads((RAW/'windows.json').read_text())
    positions=pd.read_csv(P2/'positions.csv.gz')
    for s in ('train','discovery','test'):
        actual=[(v['doc'],p,v['ids'][p]) for v in w[s] for p in v['positions']]
        assert actual==list(positions.loc[positions.split==s,['doc','position','token_id']].itertuples(index=False,name=None))
    pairs=pd.read_csv(P2/'pairs.csv.gz').query("budget==4 and bp==50 and retained and cohort=='ordinary'").copy()
    assert pairs.direction.value_counts().to_dict()=={'in':3284,'out':2549}
    orig=pd.read_csv(P2/'deletion.csv.gz').query('budget==4 and bp==50')
    rows=[]; all_edges=[]; errors=[]; missing_pairs=0
    for l in LAYERS:
        h,a,d,_,error=graph(l,'test',4)
        norm=np.linalg.norm(d,axis=1); residual=error@(d/norm[:,None]).T
        cross=h.T@residual
        counts=np.asarray((h>0).sum(0)).ravel()
        h2=np.asarray(h.power(2).sum(0)).ravel()
        prior=orig.query('block==@l').set_index(['write','read']).D.to_dict()
        local={}
        for i,j in zip(*a.nonzero()):
            if not counts[j]: continue
            step=a[i,j]*norm[i]
            score=(2*cross[j,i]*step+h2[j]*step**2)/counts[j]
            known=(i,j) in prior
            if known: errors.append(abs(score-prior[i,j]))
            local[i,j]=(score,known)
            all_edges.append(dict(block=l,write=i,read=j,weight=a[i,j],support=counts[j],D=score,provenance='phase2' if known else 'recomputed'))
        for p in pairs.query('block==@l').itertuples():
            k,m=int(p.j1),int(p.j2); f=p.feature
            edges=[(f,k),(f,m)] if p.direction=='in' else [(k,f),(m,f)]
            (d1,known1),(d2,known2)=[local[e] for e in edges]
            missing_pairs+=int(p.direction=='in' and not (known1 and known2))
            distinction=False
            if p.direction=='in':
                ck=a[:,k].toarray().ravel(); cm=a[:,m].toarray().ravel()
                distinction=bool(np.any(((ck>0)&(cm<=0))|((cm>0)&(ck<=0))))
            valid=d1>0 and d2>0 and (p.direction=='out' or distinction)
            rows.append(dict(block=l,direction=p.direction,focal=f,j1=k,j2=m,n=p.n,n1=int(p.n1),n2=int(p.n2),joint=int(p.joint),E=p.E,exclusive_min=int(min(p.n1,p.n2)-p.joint),D1=d1,D2=d2,has_distinction=distinction,eligible=valid))
    assert max(errors)<1e-6 and missing_pairs==243,(max(errors),missing_pairs)
    table=pd.DataFrame(rows)
    ed=pd.DataFrame(all_edges)
    incoming={(p.block,p.focal,j) for p in table.query("direction=='in'").itertuples() for j in [p.j1,p.j2]}
    missing=sum((r.block,r.write,r.read) in incoming and r.provenance=='recomputed' for r in ed.itertuples())
    assert missing==256
    seed={(27,'in',1610):(4202,511,527,4),(3,'in',247):(286,136,123,49),(0,'in',170):(147,36,43,0),(27,'out',340):(285,41,24,0),(0,'out',1980):(99,27,26,0)}
    for key,(n,x,y,j) in seed.items():
        r=table.set_index(['block','direction','focal']).loc[key]
        assert r.n==n and sorted([r.n1,r.n2])==sorted([x,y]) and r.joint==j
    table=table.sort_values(['block','direction','eligible','exclusive_min','E','focal'],ascending=[True,True,False,False,False,True])
    table['rank_in_block']=table.groupby(['block','direction']).cumcount()+1
    table.to_csv(OUT/'candidates.csv',index=False)
    ed.to_csv(OUT/'edge_scores.csv.gz',index=False)
    save('audit.json',dict(max_overlap_error=max(errors),overlapping_edges=len(errors),missing_edges=missing,affected_pairs=missing_pairs,router_ids=[int(ROUTERS.loc[(l,4),'router']) for l in LAYERS],screened=table.groupby('direction').size().to_dict(),eligible=table.groupby('direction').eligible.sum().to_dict(),hashes={str(p.relative_to(ROOT)):digest(p) for l in LAYERS for p in [RAW/f'sae_{l}_z.pt',RAW/f'sae_{l}_u.pt',RAW/f'A_{l}_{int(ROUTERS.loc[(l,4),"router"])}.npz']}))
