from shared import *
A_CASES=[(27,1610,781,1143,1572,587),(3,247,826,1208,1580,519),(0,170,1501,448)]
B_CASES=[(27,340,620,1295),(0,1980,1876,1647)]
def screen():
    df=pd.read_csv(OUT/'candidates.csv')
    ws=json.loads((RAW/'windows.json').read_text())['discovery']
    excerpts=[(w['doc'],w['ids'],p) for w in ws for p in w['positions']]
    features=set()
    for p in df.query('eligible and rank_in_block<=3').itertuples():
        side='u' if p.direction=='in' else 'z'
        features.add((p.block,side,p.focal))
        features.update((p.block,('z' if side=='u' else 'u'),j) for j in (p.j1,p.j2))
    for l,i,r,s,*priv in A_CASES:
        features.update((l,'u',v) for v in [i,*priv]); features.update((l,'z',v) for v in (r,s))
    contextual=[]
    for l,r,i,k in B_CASES:
        h,g=[codes('discovery',l,s) for s in ('z','u')]
        a,_=fit(l); focal=vec(h,r)>0
        for dest,alt in [(i,k),(k,i)]:
            neigh=a[dest].indices
            terms=h[:,neigh].toarray()*a[dest,neigh].toarray()
            exclusive=focal&(vec(g,dest)>0)&(vec(g,alt)==0)
            opposite=focal&(vec(g,alt)>0)&(vec(g,dest)==0)
            m=terms[exclusive].mean(0); altm=terms[opposite].mean(0)
            for col,j in enumerate(neigh):
                if j!=r: contextual.append(dict(block=l,focal=r,dest=dest,read=j,own_mean=m[col],opposite_mean=altm[col],contrast=m[col]-altm[col],own_nonzero=(terms[exclusive,col]!=0).sum()))
        features.update([(l,'z',r),(l,'u',i),(l,'u',k)])
    ctx=pd.DataFrame(contextual).sort_values('contrast',ascending=False)
    ctx.to_csv(OUT/'context_search.csv',index=False)
    for p in ctx.groupby(['block','dest']).head(3).itertuples(): features.add((p.block,'z',p.read))
    rows=[]; legend=[]; rng=np.random.default_rng(73611)
    for (l,s),group in pd.DataFrame(sorted(features),columns=['block','side','feature']).groupby(['block','side']):
        h=codes('discovery',l,s).tocsc()
        for j in group.feature:
            key=hashlib.sha256(f'panel-61-{l}-{s}-{j}'.encode()).hexdigest()[:10]
            values=vec(h,j); idx=np.flatnonzero(values); used=set(); chosen=[]
            for p in idx[np.argsort(-values[idx],kind='stable')]:
                if excerpts[p][0] in used:continue
                used.add(excerpts[p][0]); chosen.append((p,'high'))
                if len(chosen)==5:break
            if len(idx):
                chosen.extend((p,'ordinary') for p in rng.choice(idx,min(3,len(idx)),replace=False))
                # Same scored token as a peak when available, under a different prefix.
                tokens={excerpts[p][1][excerpts[p][2]] for p,_ in chosen}
                neg=[p for p,(doc,ids,n) in enumerate(excerpts) if values[p]==0 and ids[n] in tokens]
                if not neg:neg=list(np.flatnonzero(values==0))
                chosen.extend((p,'inactive') for p in rng.choice(neg,min(3,len(neg)),replace=False))
            for p,kind in chosen:
                doc,ids,n=excerpts[p]
                rows.append(dict(panel=key,kind=kind,doc=doc,row=p,position=n,prefix=TOK.decode(ids[max(0,n-36):n]),token=TOK.decode([ids[n]]),activation=values[p]))
            legend.append(dict(panel=key,block=l,side=s,feature=j))
    frame('blind_panels.csv.gz',sorted(rows,key=lambda r:r['panel'])); frame('panel_key.csv',legend)
    # Save all scored dossiers and independent prior labels with raw evidence.
    panel=pd.DataFrame(rows)
    lines=['# Discovery feature cards','', 'Each anonymous panel was generated independently. The last bracketed token is scored. Inactive examples share a peak token where possible.']
    for p in legend:
        catalog=pd.read_csv(BASE.parent/f"reconstruction/results/catalogs/{p['block']}_{p['side']}.tsv",sep='\t').set_index('feature')
        label=catalog.loc[p['feature'],'label']
        lines.extend(['',f"## Block {p['block']} {p['side']} {p['feature']}",'',f"Prior catalog label — {label}",''])
        for q in panel[panel.panel==p['panel']].itertuples():lines.append(f"- {q.kind}, {q.doc} ({q.activation:.3g}) …{q.prefix} **[{q.token}]**")
    (OUT/'feature_cards.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': screen()
