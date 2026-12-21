from retry_data import *
LEX={(27,340):'he she i we they you man woman boy girl child gentleman lady person driver lawyer son daughter mother father brother sister friend stranger fellow men women ladies children',
     (27,1334):'is was are were seems seemed becomes became',(27,1771):'. ? !',(3,843):'. , ; :',(9,1984):'a an',(9,1224):'of',(21,1626):'in into',(21,1751):'the',(0,126):'of',(0,1171):'of',(3,1675):'. ? !',(15,98):'. ? !'}
def make_config(p):
    l,r=p['l'],p['r']
    hr=vec(codes('discovery',l,'z'),r);q=np.quantile(hr[hr>0],[.25,.5,.75])
    return dict(**p,lex=LEX[l,r].split(),q=q.tolist(),gap=float(min(1.,.25*(q[2]-q[0]))),relative_gap=.15)
def bookpair(split,p,ws,data,ids,families):
    l,r,cs=p['l'],p['r'],p['c']
    values=[data[f'{l}_z_{j}'] for j in [r,*cs]]
    h=values[0]; h1,h2=values[1:3]
    tokens={n:TOK.decode([int(n)]).strip().lower() for n in np.unique(ids)}
    lex=np.array([tokens[n] in p['lex'] for n in ids]); pos=lex&(h>0)
    a=(h1>0)&(h2==0);b=(h2>0)&(h1==0)
    if (l,r)==(27,340):
        # Speaker/referent with no person-noun enrichment vs named person evidence.
        a=(h2==0)&(values[3]==0);b=(h2>0)|(values[3]>0)
    def before(n):
        wid,idx=divmod(int(n),112)
        return TOK.decode(ws[wid]['ids'][max(0,idx+16-12):idx+16]).lower()
    if (l,r)==(9,1984):
        # Semantic/syntactic conditions identified from independent panels.
        for n in np.flatnonzero(pos):
            previous=re.findall(r"[a-z]+|[^\w\s]",before(n))
            prep=previous[-1] if previous else ''
            a[n]&=prep in {'of','to','for','as','toward','towards','on','at','with','from','by','without','like','upon','into','over','under','through','about','after','before'}
            b[n]&=prep=='in'
    if (l,r)==(27,1334):
        for n in np.flatnonzero(pos):
            preceding=before(n).rstrip()
            a[n]&=bool(re.search(r'\bit$',preceding))
            b[n]&=not bool(re.search(r'\bit$',preceding))
    if (l,r)==(27,340):
        # Personal pronouns, or a human-denoting noun in a likely subject slot.
        for n in np.flatnonzero(pos):
            token=tokens[ids[n]]
            if token not in {'he','she','i','we','they','you'}:
                pos[n]&=bool(re.search(r'(?:[.!?;:"“]|\b(?:when|while|if|that|as|whether|because|then|and|but))\s*(?:the|a|an|this|that|his|her|their|our|my|your|one)\s*$',before(n)))
    aa=np.flatnonzero(pos&a); bb=np.flatnonzero(pos&b)
    quart=np.searchsorted(p['q'],h,side='right')
    seed=62734 if split=='development' else 62735
    rng=np.random.default_rng(seed)
    # Rotate across lexical types in the anchor queue. Every reached anchor is an attempt.
    queues={word:list(rng.permutation([n for n in aa if tokens[ids[n]]==word])) for word in sorted({tokens[ids[n]] for n in aa})}
    anchors=[]
    while any(queues.values()):
        for queue in queues.values():
            if queue:anchors.append(int(queue.pop()))
    used=set();records=[];used_b={}
    for n in anchors:
        if n//112 in used:continue
        used.add(n//112)
        gap=abs(h[bb]-h[n])
        compatible=(quart[bb]==quart[n])&(gap<=p['gap'])&(gap<=p['relative_gap']*np.maximum(h[n],h[bb]))
        options=[int(m) for m in bb[compatible] if m//112 not in used]
        # Prefer identical token IDs, then underrepresented alternative tokens and close activation.
        m=min(options,key=lambda m:(ids[n]!=ids[m],used_b.get(tokens[ids[m]],0),abs(h[n]-h[m]),m)) if options else None
        if m is not None:used.add(m//112);used_b[tokens[ids[m]]]=used_b.get(tokens[ids[m]],0)+1
        records.append(dict(family=len(records),a=n,b=m,reason='matched' if m is not None else 'no available B inside both calipers'))
        if len(records)==families:break
    if split=='confirmation':
        ledger=pd.DataFrame(dict(n=np.arange(len(ids)),window=np.arange(len(ids))//112,token_id=ids,focal=h,lexical=lex,semantic_and_focal=pos,context_A=pos&a,context_B=pos&b))
        for j,x in zip(cs,values[1:]):ledger[f'h{j}']=x
        ledger.to_csv(R/'confirmation_read_screen.csv.gz',index=False)
    return records,dict(scanned_positions=len(ids),lexical_positions=int(lex.sum()),lexical_focal_active=int(pos.sum()),context_A=len(aa),context_B=len(bb),attempted=len(records),eligible=sum(z['b'] is not None for z in records))
def write_rows(split,p,rows,ws,data,ids):
    result=[]
    for rec in rows:
        for side in ['a','b']:
            n=rec[side]
            if n is None:continue
            wid,idx=divmod(n,112);w=ws[wid];idx+=16
            result.append(dict(family=rec['family'],context=side,n=n,matched=rec['b'] is not None,reason=rec['reason'],window=wid,book=w['book'],book_token=w['start']+idx,token_id=int(ids[n]),token=TOK.decode([int(ids[n])]),prefix=TOK.decode(w['ids'][max(0,idx-22):idx]),**{f'h{j}':float(data[f'{p["l"]}_z_{j}'][n]) for j in [p['r'],*p['c']]}))
    return result
