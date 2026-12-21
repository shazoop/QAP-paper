from shared import *
from design import prompts
from datetime import datetime,timezone
import gzip

def lock():
    if (OUT/'case_lock.json').exists():
        verify();return
    assert (OUT/'development.csv').exists() and (OUT/'cross_budget.csv').exists()
    specs={'A':dict(block=3,reads=[826,1208],writes=[247,1580,519],variants=['pronoun','initial','both','neither'],
                    labels=['third-person pronoun, strongest on he','sentence-initial capitalized determiner or starter','sentence-opening pronoun enriched','lowercase subject pronoun','sentence-initial The'],
                    alternative='Case, punctuation and preceding sentence boundary can explain the labels.',
                    signs=[[1,1,-1],[1,-1,1]],expected='Removal lowers the shared and own distinguishing response. Introduction lowers the opposite distinguishing response and removal restores it.'),
           'B':dict(block=0,reads=[1980,1887,106],writes=[1876,1647],variants=['following','repeat','neutral','first_question','double_following'],
                    labels=['question boundary or immediate successor','repeated punctuation, peaks on exclamation','question mark','capitalized question successor','repeated question mark'],
                    alternative='Token identity, punctuation spacing, capitalization or focal strength can explain context differences.',
                    expected='Following minus repeat increases 1876 and decreases 1647. Introducing either contextual read increases 1647, removal decreases it. Test joint accumulation at 1647.')}
    windows=json.loads((RAW/'windows.json').read_text())
    corpus=[TOK.decode(w['ids']) for ws in windows.values() for w in ws]
    texts=[]
    for split in ('development','confirmation'):
        for p in prompts(split):
            if p['study']=='fallback':
                p['study']='B'
            elif p['study']=='B':
                if split=='confirmation':continue
                p['study']='B27-development'
            texts.append(p)
            if p['study']=='B' and p['variant']=='following' and split=='confirmation':
                for v,suffix in [('first_question',' ?'),('double_following','? ? The')]:
                    t=p['text'].removesuffix('? The')+suffix; ids=TOK.encode(t).ids
                    texts.append(dict(**{**p,'variant':v,'text':t,'ids':ids,'position':len(ids)-1,'token':TOK.decode(ids[-1:])}))
    assert set(t['text'] for t in texts if t['split']=='development').isdisjoint(t['text'] for t in texts if t['split']=='confirmation')
    assert all(not any(t['text'].lower() in c.lower() for c in corpus) for t in texts)
    for t in texts:assert t['ids']==TOK.encode(t['text']).ids and t['position']==len(t['ids'])-1
    with (OUT/'prompts.jsonl').open('w') as f:
        for t in texts:f.write(json.dumps(t)+'\n')
    for case,sp in specs.items():
        l=sp['block'];rs=sp['reads'];ws=sp['writes']; a,_=fit(l)
        h,g=[codes('discovery',l,k) for k in ('z','u')]
        dh,dg=[state(l,k)['D'].numpy() for k in ('z','u')]
        fh,fg=[v.getnnz(0) for v in (h,g)]
        def control(freq,atoms,ref,exclude,allow):
            unit=atoms/np.linalg.norm(atoms,axis=1)[:,None]
            return next(int(j) for j in np.lexsort((np.arange(2048),abs(freq-freq[ref]))) if j not in exclude and allow[j] and max(abs(unit[j]@unit[exclude].T))<.25)
        sp['control_write']=control(fg,dg,ws[0],ws,np.asarray(abs(a[:,rs]).sum(1)).ravel()==0)
        targets=ws+[sp['control_write']]
        allow=np.asarray(abs(a[targets]).sum(0)).ravel()==0
        sp['control_reads']={str(j):control(fh,dh,j,rs,allow) for j in rs}
        sp['discovery_support']={str(j):int(fh[j]) for j in rs+list(sp['control_reads'].values())}
        sp['write_support']={str(i):int(fg[i]) for i in targets}
        sp['quantiles']={str(j):np.quantile(vec(h,j)[vec(h,j)>0],[.25,.5,.75,.99]).tolist() for j in rs}
        sp['positive_write_medians']={str(i):float(np.median(vec(g,i)[vec(g,i)>0])) for i in ws}
    plan=dict(timestamp=datetime.now(timezone.utc).isoformat(),revision=REV,seed=73611,cases=specs,
        shortlist={'A':['3/247 primary, developer prompts independently switch both reads and reciprocal signs are testable','27/1610 strong exclusivity, broad write and weak evidence from article versus word fragments','0/170 very small read-1501 term relative to its private route'], 'B':['0/1980 primary, both read-active outcomes elicited in development','27/340 first examined, person variant lost focal read, fixed He did not elicit 1295 in development']},
        criteria='A primary removal in designated pronoun/initial contexts, with edited read positive and alternate zero. Suppressor introduction in opposite context with alternate active, suppressor absent. Report restoration and initially active competing feature separately. B primary following/repeat paired contrast, both focal positive. Also report discovery quartile matched pairs, fixed-token question pairs and all attempted families. B contextual edits require focal active, removal positive, introduction zero. Factorial uses both contextual reads inactive and focal active, positive discovery Q75 each; compare 1647 to its positive discovery median. Graded doses on same eligible baseline require h>=Q50 and 1.5h<=Q99. Aggregate variants within family before comparing signed responses. No read-side eligible family yields NA intervention outcomes.',
        readouts='Primary native projected branch change; native SAE activation and firing for feature claims. Compare full intended versus re-encoded displacement, same-norm unrelated read and zero. Weak singles and combined above discovery median for accumulation.',
        hashes={f:digest(OUT/f) for f in ['prompts.jsonl','development.csv','audit.json','context_search.csv','cross_budget.csv','candidates.csv']},generator_sha256=digest(BASE/'design.py'))
    save('case_lock.json',plan);(OUT/'case_lock.sha256').write_text(digest(OUT/'case_lock.json')+'\n')
def verify():
    assert digest(OUT/'case_lock.json')==(OUT/'case_lock.sha256').read_text().strip()
    plan=read('case_lock.json')
    for f,h in plan['hashes'].items():assert digest(OUT/f)==h,f
    return plan
if __name__=='__main__':lock()
