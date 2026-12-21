"""Record the selected development case, calipers, sampling rules and signed predictions."""
from datetime import datetime,timezone
from retry_eval import *
def lock(layer,read_id,description,rationale):
    if (R/'case_lock.json').exists():
        assert verify_retry()['graph']['r']==read_id
        return
    verify()
    p=make_config(next(z for z in specs() if (z['l'],z['r'])==(layer,read_id)))
    a,_=fit(layer);d=state(layer,'u')['D'].numpy().astype(float)
    v=d[p['w']];v=v/np.linalg.norm(v,axis=1)[:,None]
    proj=(a.T@d)@v.T
    js=[read_id,*p['c']]
    selection=dict(graph=p,description=description,rationale=rationale,locked_utc=datetime.now(timezone.utc).isoformat(),original_case_lock=digest(OUT/'case_lock.json'),
       model_revision=REV,router_id=int(ROUTERS.loc[(layer,4),'router']),corpus_sha256=HASH,source='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip',books=BOOKS,
       matching='One matched family is two distinct 128-token windows, with no window reused. Score slots 16..127. Use the frozen lexical and preceding-token filters and read-side context rules in retry_match.py. Greedy sampling rotates seeded A anchors by normalized token, prefers exactly equal scored token IDs, then underrepresented B lexical types, then nearest activation. Require the same positive Brown discovery quartile, and both absolute and relative gap limits in graph. Take the first 24 attempted A anchors, logging missing B matches. Screen and count all natural positions and preserve read-only ledger. Each eligible family counts once per contrast. Unavailable removals or unpaired anchors have missing effects; naturally inactive write codes are retained.',
       corpus_sampling='Collapse whitespace in Latin-1 decoded NLTK books. Sample up to 160 disjoint 128-token windows per confirmation book; exclude prior 12-token sequences from Brown windows, pilot excerpts, prompts, development windows and already-sampled windows. Seeds 27934/27935 for windows and 62734/62735 for matching.',
       contrasts='A minus B is positive on the first destination and negative on the second. Evaluate magnitude and sign per destination relative to focal-only and zero. Compare the projected effect of removing each active companion on its arm and on the resulting paired contrast.',
       drift_fraction=.20,drift_rule='Report all edits. Count intact focal reads when absolute focal drift is at most 20% of its clean activation. Also report median relative drift.',
       specific_tests='Report all focal/companion removals on each side at both writes. Read controls matched in norm and direction of dose, even if inactive. Freeze sign using the projection of the entire negative read column. Interpret sign misses separately from control ranks. Zero edits included. No introductions planned.',
       optional='Only the central removals are locked. The accumulation test requires a substantive weak-plus-weak hypothesis on the same destination.',
       removal_signs={j:{w:int(np.sign(-proj[j,k])) for k,w in enumerate(p['w'])} for j in js},
       projected_removal_per_unit={j:{w:float(-proj[j,k]) for k,w in enumerate(p['w'])} for j in js},
       controls=control_sets(p),script_hashes={f:digest(BASE/f) for f in ['retry_match.py','retry_data.py','retry_screen.py','retry_eval.py']},
       hashes={f:digest(R/f) for f in ['search.csv.gz','development_flow.csv.gz','development_attempts.csv.gz','development_clean.csv.gz','development_edits.csv.gz']})
    dump('case_lock.json',selection);(R/'case_lock.sha256').write_text(digest(R/'case_lock.json')+'\n')
if __name__=='__main__':
    lock(9,1984,dict(reads={1984:'indefinite article',15:'general article context',1421:'article after “in”'},
         writes={1397:'broad article write',1506:'“in a” write'},
         contexts='The scored token in both contexts is the indefinite article “a” or “an.” In A it follows a preposition from the locked list other than “in,” with R15 active and R1421 inactive. In B it follows “in,” with R1421 active and R15 inactive. Both require active R1984. W1397 occurs in several article contexts in discovery. W1506 peaks on “in a.” The labels describe enrichment; the read-side and prefix rules define the sample.'),
         'Both native contrasts and both companion removals succeeded directionally in development; named reads reduced median paired errors for both writes. Independently interpretable role and explicit alternative prepositions make this a cleaner test than the ambiguous “of” companions. R340 passed the focal and lexical-matching pilots; R362 fired in only two A prompts and its removal changed focal activation substantially. The R340 result is retained as exploratory evidence.')
