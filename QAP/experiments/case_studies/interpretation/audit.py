"""Retrospective natural-text checks. No models, scoring or selection filters."""
import argparse
import ast
import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXPERIMENTS = HERE.parents[1]
P1 = EXPERIMENTS / 'reconstruction/results'
P2 = EXPERIMENTS / 'routing_structure/results'
RETRY = HERE.parent / 'results/study_B_retry'
A = ['R826', 'R1208', 'W247', 'W1580', 'W519']
B = ['R1984', 'R15', 'R1421', 'W1397', 'W1506']
PRON = 'he she they it i we you'.split()
DET = 'at dt dti dts dtx ap pp$ wdt wp$'.split()
EIGHT = 'with by after to for into of like'.split()
# Read the actual frozen screening rule without importing the model pipeline.
SOURCE = HERE.parent / 'retry_match.py'
PREPS = next(ast.literal_eval(n) for n in ast.walk(ast.parse(SOURCE.read_text(encoding='utf8')))
             if isinstance(n, ast.Set) and 'towards' in ast.literal_eval(n))
assert len(PREPS) == 21 and set(EIGHT) < PREPS and 'in' not in PREPS


def vocabulary(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'
    # Invert the byte-level BPE alphabet. Decode spans together for Unicode.
    direct = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b]
    byte = {chr(b): b for b in direct}
    byte.update({chr(256+i): b for i, b in enumerate(sorted(set(range(256))-set(direct)))})
    return {i: bytes(byte[c] for c in s) for s, i in json.loads(path.read_bytes()).items()}


def activations(cache, split):
    out = {}
    counts = pd.read_csv(P2/'training_counts.csv.gz').set_index(['block', 'side', 'feature']).sort_index()
    for block, features in [(3, A), (9, B)]:
        for side, prefix in [('z', 'R'), ('u', 'W')]:
            with np.load(cache/f'{split}_{block}_{side}.npz') as csr:
                assert csr['format'].item() == b'csr' and tuple(csr['shape']) == (9600, 2048)
                row = np.repeat(np.arange(9600), np.diff(csr['indptr']))
                col, values = csr['indices'], csr['data']
                assert np.isfinite(values).all() and (values > 0).all()
                if split == 'test':
                    np.testing.assert_array_equal(np.bincount(col, minlength=2048),
                                                  counts.loc[block, side].sort_index().test_count)
                for name in features:
                    if name[0] == prefix:
                        mask = col == int(name[1:])
                        x = np.zeros(9600)
                        x[row[mask]] = values[mask]
                        assert (x > 0).sum() == mask.sum()
                        out[name] = x
    return out


def annotated(archive, window):
    lines = [s.split() for s in archive.read(window['doc']).decode('ascii').splitlines() if s.strip()]
    offset = 0
    records = {}
    prev = tag = ''
    for i, line in enumerate(lines):
        first = True
        # Brown also breaks lines at semicolons and headings. Require a terminal
        # mark on the preceding annotated line, allowing trailing quotes/brackets.
        previous = [s.rsplit('/', 1)[0] for s in lines[i-1]] if i > window['line'] else []
        while previous and previous[-1] in ("''", "'", '"', ')', ']', '--'):
            previous.pop()
        boundary = 'initial' if previous and previous[-1] in ('.','?','!') else 'unknown'
        if i == window['line']:
            assert offset == window['start']
        for item in line:
            word, pos = item.rsplit('/', 1)
            pos = pos.lower().split('-')[0]
            lexical = any(c.isalnum() for c in word)
            if lexical:
                location = boundary if first else 'noninitial'
                first = False
            else:
                location = 'punctuation'
            if i >= window['line']:
                records[offset-window['start']] = (word, pos, location, prev, tag)
            prev, tag = word, pos
            offset += len(word)+1
    return records


def brown(split, data, cache, vocab):
    assert hashlib.sha256((data/'brown.zip').read_bytes()).hexdigest() == json.loads(
        (P1/'manifest.json').read_bytes())['source_sha256']
    with gzip.open(P1/'windows.json.gz') as f:
        windows = json.load(f)[split]
    saved = pd.read_csv(P2/'positions.csv.gz').query('split == @split')
    rows = []
    with zipfile.ZipFile(data/'brown.zip') as archive:
        for w in windows:
            words = annotated(archive, w)
            tokens = [vocab[i].decode('ascii') for i in w['ids']]
            text = ''.join(tokens)
            assert len(tokens) == len(w['offsets']) == 512
            for token, (start, end) in zip(tokens, w['offsets']):
                assert token == text[start:end]
            assert text == ' '.join(v[0] for v in words.values())[:len(text)]
            for p in w['positions']:
                t = tokens[p]
                start, end = w['offsets'][p]
                entry = words.get(start+len(t)-len(t.lstrip()))
                onset = entry[2] if entry and entry[0].isalpha() else ''
                if entry and entry[0] == t.strip() and t.strip().isalpha():
                    word, tag, loc, prev, prev_tag = entry
                    if not start:
                        prev = prev_tag = ''
                else:
                    word, tag, loc, prev, prev_tag = '', '', 'other token', '', ''
                rows.append((w['doc'], p, w['ids'][p], t, word, tag, loc, onset, prev.lower(), prev_tag,
                             ''.join(tokens[max(0,p-12):p])))
    df = pd.DataFrame(rows, columns='doc position token_id token word tag loc onset prev prev_tag prefix'.split())
    np.testing.assert_array_equal(saved.row, np.arange(9600))
    for key in ['doc', 'position', 'token_id']:
        np.testing.assert_array_equal(df[key], saved[key])
    return df.assign(**activations(cache, split))


def gutenberg(vocab):
    windows = json.loads((RETRY/'confirmation_windows.json').read_bytes())
    df = pd.read_csv(RETRY/'confirmation_read_screen.csv.gz').rename(
        columns={'focal':'R1984', 'h15':'R15', 'h1421':'R1421'})
    assert len(df) == 141680 == len(windows)*112
    np.testing.assert_array_equal(df.n, np.arange(len(df)))
    np.testing.assert_array_equal(df.window, df.n//112)
    ids = np.array([w['ids'] for w in windows])
    assert ids.shape == (1265, 128)
    p = 16+df.n.to_numpy()%112
    np.testing.assert_array_equal(ids[df.window, p], df.token_id)
    df['prev_id'] = ids[df.window, p-1]
    df['token'] = df.token_id.map({i:vocab[i].decode(errors='replace') for i in df.token_id.unique()})
    np.testing.assert_array_equal(df.lexical, df.token.str.strip().str.lower().isin(['a','an']))
    assert vocab[264] == b' a' and vocab[458] == b' an'
    df['position'] = p
    df['doc'] = df.window.map({i:w['book'] for i,w in enumerate(windows)})
    df['prefix'] = [b''.join(vocab[j] for j in w['ids'][i-12:i]).decode(errors='replace')
                    for w in windows for i in range(16,128)]
    def previous(s):
        items = re.findall(r'[a-z]+|[^\w\s]', s.lower())
        return items[-1] if items else ''
    df['prev'] = df.prefix.map(previous)
    focal = df.lexical & (df.R1984 > 0)
    np.testing.assert_array_equal(df.context_A, focal & (df.R15>0) & (df.R1421==0) & df.prev.isin(PREPS))
    np.testing.assert_array_equal(df.context_B, focal & (df.R15==0) & (df.R1421>0) & (df.prev=='in'))
    return df


def contexts_a(df):
    word = df.word.str.lower()
    pron = word.isin(PRON)
    det = df.tag.isin(DET) & ~pron & word.ne('the')
    nominative = df.tag.isin(['pps','ppss'])
    for tag in ['pps','ppss','ppo','pp$']:
        yield 'tag', tag, df.tag.eq(tag)
        for key in ['it','you']:
            yield 'tag', tag+' '+key, df.tag.eq(tag) & word.eq(key)
    for location in ['initial', 'noninitial']:
        where = df['loc'].eq(location)
        yield 'onset', location, df.onset.eq(location)
        for name, mask in [('he/she', word.isin(['he','she'])), ('they', word=='they'),
                           ('it', word=='it'), ('I/we/you', word.isin(['i','we','you'])),
                           ('the', word=='the'), ('other determiner', det),
                           ('other word', ~pron & ~det & word.ne('the'))]:
            yield 'primary', location+' '+name, where & mask
        yield 'aggregate', location+' pronoun', where & pron
        yield 'aggregate', location+' nonpronoun', where & ~pron
        yield 'aggregate', location+' other pronoun', where & pron & ~word.isin(['he','she'])
        yield 'tag', location+' PPS/PPSS', where & nominative
        for key in ['it','I/we/you']:
            yield 'tag', location+' PPS/PPSS '+key, where & nominative & word.isin(key.lower().split('/'))
        for key in PRON+['the','a','an','this','that','his','her']:
            yield 'identity', location+' '+key, where & (word==key)
        for key in sorted(df.word[where & (pron | det | word.eq('the'))].unique()):
            yield 'case', location+' '+key, where & (df.word==key)
    for key in PRON + ['his','him','her','them','my','their','our','the']:
        yield 'lexical', key, word.eq(key)
    for key in ['He','She','The','he','she','the','I']:
        yield 'spelling', key, df.word.eq(key)
    yield 'spelling', 'lowercase he/she', df.word.isin(['he','she'])
    yield 'spelling', 'capitalized He/She', df.word.isin(['He','She'])
    for loc in ['unknown','other token']:
        yield 'primary', loc, df['loc']==loc


def contexts_b(df, books):
    article = df.token.str.strip().str.lower().isin(['a','an']) if books else df.word.str.lower().isin(['a','an'])
    yield 'lexical', 'a/an', article
    yield 'lexical', 'other', ~article
    for t in ['a','an','A','An','the','The']:
        yield 'form', t, (df.token.str.strip() if books else df.word).eq(t)
    after_in = df.prev.eq('in')
    yield 'article', 'after in', article & after_in
    yield 'article', 'elsewhere', article & ~after_in
    yield 'article', 'after list', article & df.prev.isin(PREPS)
    yield 'article', 'outside list and in', article & ~df.prev.isin(PREPS | {'in'})
    yield 'article', 'after with/by', article & df.prev.isin(['with','by'])
    for key in ['a','an']:
        yield 'article', 'in '+key, article & after_in & df.token.str.strip().str.lower().eq(key)
    if books:
        exact = df.token_id.isin([264,458])
        yield 'token', 'lowercase article', exact
        yield 'token', 'after in', exact & df.prev_id.eq(304)
        yield 'token', 'elsewhere', exact & df.prev_id.ne(304)
        for key in ['had','was','have','is','such']:
            yield 'prefix word', key, exact & df.prev.eq(key)
    if not books:
        yield 'article', 'tagged article', article & df.tag.eq('at')
        yield 'article', 'after verb', article & df.prev_tag.str.startswith(('vb','be','hv','do'))
        yield 'article', 'after preposition', article & df.prev_tag.eq('in')
        for prep in sorted(PREPS | {'in'}):
            yield 'previous word', prep, article & df.prev.eq(prep)


def measure(df, features, split, contexts, results, examples):
    masks = [('all', 'all positions', np.ones(len(df), dtype=bool)), *contexts]
    if features == A:
        assert (np.sum([m for kind,_,m in masks if kind=='primary'], axis=0)==1).all()
    for feature in features:
        x = df[feature].to_numpy()
        assert np.isfinite(x).all() and (x >= 0).all()
        active = x > 0
        top = np.argsort(-x, kind='stable')[:min(active.sum(),20)]
        frequent = set(df.token_id[active].value_counts().head(15).index)
        frequent.update(df.token_id.iloc[top])
        tokens_by_id = df.drop_duplicates('token_id').set_index('token_id').token
        token_masks = [('token ID', f'{k} {tokens_by_id[k]!r}', df.token_id==k)
                       for k in sorted(frequent)]
        for group, context, mask in masks+token_masks:
            m = np.asarray(mask, dtype=bool)
            n = int(m.sum())
            k = int(active[m].sum())
            results.append(dict(split=split, feature=feature, group=group, context=context,
                                positions=n, fired=k, p_active=k/n if n else None,
                                all_firings=active.sum(), p_context=k/active.sum(),
                                mean_including_zeros=x[m].mean() if n else None,
                                top_hits=m[top].sum(), top_n=len(top)))
        # A deterministic view of typical positives and inactive lexical controls.
        middle = np.flatnonzero(active)
        middle = middle[np.argsort(np.abs(x[middle]-np.median(x[middle])), kind='stable')[:5]]
        control = np.flatnonzero(~active & df.token.isin(df.token.iloc[top]).to_numpy())[:5]
        # Some peak tokens fire every time. Record additional lexical zeros.
        fallback = np.flatnonzero(~active & ~df.token.isin(df.token.iloc[top]).to_numpy() &
                                  df.token.str.strip().str.lower().isin(PRON+['the','a','an']).to_numpy())[:5-len(control)]
        for group, idx in [('top',top), ('near median',middle), ('inactive',control),
                           ('inactive alternative',fallback)]:
            for i in idx:
                r = df.iloc[i]
                examples.append(dict(split=split, feature=feature, group=group, row=i, doc=r.doc,
                                     window=r.get('window',''), position=r.position, token_id=r.token_id,
                                     prefix=r.prefix, token=r.token, activation=x[i], location=r.get('loc',''),
                                     preceding=r.prev))


def prepositions(df, vocab):
    ids = {v.decode():i for i,v in vocab.items() if v.isascii()}
    lower = df.token_id.isin([264,458])
    rows = []
    for rule, article, prev in [('token',lower,df.prev_id.map({ids[' '+k]:k for k in PREPS | {'in'}})),
                                ('prefix',df.lexical,df.prev)]:
        groups = [(k,[k]) for k in EIGHT+sorted(PREPS-set(EIGHT))+['in']]
        for name, words in groups+[('eight',EIGHT),('all 21',PREPS)]:
            group = df[article & prev.isin(words)]
            for condition, sample in [('all',group), ('R1984 active',group[group.R1984>0])]:
                row = dict(rule=rule, preceding=name, token_id=ids[' '+name] if rule=='token' and len(words)==1 else None,
                           condition=condition, n=len(sample))
                for f in B[:3]:
                    row[f] = int((sample[f]>0).sum())
                    row[f+'_rate'] = row[f]/len(sample) if len(sample) else None
                    row[f+'_mean'] = sample[f].mean()
                rows.append(row)
    result = pd.DataFrame(rows)
    result.token_id = result.token_id.astype('Int64')
    # External handoff counts are checked only after independent computation.
    ref = pd.read_csv(HERE/'reference.csv').set_index('preceding')
    exact = result[result.rule=='token']
    pools = exact[exact.condition=='R1984 active'].set_index('preceding')
    assert pools.loc['eight',['n','R15','R1421']].tolist() == [437,188,167]
    assert pools.loc['in',['n','R15','R1421']].tolist() == [78,14,71]
    for condition, cols, target in [('all',['token_id','n',*B[:3]],['id','n',*B[:3]]),
                                    ('R1984 active',['n','R15','R1421'],['R1984','both15','both1421'])]:
        obs = exact[exact.condition==condition].set_index('preceding').loc[ref.index]
        np.testing.assert_array_equal(obs[cols].astype(int).values, ref[target].values)
    return result



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cache = ROOT/'runs/phase2'
    parser.add_argument('--codes', type=Path, default=cache)
    parser.add_argument('--data', type=Path, default=ROOT/'runs/data')
    parser.add_argument('--out', type=Path, default=HERE/'results')
    args = parser.parse_args()
    revision = json.loads((P1/'manifest.json').read_text())['model']['revision']
    vocab = args.data/'vocab.json'
    if not vocab.is_file():
        vocab = args.data/'model-hub/models--Qwen--Qwen2.5-1.5B/snapshots'/revision/'vocab.json'
    v = vocabulary(vocab)
    results, examples = [], []
    parts = []
    for split in ['discovery','test']:
        df = brown(split, args.data, args.codes, v)
        parts.append(df)
        measure(df, A, split, contexts_a(df), results, examples)
        measure(df, B, split, contexts_b(df, False), results, examples)
    pooled = pd.concat(parts, ignore_index=True)
    for features, contexts in [(A, contexts_a(pooled)), (B, contexts_b(pooled, False))]:
        measure(pooled, features, 'pooled', contexts, results, [])
    screen = gutenberg(v)
    measure(screen, B[:3], 'Gutenberg', contexts_b(screen, True), results, examples)
    counts = prepositions(screen, v)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, frame in [('contexts',pd.DataFrame(results)), ('examples',pd.DataFrame(examples)),
                        ('prepositions',counts)]:
        frame.to_csv(args.out/f'{name}.csv', index=False, float_format='%.10g', lineterminator='\n')
    print('Aligned 2 x 9,600 Brown positions and 141,680 Gutenberg positions. Reference counts passed.')


if __name__ == '__main__':
    main()
