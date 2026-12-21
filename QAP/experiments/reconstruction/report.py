"""Assemble links and verify one entry per SAE feature and the held-out fit grid."""
import csv
import gzip
import json
from common import LAYERS, SIDES, OUT, RAW, WIDTH, pilot, read


def catalogs():
    table=[]
    count=0
    unclear_count=0
    format_only=0
    clipped=0
    lexical=[]
    used_tokens=set()
    with (OUT/'catalogs/fragments.json').open() as fp:fragments=json.load(fp)
    for layer in LAYERS:
        for side in SIDES:
            name=f'{layer}_{side}'
            sae=read(OUT/f'sae_{name}.json')
            assert sae['sha256']==pilot.digest(RAW/f'sae_{name}.pt')
            with gzip.open(OUT/'catalogs'/f'{name}.jsonl.gz','rt') as fp:
                rows=[json.loads(line) for line in fp]
            assert [r['feature'] for r in rows]==list(range(WIDTH))
            eligible=[r for r in rows if r['status']=='interpreted']
            for r in eligible:
                assert r['varying_fragments']>=20 and len(r['examples'])==5 and len(r['top20'])==20
                assert [x['fragment'] for x in r['examples']]==r['top20'][:5]
                for ex in r['examples']:
                    assert len(ex['tokens'])==len(ex['scores'])==len(ex['raw'])==64
                    assert [round(x*10/r['maximum']) for x in ex['raw']]==ex['scores']
            assert all(r['varying_fragments']<20 for r in rows if r['status']=='skipped')
            # Select one reproducible lexical example per side from native activations alone.
            # A candidate must have a single common alphabetic peak on all five fragments.
            examples=[]
            for row in eligible:
                if len({fragments[e['fragment']]['doc'] for e in row['examples']})<3:continue
                sets=[{t.strip().casefold() for t,s in zip(e['tokens'],e['scores']) if s==max(e['scores'])}
                      for e in row['examples']]
                if not all(len(x)==1 for x in sets) or len(set.union(*sets))!=1:continue
                token=next(iter(sets[0]))
                if token.isalpha() and len(token)>=3:
                    examples.append((row['varying_fragments'], -row['feature'], token, row['label']))
            if examples:
                _, idx, token, label=max((e for e in examples if e[2] not in used_tokens),default=max(examples))
                used_tokens.add(token)
                lexical.append(f"| {layer} | {'Read' if side=='z' else 'Write'} | {-idx} | *{token}* | {label.replace('|','/').replace(chr(10),' ')[:70]} |")
            unclear=sum(r['label'].strip(' .').lower()=='unclear' for r in eligible)
            unclear_count+=unclear
            format_only+=sum(bool(r.get("format_only_label")) for r in eligible)
            clipped+=sum(not r["ended"] for r in eligible)
            count+=len(eligible)
            table.append(f"| {layer} | {'Read' if side=='z' else 'Write'} | {sae['discovery_variance_explained']:.3f} | "
                         f"{len(eligible):,} | {unclear:,} | [Labels](catalogs/{name}.tsv) · [Annotated examples](catalogs/{name}.jsonl.gz) |")
    return table,count,unclear_count,lexical,format_only,clipped


def index_catalogs():
    table,n,unclear,lexical,format_only,clipped=catalogs()
    lines=['# Interpretability results for all twelve SAEs','',
           f'All {WIDTH*12:,} features have catalog entries. The explainer saw five annotated examples for each of the {n:,} eligible features. '
           f'Of these, {unclear:,} are marked unclear. This includes {format_only:,} empty or fragment-number-only labels and {clipped:,} responses reaching the generation limit. '
           'The TSV files pair suggested labels with observed peak tokens. The JSON Lines files also preserve the raw response, full token sequences, raw and rounded scores, ranks and IDs.','',
           '| Block | Side | Discovery reconstruction skill | Eligible | Unclear | Catalog |',
           '|---:|---|---:|---:|---:|---|',*[x.replace('(catalogs/','(') for x in table],'',
           '## Repeated peaks in the five discovery examples','',
           'In each row the same alphabetic token uniquely reached the highest rounded score in each of the five fragments. '
           'The fragments cover at least three documents. We prefer different tokens across rows and features that vary across many fragments. '
           'The last column is the explainer’s proposed label. The native peaks provide a direct check on that interpretation.','',
           '| Block | Side | Feature | Repeated peak token | Explainer label |','|---:|---|---:|---|---|',*lexical,'',
           '[Sampling, filters and search commands](../../../../REPRODUCE.md) · [Prompt and model revision](explainer.json)']
    (OUT/'catalogs/README.md').write_text('\n'.join(lines)+'\n')
    return table,n,unclear,lexical,format_only,clipped


def main():
    table,n,unclear,lexical,format_only,clipped=index_catalogs()
    with (OUT/'curves.csv').open() as fp:
        reader=csv.DictReader(fp)
        assert reader.fieldnames==['layer','penalty','average_out_degree','test_mse']
        curves=list(reader)
    assert len({(r['layer'],r['penalty']) for r in curves})==len(curves)
    note=['# Six-layer Qwen MLP routing study','',
        '[Overlaid curves (PNG)](mse_vs_out_degree_overlay.png) · [Router curves (PDF)](curves.pdf) · [All fitted penalties and test values](curves.csv) · [Protocol and rerun commands](../../../REPRODUCE.md)','',
        'The test set contains 9,600 native MLP writes from 100 Brown documents. Each test context uses sentences excluded from training and discovery. '
        'Each layer and penalty uses the same positions. The intercept-only fit predicts the corresponding training-mean write.','',
        '![Held-out reconstruction MSE against average out-degree for six Qwen MLPs](curves.png)','',
        'The horizontal axis counts exact nonzero coefficients per read feature, including disconnected features. The vertical axis is raw mean squared error per native write coordinate. Each panel has its own vertical scale. Raw MSE comparisons across layers also reflect differences in the magnitude of their native writes.','',
        '| Block | Intercept-only test MSE | Weakest penalty, average out-degree | Weakest penalty, test MSE |',
        '|---:|---:|---:|---:|']
    for l in LAYERS:
        group=[r for r in curves if int(r['layer'])==l]
        assert len(group)>=7 and float(group[0]['average_out_degree'])==0
        note.append(f"| {l} | {float(group[0]['test_mse']):.6g} | {float(group[-1]['average_out_degree']):.4g} | {float(group[-1]['test_mse']):.6g} |")
    decreasing = []
    for layer in LAYERS:
        errors = [float(r['test_mse']) for r in curves if int(r['layer']) == layer]
        if all(a > b for a, b in zip(errors, errors[1:])):
            decreasing.append(str(layer))
    note += ['', 'Test MSE decreased at every step toward weaker regularization in blocks '
             + ', '.join(decreasing) + '.', '',
        '## Feature catalogs','', '[Searchable index for all twelve SAEs](catalogs/README.md)','',
        f'Of the {WIDTH*12:,} dictionary features, {n:,} varied in at least 20 discovery fragments and received a blinded explanation attempt. '
        f'{unclear:,} eligible features have a saved label of *unclear*. The explainer supplied only an empty label or fragment numbers for {format_only:,} and reached its generation limit for {clipped:,}. Raw responses and observed peaks are retained in both cases. '
        'The catalogs include every feature ID, its eligibility status, and the actual token scores used to interpret it.','',
        'Discovery reconstruction skill is the fraction of squared error removed relative to the training mean for that SAE’s own native target. '
        'The interpretability sample contains 177 unique 64-token fragments from 63 discovery documents. The one-fragment-per-line rule restricts this evidence to long Brown lines. Five high-scoring fragments supply each explanation. '
        'The local instruction-tuned model can describe a passage topic or suggest a grammatical label that the marked tokens do not support. Check the annotated panel before using a label as evidence.','',
        '| Block | Side | Discovery reconstruction skill | Eligible | Unclear | Catalog |',
        '|---:|---|---:|---:|---:|---|',*table,'',
        '## Examples grounded in the native activations','',
        'For each SAE with a qualifying example, the same case-folded alphabetic token of at least three letters uniquely attained the rounded maximum in each of five discovery fragments. We require at least three documents and choose the feature varying across the most fragments, preferring a peak token not already shown above. These are descriptions of the five selected fragments; generalization of their labels has not been tested. The final column quotes the machine-suggested label for comparison.','',
        '| Block | Side | Feature | Repeated peak token | Explainer label |','|---:|---|---:|---|---|',*lexical,'',
        '[Frozen checkpoint hashes and convergence certificates](frozen_path.json) · [Token and document provenance](windows.json.gz) · [Explainer prompt and revision](catalogs/explainer.json)']
    (OUT/'REPORT.md').write_text('\n'.join(note)+'\n')


if __name__=='__main__':main()
