"""Appendices C and H. Extract frozen results on CPU, then render from compact CSVs."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


BLOCKS = (0, 3, 9, 15, 21, 27)
QWEN = 'Qwen2.5-1.5B'
SEVEN = 'Qwen2.5-7B'
GEMMA = 'Gemma 3 1B'
FEATURE_METRICS = ('read_coactivation', 'write_coactivation', 'incoming_exclusivity', 'outgoing_exclusivity')
POOLED = ['sign_mean_pct', 'edge_rae_mean', 'edge_win_pct']
BY_BLOCK = ['sign_mean_pct', 'sign_sd_pp', 'edge_rae_mean', 'edge_rae_sd',
            'full_rae_mean', 'full_rae_sd', 'edge_win_pct']


def read(path, **kw):
    return pd.read_csv(path, float_precision='round_trip', **kw)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_selection(folder, pearson=False):
    """Check the archived winner at each cap against all feasible candidates."""
    if not pearson:
        for filename, expected in json.loads((folder/'selection_lock.json').read_text()).items():
            assert digest(folder/filename) == expected, filename
    selected = read(folder/('pearson_selections.csv' if pearson else 'routers.csv'))
    candidates = read(folder/('pearson_candidates.csv' if pearson else 'candidates.csv'))
    for r in selected.itertuples():
        pool = candidates[(candidates.block == r.block) & (candidates.degree <= r.budget)]
        assert r.sha256 == pool.loc[pool.validation_mse.idxmin(), 'sha256']
    return selected.set_index(['block', 'budget'], verify_integrity=True)


def check_samples(exp):
    """Recreate split fingerprints from token IDs and the stored position masks."""
    output = exp/'scaling/results'
    meta = json.loads((output/'inputs.json').read_text())
    manifest = output/'test_samples.json'
    assert digest(manifest) == meta['test_samples_sha256']
    samples = json.loads(manifest.read_text())
    with gzip.open(exp/'reconstruction/results/windows.json.gz', 'rt') as f:
        windows = json.load(f)
    original = json.loads((exp/'generalization/results/qwen/checks.json').read_text())['split_fingerprints']
    tests = samples['passages']
    assert len(tests) == len(windows['test']) == 100
    matched_rows = []
    for index, (w, p) in enumerate(zip(windows['test'], tests)):
        assert w['doc'] == p['doc'] and w['positions'] == p['matched']
        m, e = set(p['matched']), set(p['expanded'])
        assert len(m) == len(p['matched']) == 96 and len(e) == len(p['expanded']) == 225
        assert m < e and len(e - m) == 129
        matched_rows.extend(windows_row + 225 * index
                            for windows_row, pos in enumerate(p['expanded']) if pos in m)
    assert samples['matched_rows'] == matched_rows and samples['expanded_count'] == 22500
    for key in ['train', 'discovery', 'test', 'test_expanded']:
        split = key.split('_')[0]
        items = []
        for num, w in enumerate(windows[split]):
            positions = tests[num]['expanded'] if key == 'test_expanded' else w['positions']
            for i in positions:
                items.append((split, len(items), w['doc'], i, w['ids'][i]))
        sha = hashlib.sha256(json.dumps(items, separators=(',', ':')).encode()).hexdigest()
        assert meta['split_fingerprints'][key] == sha
        if key != 'test_expanded':
            assert original[key] == sha
    docs = {p['doc'] for p in tests}
    assert len(docs) == 100 and not docs.intersection(w['doc'] for w in windows['discovery'])
    return docs


def activity(tails):
    """Conditional coactivation at M=2, one observation per supported focal feature."""
    rows = tails[(tails['T'] == 2) & tails.corrected_eligible]
    assert rows.feature.is_unique and rows.degree.ge(2).all() and rows.support.ge(48).all()
    assert rows.active_hits.between(0, rows.support).all()
    return rows.active_hits / rows.support


def estimators(exp, docs, data):
    p2, p4 = exp/'routing_structure/results', exp/'transcoder_comparison/results'
    matched = read(p4/'paired_mse.csv').set_index(['block', 'budget'], verify_integrity=True)
    by_doc = read(p4/'document_mse.csv.gz').pivot(
        index=['block', 'budget', 'method'], columns='doc', values='mse')
    assert set(by_doc.columns) == docs and by_doc.shape == (54, 100) and by_doc.notna().all().all()
    intervals = read(p4/'paired_intervals.csv')
    assert intervals.documents.eq(100).all() and intervals.positions.eq(9600).all()
    for contrast in intervals.itertuples():
        losses = by_doc.loc[contrast.block, contrast.budget]
        np.testing.assert_allclose((losses.loc[contrast.left] - losses.loc[contrast.right]).mean(),
                                   contrast.difference)
    graph = read(p4/'router_comparison.csv').set_index(['block', 'budget', 'estimator'])
    tc = read(p4/'transcoders.csv').set_index('block')
    assert (tc.final_epoch == 18).all() and tc.width.eq(2048).all() and tc.k.eq(16).all()
    q = read(exp/'generalization/results/qwen/quality.csv').query("method == 'qap'").set_index(['block', 'cap'])
    assert q.positions.eq(9600).all() and q.coordinates.eq(1536).all()
    methods = {'l1': ('Reconstruction', checked_selection(p2), p2),
               'correlation': ('Correlation', checked_selection(p4, True), p4/'pearson_graph')}
    rows = []
    for (b, cap), pair in matched.iterrows():
        quality = q.loc[b, cap]
        var = quality.test_variance
        np.testing.assert_allclose([tc.loc[b, 'test_mse'], by_doc.loc[(b, cap, 'transcoder')].mean()],
                                   pair.transcoder_test_mse)
        item = dict(block=b, cap=cap, positions=9600, test_variance=var,
                    transcoder_sha256=tc.loc[b, 'final_sha256'], transcoder_mse=tc.loc[b, 'test_mse'],
                    transcoder_nmse=tc.loc[b, 'test_mse']/var)
        for method, (name, selected, _) in methods.items():
            g = graph.loc[b, cap, name]
            fit = selected.loc[b, cap]
            assert g.sha256 == fit.sha256 and g.router == fit.router
            field = name.lower()
            np.testing.assert_allclose([fit.nonzero/2048, pair[field+'_degree']], g.degree)
            np.testing.assert_allclose([by_doc.loc[(b, cap, field)].mean(), pair[field+'_test_mse']], g.test_mse)
            if method == 'l1':
                np.testing.assert_allclose([g.test_mse, g.degree], [quality.mse, quality.degree])
            item.update({method+'_'+k: v for k, v in dict(
                router=g.router, sha256=g.sha256, degree=g.degree, mse=g.test_mse, nmse=g.test_mse/var).items()})
        rows.append(item)
    points = pd.DataFrame(rows).sort_values(['block', 'cap'])
    assert len(points) == 18 and points.l1_sha256.nunique() == 17 and points.correlation_sha256.nunique() == 18
    assert (points.transcoder_nmse < points[['l1_nmse', 'correlation_nmse']].min(axis=1)).all()
    assert (points.correlation_nmse < points.l1_nmse).sum() == 16
    assert round(points.transcoder_nmse.mean(), 4) == .5817
    points.to_csv(data/'fig_C1_estimators.csv', index=False)

    rows = []
    populations = {}
    for method, (name, _, folder) in methods.items():
        edges = read(folder/'deletion.csv.gz').query('budget == 4 and bp == 50')
        tails = read(folder/'tails.csv.gz').query('budget == 4 and bp == 50')
        for p in points.query('cap == 4').to_dict('records'):
            b = p['block']
            g = graph.loc[b, 4, name]
            e = edges[edges.block == b]
            t = tails[tails.block == b]
            assert e.router.eq(g.router).all() and t.router.eq(g.router).all()
            assert e.source_support.ge(48).all() and e.D.notna().all() and len(e) == g.deletion_edges
            row = dict(block=b, method=method, cap=4, nmse=p[method+'_nmse'], degree=g.degree,
                       helpful=(e.D > 0).sum(), eligible_edges=len(e), helpful_pct=100*(e.D > 0).mean())
            np.testing.assert_allclose(row['helpful_pct'], 100*g.deletion_positive)
            for direction, side, field in [('in', 'read', 'reuse'), ('out', 'write', 'fanout')]:
                rates = activity(t[t.direction == direction])
                assert len(rates) == g[field+'_capable']
                np.testing.assert_allclose(rates.mean(), g[field+'_corrected'])
                row[side+'_coactivation_pct'] = 100*rates.mean()
                row[side+'_coactivation_n'] = len(rates)
                row[side+'_coactivation_sd_pct'] = 100*rates.std(ddof=0)
                populations.setdefault((method, side), []).append(100*rates.to_numpy())
            rows.append(row)
    detail = pd.DataFrame(rows)
    detail.to_csv(data/'tab_C1_by_block.csv', index=False)
    metrics = ['nmse', 'degree', 'helpful_pct', 'write_coactivation_pct', 'read_coactivation_pct']
    means = detail.groupby('method', sort=False)[metrics].mean()
    np.testing.assert_array_equal(means.round(dict(zip(metrics, [4, 2, 1, 1, 1]))).to_numpy(),
                                  [[.7225, 2.03, 98.4, 26., 21.9], [.6740, 4., 78.1, 23.6, 27.1]])
    for (method, side), blocks in populations.items():
        # Center every feature on the six-block mean, including differences between blocks.
        assert len(blocks) == len(BLOCKS) and all(len(x) for x in blocks)
        values = np.concatenate(blocks)
        weights = np.concatenate([np.full(len(x), 1/(len(blocks)*len(x))) for x in blocks])
        center = means.loc[method, side+'_coactivation_pct']
        np.testing.assert_allclose(np.dot(weights, values), center, rtol=0, atol=1e-12)
        means.loc[method, side+'_coactivation_sd_pct'] = np.sqrt(np.dot(weights, (values-center)**2))
    means.to_csv(data/'tab_C1_estimators.csv')


def with_interventions(frame, exp):
    """Join by model, sample and block. Keep the matched 7B block rows in the CSV."""
    by_block = 'block' in frame
    columns = BY_BLOCK if by_block else POOLED
    base = frame.drop(columns=columns, errors='ignore')
    root = exp/'population_interventions'
    sources = [root/f'{name}/results/{name}_summary.csv' for name in ('gemma', 'qwen7b')]
    scores = pd.concat([read(p, dtype={'block': str}) for p in sources], ignore_index=True)
    np.testing.assert_allclose(scores.edge_win_pct, 100*scores.n_edge_wins/scores.n_rae)
    levels = {'gemma_9600': (GEMMA, 'ordinary'), 'qwen7b_9600': (SEVEN, 'matched'),
              'qwen7b_22500': (SEVEN, 'expanded')}
    assert set(scores['sample']) == set(levels)
    scores['model'], scores['sample'] = zip(*(levels[s] for s in scores['sample']))
    if by_block:
        scores = scores[scores.block != 'all'].copy()
        scores['block'] = scores.block.astype(int)
        scores = scores.rename(columns={'n_edges': 'eligible_edges'})
        keys = ['model', 'sample', 'block', 'eligible_edges']
        result = base.merge(scores[keys + columns], on=keys, how='left', validate='1:1')
    else:
        scores = scores[scores.block == 'all'].copy()
        scores.loc[scores['sample'] == 'expanded', 'model'] += ' expanded'
        edges = read(root/'results/edges.csv.gz').query("subset == 'all'")
        defined = edges.edge_error.dropna()
        assert (len(edges), len(defined), int((defined < 1).sum())) == (22108, 22108, 20968)
        first = pd.DataFrame([dict(model=QWEN, sign_mean_pct=edges.edge_sign.mean(),
                                   edge_rae_mean=defined.mean(), edge_win_pct=100*(defined < 1).sum()/len(defined))])
        pooled = pd.concat([first, scores[['model', *columns]]], ignore_index=True)
        result = base.merge(pooled, on='model', how='left', validate='1:1')
    assert np.isfinite(result[columns]).all().all()
    return result


def model_scores(exp, archived, data):
    """Compute H.1 and the model comparison from the same eligible focal features."""
    p2 = exp/'routing_structure/results'
    qwen_tails = read(p2/'tails.csv.gz').query('budget == 4 and bp == 50')
    qwen_pairs = read(p2/'pairs.csv.gz').query(
        "budget == 4 and bp == 50 and cohort == 'ordinary' and neighbor_minimum == 10 and retained")
    gemma, seven = exp/'generalization/results/gemma', exp/'scaling/results'
    replay = read(archived/'7b_nmse_replay.csv').set_index(['block', 'sample'], verify_integrity=True)
    gemma_blocks = sorted(read(gemma/'structure.csv').block.unique())
    assert len(gemma_blocks) == 6
    rows = []
    features = {}
    for model, blocks in [(QWEN, BLOCKS), (GEMMA, gemma_blocks), (SEVEN, BLOCKS)]:
        for b in blocks:
            folder = {QWEN: exp/'generalization/results/qwen', GEMMA: gemma, SEVEN: seven/f'blocks/{b}'}[model]
            graph = p2 if model == QWEN else folder
            fit = checked_selection(graph).loc[b, 4]
            ranks = read(graph/'validation_pairs.csv.gz')
            ranks = ranks[(ranks.block == b) & (ranks.router == fit.router)]
            s = read(folder/'structure.csv')
            q = read(folder/'quality.csv').query("method == 'qap' and cap == 4").set_index('block').loc[b]
            for entry in s[s.block == b].to_dict('records'):
                sample = entry.get('sample', 'ordinary')
                score = q
                if model == SEVEN:
                    score = replay.loc[b, sample]
                    assert score.router == fit.router and score.cap == 4
                    if sample == 'matched':
                        for field in ['mse', 'test_variance', 'nmse']:
                            np.testing.assert_allclose(score[field], q[field], rtol=1e-5)
                        score = q  # Match the original Table 6 row to its published precision.
                assert entry['positions'] == score.positions == (22500 if sample == 'expanded' else 9600)
                assert fit.router == entry['router'] and entry['cutoff'] == 48
                np.testing.assert_allclose([score.degree, entry['degree']], fit.degree)
                nmse = score.mse / score.test_variance
                helpful = entry['helpful'] / entry['edges']
                np.testing.assert_allclose([nmse, helpful], [score.nmse, entry['helpful_fraction']])
                row = dict(model=model, sample=sample, display=sample != 'matched', block=b,
                           positions=int(score.positions), cap=4, router=fit.router, sha256=fit.sha256,
                           degree=fit.degree, mse=score.mse, test_variance=score.test_variance, nmse=nmse,
                           helpful=entry['helpful'], eligible_edges=entry['edges'], helpful_pct=100*helpful)
                for direction, side, name, field in [
                        ('in', 'read', 'incoming', 'reuse'), ('out', 'write', 'outgoing', 'fanout')]:
                    if model == QWEN:
                        tails = qwen_tails[(qwen_tails.block == b) & (qwen_tails.direction == direction)]
                        pairs = qwen_pairs[(qwen_pairs.block == b) & (qwen_pairs.direction == direction)]
                        assert tails.router.eq(fit.router).all() and pairs.router.eq(fit.router).all()
                    else:
                        key = 'gemma' if model == GEMMA else '7b'
                        stem = f'{key}_{sample}_{b}_{direction}'
                        tails = read(archived/f'{stem}_tails.csv.gz')
                        pairs = read(archived/f'{stem}_pairs.csv.gz')
                    freq = activity(tails)
                    assert len(freq) == entry[field+'_capable']
                    np.testing.assert_allclose(freq.mean(), entry[field])
                    row[side+'_coactivation_pct'] = 100*freq.mean()
                    row[side+'_coactivation_sd_pct'] = 100*freq.std(ddof=0)
                    row[side+'_coactivation_n'] = len(freq)
                    assert len(pairs) == entry[field+'_supported'] and pairs.feature.is_unique
                    assert pairs.retained.all() and pairs.neighbor_minimum.eq(10).all()
                    selected = ranks[ranks.direction == direction].set_index('feature').loc[pairs.feature]
                    np.testing.assert_array_equal(selected[['j1', 'j2']], pairs[['j1', 'j2']])
                    smaller = np.minimum(pairs.n1, pairs.n2)
                    assert pairs.n.ge(48).all() and smaller.ge(10).all() and pairs.joint.between(0, smaller).all()
                    exclusive = 1 - pairs.joint/smaller
                    if model != QWEN:  # Phase 2 stores counts without E.
                        np.testing.assert_allclose(exclusive, pairs.E)
                    row[name+'_exclusivity'] = exclusive.mean()
                    row[name+'_exclusivity_sd'] = exclusive.std(ddof=0)
                    row[name+'_exclusivity_n'] = len(pairs)
                    features[model, sample, b, side+'_coactivation'] = 100*freq.to_numpy()
                    features[model, sample, b, name+'_exclusivity'] = exclusive.to_numpy()
                rows.append(row)
    result = pd.DataFrame(rows)
    appendix = result[result.model != QWEN]
    assert len(appendix) == 18 and appendix.display.sum() == 12
    check = result.query("sample == 'expanded' and block == 3").iloc[0]
    assert (check.helpful, check.eligible_edges) == (1355, 2719)
    summary = []
    for (model, sample), block in result.groupby(['model', 'sample'], sort=False):
        assert len(block) == 6 and block.block.is_unique
        row = dict(model=model + (' expanded' if sample == 'expanded' else ''),
                   block_averaged_nmse=block.nmse.mean(),
                   helpful_signed_edges_pct=100*block.helpful.sum()/block.eligible_edges.sum())
        for metric in FEATURE_METRICS:
            unit = '_pct' if metric.endswith('_coactivation') else ''
            values = [features[model, sample, b, metric] for b in block.block]
            # Equal block mass, then equal feature mass within each block.
            mean = block[metric+unit].mean()
            variance = np.mean([np.mean((x - mean)**2) for x in values])
            # Check both components independently from the per-block statistics.
            within = block[metric+'_sd'+unit]**2
            between = (block[metric+unit] - mean)**2
            np.testing.assert_allclose(variance, (within + between).mean(), rtol=1e-13)
            row[metric+'_mean'+unit] = mean
            row[metric+'_sd'+unit] = np.sqrt(variance)
            row[metric+'_count'] = sum(map(len, values))
        summary.append(row)
    summary = pd.DataFrame(summary)
    np.testing.assert_array_equal(summary.block_averaged_nmse.round(4), [.7225, .5673, .6265, .6151])
    appendix = with_interventions(appendix, exp)
    appendix.sort_values(['model', 'sample', 'block']).to_csv(data/'tab_H1_by_block.csv', index=False)
    with_interventions(summary, exp).to_csv(data/'06_models.csv', index=False)


def extract(experiment_root, data, *, from_runs):
    exp = experiment_root/'experiments'
    estimators(exp, check_samples(exp), data)
    source = experiment_root/('runs/paper_figures' if from_runs else 'paper_figures/data')
    model_scores(exp, source, data)


def model_table(source, out):
    """Append intervention statistics to each existing structural row."""
    by_block = source.stem == 'tab_H1_by_block'
    frame = read(source)
    if by_block:
        frame = frame[frame.display]
    headers = [
        ' & ' * (4 if by_block else 3),
        r'\cmidrule(lr){5-6}\cmidrule(lr){7-8}' if by_block else r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
        r'Model & ' + ('Block & ' if by_block else '') +
        r'NMSE & \shortstack{Helpful\\edges (\%)} & Read (\%) & Write (\%) & Incoming & Outgoing',
    ]
    headers[0] += (r'\multicolumn{2}{c}{Coactivation} & '
                   r'\multicolumn{2}{c}{Non-overlap} & ')
    headers[0] += r'\multicolumn{' + ('4' if by_block else '3') + r'}{c}{Intervention} \\'
    headers[1] += r'\cmidrule(lr){9-12}' if by_block else r'\cmidrule(lr){8-10}'
    headers[2] += r' & \shortstack{Sign\\agreement (\%)}'
    if by_block:
        headers[2] += r' & Edge RAE & \shortstack{Full-column\\RAE} & \shortstack{Edges with\\edge RAE $<1$ (\%)} \\'
    else:
        headers[2] += r' & \shortstack{Edge\\RAE} & \shortstack{Edges with\\RAE $< 1$ (\%)} \\'
    rows = []
    current = None
    for r in frame.to_dict('records'):
        if by_block:
            label = ''
            if current != r['model']:
                if current:
                    rows.append(r'\midrule')
                current = r['model']
                label = current
                if r['sample'] == 'expanded':
                    # Keep the first line level with block 0 and use the empty label cell below.
                    label = (r'\smash{\begin{tabular}[t]{@{}l@{}}' + current +
                             r'\\expanded\end{tabular}}')
            cells = [label, str(r['block']), f"{r['nmse']:.3f}", f"{r['helpful_pct']:.1f}"]
        else:
            cells = [r['model'], f"{r['block_averaged_nmse']:.3f}", f"{r['helpful_signed_edges_pct']:.1f}"]
        for metric in FEATURE_METRICS:
            unit, places = ('_pct', 1) if metric.endswith('_coactivation') else ('', 3)
            mean = r[metric + ('' if by_block else '_mean') + unit]
            sd = r[metric + '_sd' + unit]
            cells.append(rf'\({mean:.{places}f}\,({sd:.{places}f})\)')
        if by_block:
            for mean, sd, digits in [('sign_mean_pct', 'sign_sd_pp', 1),
                                     ('edge_rae_mean', 'edge_rae_sd', 3),
                                     ('full_rae_mean', 'full_rae_sd', 3)]:
                cells.append(rf'\({r[mean]:.{digits}f}\,({r[sd]:.{digits}f})\)')
        else:
            cells.extend([f"{r['sign_mean_pct']:.1f}", f"{r['edge_rae_mean']:.3f}"])
        cells.append(f"{r['edge_win_pct']:.1f}")
        rows.append(' & '.join(cells) + r' \\')
    spec = 'l' + 'c' * (11 if by_block else 9)
    padding = '2.5pt' if by_block else '3pt'
    lines = [r'\begingroup%', r'\footnotesize%', r'\setlength{\tabcolsep}{' + padding + '}%',
             r'\renewcommand{\arraystretch}{1.22}%']
    body = [r'\begin{tabular}{@{}' + spec + r'@{}}', r'\toprule', *headers,
            r'\midrule', *rows, r'\bottomrule']
    # Anchor each full-height rule at a column boundary in a zero-height row.
    boundaries = (4, 6, 8) if by_block else (3, 5, 7)
    dividers = {col: r'\qapRule{\qapStroke}' for col in boundaries}
    if not by_block:
        dividers[1] = r'\qapRule{\qapStroke\kern\doublerulesep\qapStroke}'
    anchors = [r'\omit' + dividers.get(col, '') for col in range(1, len(spec) + 1)]
    # Suppress whitespace after each rule so the stroke stays centered in the gap.
    divider_row = '&'.join(anchors).replace('}&', '}%\n  &')
    lines.extend([r'\def\qapModels#1{%', *body, '#1%', r'\end{tabular}%', '}%',
                  r"""\sbox0{\qapModels{}}%
\edef\qapBase{\the\dimexpr\belowbottomsep+.5\heavyrulewidth\relax}%
\edef\qapHeight{\the\dimexpr\ht0+\dp0-\qapBase-\abovetopsep-.5\heavyrulewidth\relax}%
\def\qapStroke{\vrule width\arrayrulewidth height\qapHeight depth0pt}%
\def\qapRule#1{\hfill\makebox[0pt]{\raisebox{\qapBase}[0pt][0pt]{#1}}}%
\def\qapDividers{%
  """ + divider_row + r"""\cr
}%
\resizebox{\linewidth}{!}{\qapModels{\qapDividers}}%"""])
    lines.append(r'\endgroup%')
    (out/f'{source.stem}.tex').write_text('\n'.join(lines)+'\n')


def tables(data, out):
    def table(stem, spec, headers, rows):
        if len(spec) <= 4:
            begin = r'\begin{tabular}{@{}' + r'@{\hspace{20pt}}'.join(spec) + r'@{}}'
            end = r'\end{tabular}%'
        else:
            begin = r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}' + spec + r'@{}}'
            end = r'\end{tabular*}%'
        lines = [r'\begingroup%', r'\small%', r'\setlength{\tabcolsep}{3pt}%',
                 r'\renewcommand{\arraystretch}{1.15}%', begin,
                 r'\toprule', *headers, r'\midrule', *rows, r'\bottomrule', end, r'\endgroup%']
        (out/f'{stem}.tex').write_text('\n'.join(lines)+'\n')

    stats = read(data/'tab_C1_estimators.csv').set_index('method')
    metrics = [
        ('NMSE', 'nmse', 4), ('Realized average out-degree', 'degree', 2),
        (r'Helpful edges (\%)', 'helpful_pct', 1),
        (r'Write coactivation at $M=2$ (\%)', 'write_coactivation_pct', 1),
        (r'Read coactivation at $M=2$ (\%)', 'read_coactivation_pct', 1)]

    def value(method, col, prec):
        mean = f'{stats.loc[method, col]:.{prec}f}'
        if col.endswith('_coactivation_pct'):
            sd = stats.loc[method, col.replace('_pct', '_sd_pct')]
            return rf'\({mean}\,({sd:.{prec}f})\)'
        return mean

    table('tab_C1_estimators', 'lcc', [r'Metric & $\ell_1$ router & Correlation router \\'],
          [f"{label} & {value('l1', col, prec)} & {value('correlation', col, prec)} "
           + r'\\' for label, col, prec in metrics])
    model_table(data/'tab_H1_by_block.csv', out)
    model_table(data/'06_models.csv', out)


def plot_estimators(points, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    fig, axes = plt.subplots(2, 3, figsize=(5.95, 3.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.092, right=.99, bottom=.211, top=.943, hspace=.36, wspace=.16)
    for b, ax in zip(BLOCKS, axes.flat):
        panel = points[points.block == b].sort_values('cap')
        for method, label, color, line, marker, size, fill in [
                ('l1', r'$\ell_1$ router', '#3b5687', '-', 'o', 4, '#3b5687'),
                ('correlation', 'Correlation router', '#a34d21', '--', 's', 5, 'none')]:
            # One point for a fit selected under multiple caps (block 3).
            fits = panel.drop_duplicates(method+'_sha256')
            assert fits[method+'_degree'].gt(0).all()
            ax.plot(fits[method+'_degree'], fits[method+'_nmse'], label=label, color=color,
                    linestyle=line, linewidth=1.1, marker=marker, ms=size, mfc=fill, mew=.85)
        assert panel.transcoder_nmse.nunique() == 1
        ax.axhline(panel.transcoder_nmse.iloc[0], ls=(0, (1.3, 1.6)),
                   lw=1.15, color='.18', label='Transcoder')
        ax.set_title(f'Block {b}', pad=4)
        ax.set(xscale='log', xlim=(.115, 20), ylim=(.28, 1.0))
        ax.set_xticks([.25, 1, 4, 16], ['0.25', '1', '4', '16'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([.4, .6, .8, 1.])
        ax.set_axisbelow(True)
        ax.grid(axis='y', linewidth=.4, color='.86')
    fig.text(.02, .577, 'NMSE', ha='center', va='center', rotation=90, size=10)
    fig.text(.54, .108, 'Average Out-Degree', ha='center', va='center', size=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='lower center', ncol=3, fontsize=9,
               columnspacing=1.8, borderaxespad=.2, handletextpad=.6)
    fig.savefig(out/'fig_C1_estimators.pdf')
    plt.close(fig)


def render(data, out, table_dir):
    import matplotlib.pyplot as plt

    tables(data, table_dir)
    with plt.rc_context({'font.size': 8, 'axes.titlesize': 10, 'axes.linewidth': .55,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'xtick.major.size': 2, 'ytick.major.size': 2,
                         'xtick.major.pad': 2, 'ytick.major.pad': 2,
                         'figure.constrained_layout.use': False}):
        plot_estimators(read(data/'fig_C1_estimators.csv'), out)
