"""Publish human-searchable labels alongside measured peaks, preserving the raw model text."""
from collections import Counter
import csv
import gzip
import json
import re
from common import OUT

CAT=OUT/'catalogs'


def publish(catalog=CAT, expected_count=12):
    for src in sorted(catalog.glob('*.jsonl.gz')):
        stem=src.name.split('.')[0]
        # Previously published dictionaries already contain the measured peaks.
        with (catalog/(stem+'.tsv')).open() as index:
            if 'peak_tokens_by_fragment' in index.readline().split():continue
        with gzip.open(src,'rt') as f:rows=[json.loads(line) for line in f]
        destination=catalog/(stem+'.tsv')
        with gzip.open(src.with_suffix('.tmp'),'wt',encoding='utf8') as archive,destination.with_suffix('.tmp.tsv').open('w') as index:
            cols=('feature','varying_fragments','status','label','peak_tokens_by_fragment','observed_peak_summary','explanation')
            out=csv.DictWriter(index,fieldnames=cols,delimiter='\t',extrasaction='ignore')
            out.writeheader()
            for r in rows:
                r['peak_tokens_by_fragment']=[]
                r['observed_peak_summary']=''
                if r['status']=='interpreted':
                    original=r.setdefault('parsed_model_label',r['label'])
                    label=re.sub(r'^\s*(?:(?:short\s+)?label\s*:\s*)+','',original,flags=re.I).strip()
                    generic=re.fullmatch(r'(?:the )?fragments?\b[\s\d,#&–—+\-.]*(?:and\s*\d+)?[\s.]*',label,re.I)
                    r['format_only_label']=bool(generic or not label)
                    r['label']='unclear' if r['format_only_label'] else label
                    for e in r['examples']:
                        r['peak_tokens_by_fragment'].append(list(dict.fromkeys(t for t,s in zip(e['tokens'],e['scores']) if s==max(e['scores']))))
                    normalized=[{t.strip().casefold() for t in group} for group in r['peak_tokens_by_fragment']]
                    support=Counter(t for group in normalized for t in sorted(group))
                    token,k=support.most_common(1)[0]
                    if k>=2:
                        r['observed_peak_summary']=f"{token!r} attains the maximum in {k}/5 fragments (case-folded; ties included)."
                    else:r['observed_peak_summary']='The five fragments have different peak tokens.'
                archive.write(json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n')
                out.writerow({**r,'peak_tokens_by_fragment':json.dumps(r['peak_tokens_by_fragment'],ensure_ascii=False)})
        src.with_suffix('.tmp').replace(src)
        destination.with_suffix('.tmp.tsv').replace(destination)
    if len(list(catalog.glob('*.jsonl.gz')))!=expected_count:raise ValueError('Missing feature catalogs')


if __name__=='__main__':publish()
