# -*- coding: utf-8 -*-
"""
Reproduce selected IR ensemble submission.

Input files in this folder:
- inputs/6_06_base.csv: current safe best baseline (JSONL content, .csv extension)
- inputs/7_01.csv: Qwen pool-rerank result (failed if used directly, but useful for tail candidates)
- inputs/7_01_candidate_reranker_scores.csv: Qwen reranker scores from 7_01
- inputs/eval.jsonl: evaluation order
- inputs/documents.jsonl: optional document text for reference fields

Outputs:
- 7_03.csv
- results/7_03_validation_summary.csv
- results/7_03_change_summary_vs_6_06.csv
- results/7_03_changed_rows_vs_6_06.csv
"""
import argparse, json, re
from pathlib import Path
from collections import defaultdict
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / 'inputs'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

BASE_PATH = INPUT_DIR / '6_06_base.csv'
RERANK_PATH = INPUT_DIR / '7_01.csv'
SCORES_PATH = INPUT_DIR / '7_01_candidate_reranker_scores.csv'
EVAL_PATH = INPUT_DIR / 'eval.jsonl'
DOCS_PATH = INPUT_DIR / 'documents.jsonl'
OUTPUT_PATH = BASE_DIR / '7_03.csv'


def read_jsonl(path):
    rows=[]
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def load_docs():
    docs = {}
    if not DOCS_PATH.exists():
        return docs
    for r in read_jsonl(DOCS_PATH):
        did = r.get('docid') or r.get('doc_id') or r.get('id')
        if did:
            docs[did] = r.get('content', '')
    return docs


def make_refs(topk, score_map=None, docs=None):
    refs=[]
    docs = docs or {}
    score_map = score_map or {}
    for did in topk:
        ref={'score': score_map.get(did)}
        if did in docs:
            ref['content'] = docs[did][:500]
        refs.append(ref)
    return refs


def parse_sources(s):
    srcs=set()
    for part in str(s).split('|'):
        if ':r' in part:
            srcs.add(part.split(':r')[0])
    return srcs


def validate(rows, eval_order=None):
    eids=[r.get('eval_id') for r in rows]
    d={r.get('eval_id'):r for r in rows}
    return {
        'row_count': len(rows),
        'topk_row_count': sum(bool(r.get('topk')) for r in rows),
        'blank_row_count': sum(not bool(r.get('topk')) for r in rows),
        'duplicate_eval_id_count': len(eids) - len(set(eids)),
        'bad_topk_len_count': sum(len(r.get('topk', [])) not in (0, 3) for r in rows),
        'eval_id_57_blank': len(d.get(57, {}).get('topk', [])) == 0,
        'eval_id_103_blank': len(d.get(103, {}).get('topk', [])) == 0,
        'matches_eval_order': (eval_order is None or eids == eval_order),
    }


def diff_summary(base, new, public_n=110):
    b={r['eval_id']:r for r in base}
    n={r['eval_id']:r for r in new}
    order=[r['eval_id'] for r in base]
    details=[]
    for pos,eid in enumerate(order):
        bt=b[eid].get('topk', [])
        nt=n[eid].get('topk', [])
        if bt != nt:
            details.append({
                'eval_id': eid,
                'pos': pos,
                'section': 'public' if pos < public_n else 'private',
                'top1_changed': bool(bt) and bool(nt) and bt[0] != nt[0],
                'base_topk': json.dumps(bt, ensure_ascii=False),
                'new_topk': json.dumps(nt, ensure_ascii=False),
                'query': b[eid].get('standalone_query') or n[eid].get('standalone_query', ''),
            })
    rows=[]
    for sec in ['public', 'private', 'all']:
        rs = details if sec == 'all' else [x for x in details if x['section'] == sec]
        rows.append({
            'section': sec,
            'topk_changed': len(rs),
            'top1_changed': sum(x['top1_changed'] for x in rs),
            'top2_top3_only_changed': sum(not x['top1_changed'] for x in rs),
        })
    return pd.DataFrame(rows), pd.DataFrame(details)


def load_score_maps():
    scores = pd.read_csv(SCORES_PATH)
    score_by_eid = {}
    support_info = {}
    for eid, g in scores.groupby('eval_id'):
        eid=int(eid)
        score_by_eid[eid] = {str(r.doc_id): float(r.reranker_score) for r in g.itertuples()}
        support_info[eid] = {}
        for r in g.itertuples():
            support_info[eid][str(r.doc_id)] = {
                'score': float(r.reranker_score),
                'rank': int(r.reranker_rank),
                'support_count': int(getattr(r, 'pool_support_count', 0)),
                'sources': parse_sources(getattr(r, 'pool_support', '')),
                'pool_support': str(getattr(r, 'pool_support', '')),
            }
    return score_by_eid, support_info


def build_7_03(base_rows, rerank_rows, score_by_eid, docs):
    """6_06 top1 lock + 7_01 reranker tail fill."""
    rerank_by = {r['eval_id']: r for r in rerank_rows}
    outputs=[]
    for base in base_rows:
        eid = base['eval_id']
        bt = base.get('topk', [])
        nt = rerank_by[eid].get('topk', [])
        if not bt:
            outputs.append({**base, 'topk': [], 'references': []})
            continue
        final=[bt[0]]
        for did in nt:
            if did not in final:
                final.append(did)
            if len(final) == 3:
                break
        for did in bt[1:]:
            if did not in final:
                final.append(did)
            if len(final) == 3:
                break
        outputs.append({**base, 'topk': final, 'references': make_refs(final, score_by_eid.get(eid, {}), docs)})
    return outputs


def build_7_02(base_rows, rerank_rows, score_by_eid, support_info, docs):
    """Guarded version: default 7_03, with strictly limited general-rule top1 replacement."""
    rerank_by = {r['eval_id']: r for r in rerank_rows}
    order=[r['eval_id'] for r in base_rows]
    allowed=[]
    for pos, base in enumerate(base_rows):
        eid=base['eval_id']
        bt=base.get('topk', [])
        nt=rerank_by[eid].get('topk', [])
        if not bt or not nt or bt[0] == nt[0]:
            continue
        info_new = support_info.get(eid, {}).get(nt[0])
        info_base = support_info.get(eid, {}).get(bt[0])
        if not info_new or not info_base:
            continue
        score_diff = info_new['score'] - info_base['score']
        # General non-eval-id guard rule.
        # It requires a large reranker gap and broad pool/source support.
        if score_diff >= 0.18 and info_new['support_count'] >= 10 and len(info_new['sources']) >= 3:
            allowed.append({
                'eval_id': eid,
                'pos': pos,
                'section': 'public' if pos < 110 else 'private',
                'score_diff': score_diff,
                'base_top1': bt[0],
                'new_top1': nt[0],
                'new_score': info_new['score'],
                'base_score': info_base['score'],
                'new_support_count': info_new['support_count'],
                'new_sources': ','.join(sorted(info_new['sources'])),
                'query': base.get('standalone_query', ''),
            })
    # Conservative cap: full <= 5, public <= 2.
    allowed = sorted(allowed, key=lambda x: x['score_diff'], reverse=True)
    allowed_ids=[]
    public_count=0
    for a in allowed:
        if len(allowed_ids) >= 5:
            break
        if a['section'] == 'public':
            if public_count >= 2:
                continue
            public_count += 1
        allowed_ids.append(a['eval_id'])

    outputs=[]
    for base in base_rows:
        eid=base['eval_id']
        bt=base.get('topk', [])
        nt=rerank_by[eid].get('topk', [])
        if not bt:
            outputs.append({**base, 'topk': [], 'references': []})
            continue
        if eid in allowed_ids and nt:
            final=[]
            for did in nt:
                if did not in final:
                    final.append(did)
                if len(final) == 3:
                    break
            for did in bt:
                if did not in final:
                    final.append(did)
                if len(final) == 3:
                    break
        else:
            final=[bt[0]]
            for did in nt:
                if did not in final:
                    final.append(did)
                if len(final) == 3:
                    break
            for did in bt[1:]:
                if did not in final:
                    final.append(did)
                if len(final) == 3:
                    break
        outputs.append({**base, 'topk': final, 'references': make_refs(final, score_by_eid.get(eid, {}), docs)})
    return outputs, pd.DataFrame([a for a in allowed if a['eval_id'] in allowed_ids])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['7_03', '7_02'], default='7_03', help='Which variant to reproduce')
    args = parser.parse_args()

    base_rows = read_jsonl(BASE_PATH)
    rerank_rows = read_jsonl(RERANK_PATH)
    eval_order = [r['eval_id'] for r in read_jsonl(EVAL_PATH)] if EVAL_PATH.exists() else None
    docs = load_docs()
    score_by_eid, support_info = load_score_maps()

    if args.variant == '7_03':
        rows = build_7_03(base_rows, rerank_rows, score_by_eid, docs)
        allowed_df = None
    else:
        rows, allowed_df = build_7_02(base_rows, rerank_rows, score_by_eid, support_info, docs)
        allowed_df.to_csv(RESULTS_DIR / '7_02_allowed_top1_changes.csv', index=False)

    output_path = BASE_DIR / f'{args.variant}.csv'
    write_jsonl(output_path, rows)

    validation = validate(rows, eval_order)
    pd.DataFrame([validation]).to_csv(RESULTS_DIR / f'{args.variant}_validation_summary.csv', index=False)
    summary, details = diff_summary(base_rows, rows)
    summary.to_csv(RESULTS_DIR / f'{args.variant}_change_summary_vs_6_06.csv', index=False)
    details.to_csv(RESULTS_DIR / f'{args.variant}_changed_rows_vs_6_06.csv', index=False)

    print(json.dumps(validation, ensure_ascii=False, indent=2))
    print('output:', output_path)

if __name__ == '__main__':
    import argparse
    main()
