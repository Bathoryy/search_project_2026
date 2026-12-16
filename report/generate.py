from pathlib import Path


def generate(result, destination):
    test = result['test']
    meta = result['metadata']
    lines = ['# ResearchSearch: experimental results', '', '## Corpus and method', '', f"Documents: {meta['document_count']}; queries: {meta['query_count']}; seed: {meta['config']['seed']}.", '', 'Title and abstract retrieval over arXiv. BM25 and pretrained dense retrieval are combined using a Dev-selected fusion and reranked with a pretrained cross-encoder. IVF-PQ is the approximate index. Relevance judgments are pooled, LLM-generated in the automated workflow, and not independently human verified. The metrics are proxies on incomplete judgments.', '', '## Test retrieval', '', '| System | nDCG@10 | MAP@100 | MRR@100 | Recall@10 | Judged@10 | p95 ms |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in test['table'].items():
        lines.append(f"| {name} | {row['ndcg@10']:.4f} | {row['ap']:.4f} | {row['rr']:.4f} | {row['recall@10']:.4f} | {row['judged@10']:.4f} | {row['p95_ms']:.2f} |")
    sig = test['significance']
    lines += ['', '## Significance', '', f"Paired difference (final minus BM25): {sig['delta']:.4f}; p = {sig['p_value']:.4f}; bootstrap 95% CI: {sig['ci95']}.", '', '## ANN', '', '| Index | nprobe | Recall@10 | Work fraction | Array bytes | p95 ms |', '|---|---:|---:|---:|---:|---:|']
    for row in result['ann_test']:
        lines.append(f"| {row['index']} | {row['nprobe']} | {row['ann_recall@10']:.4f} | {row['work_fraction']:.4f} | {row['index_array_bytes']} | {row['p95_ms']:.3f} |")
    lines += ['', '## Five low-scoring queries', '']
    for case in test['errors']:
        lines += [f"### {case['query']['text']}", '', f"Final nDCG@10: {case['metrics']['final']['ndcg@10']:.4f}", '', 'Final top three:']
        for row in case['top10']['final'][:3]:
            lines.append(f"- {row['title']} (grade {row['grade']})")
        for row in case['missed_relevant'][:2]:
            lines.append(f"- Missed judged relevant: {row['title']}; ranks: {row['ranks']}")
        lines.append('')
    if 'selection' in result:
        lines += ['','## Development selection','',str(result['selection'])]
        for stage, rows in result['tuning'].items():
            lines += ['',f'### {stage}','','| Configuration | nDCG@10 | MAP | MRR |','|---|---:|---:|---:|']
            for name,r in rows.items(): lines.append(f"| {name} | {r['ndcg@10']:.4f} | {r['ap']:.4f} | {r['rr']:.4f} |")
    if 'judge_audit' in result:
        a=result['judge_audit']; lines += ['','## LLM audit','',f"{a['sample_size']} pairs; agreement {a['agreement']:.4f}; quadratic kappa {a['quadratic_kappa']}."]
    if 'ann_extended' in result:
        lines += ['','## Extended ANN experiments','','All parameter sweeps and scaling results are in ann_extended.csv. Largest sample: '+str(max(r['documents'] for r in result['ann_extended']))+'.']
    lines += ['', '## Limitations', '', 'The judge is not human ground truth. Scores on pooled labels may be biased toward contributing systems. Model-specific truncation, incomplete judgments and finite query samples limit interpretation. The result is a generated measurement summary, not a finished defense report; inspect cases and explain the mechanisms before submission.']
    Path(destination).write_text('\n'.join(lines)+'\n', encoding='utf-8')
