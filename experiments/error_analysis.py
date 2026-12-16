def diagnose(examples, score):
    messages = []
    for row in examples:
        r = row['ranks']
        if r['hybrid'] is None and r['hybrid_ann'] is None:
            reason = 'absent from both fused candidate lists'
        elif r['hybrid'] is not None and r['hybrid_ann'] is None:
            reason = 'present with exact retrieval but absent after approximate retrieval'
        elif r['hybrid_ann'] is not None and r['hybrid_ann'] <= 10 and (r['final'] is None or r['final'] > 10):
            reason = 'top-ten candidate demoted by reranking'
        else:
            reason = 'candidate not promoted into the final top ten'
        messages.append({'doc_id': row['doc_id'], 'observed_pattern': reason})
    return {'ndcg@10': score, 'rank_diagnostics': messages, 'limitation': 'Rank patterns are evidence, not proof of semantic causes.'}


def run(queries,qrels,docs,per_query,runs,limit=5):
    worst=sorted(queries,key=lambda q:(per_query['final'][q['query_id']]['ndcg@10'],q['query_id']))[:limit]; out=[]
    for q in worst:
        qid=q['query_id']; grades=qrels[qid]; relevant=sorted((d for d,g in grades.items() if g>0),key=lambda d:(-grades[d],d))
        top={name:[{'doc_id':d,'grade':grades.get(d),'title':docs[d].split('\n')[0]} for d,_ in r[qid][:10]] for name,r in runs.items()}
        pos={name:{d:i for i,(d,_) in enumerate(r[qid],1)} for name,r in runs.items()}
        missing=[d for d in relevant if d not in pos['final'] or pos['final'][d]>10]
        examples=[{'doc_id':d,'title':docs[d].split('\n')[0],'grade':grades[d],'ranks':{name:p.get(d) for name,p in pos.items()}} for d in missing[:5]]
        out.append({'query':q,'metrics':{name:r[qid] for name,r in per_query.items()},'top10':top,'missed_relevant':examples,'analysis':diagnose(examples, per_query['final'][qid]['ndcg@10'])})
    return out
