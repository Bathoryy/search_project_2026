from src.evaluation import evaluate,summarize


def run(cfg,base,context,queries,qrels):
    systems={'rrf':context['pipe']([base,context['dense']])}
    for a in cfg['convex_alphas']: systems[f'convex_{a}']=context['pipe']([base,context['dense']],fusion='convex',alpha=a)
    return {n:summarize(evaluate(s,queries,qrels,cfg['search']['candidate_k'])[0]) for n,s in systems.items()}
