from src.evaluation import evaluate,summarize


def run(cfg,base,context,queries,qrels):
    result={}
    for depth in cfg['rerank_depths']:
        model=context['pipe']([base,context['dense']],context['reranker'],depth=depth)
        rows,_,times=evaluate(model,queries,qrels,cfg['search']['candidate_k']); result[str(depth)]=summarize(rows)|times
    return result
