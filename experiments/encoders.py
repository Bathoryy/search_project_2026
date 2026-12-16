from src.embeddings import Encoder
from src.dense import Dense
from src.evaluation import evaluate,summarize


def run(cfg,docs,queries,qrels,dense):
    alternate=Dense(Encoder(**cfg['alternative_encoder'])).fit(docs)
    return {name:summarize(evaluate(model,queries,qrels,cfg['search']['candidate_k'])[0]) for name,model in [('primary',dense),('alternative',alternate)]}
