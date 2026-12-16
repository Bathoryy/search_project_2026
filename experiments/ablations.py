def run(table):
    pairs={'drop_reranker':('final','hybrid_ann'),'exact_instead_ann':('final','hybrid_ce'),'drop_dense':('hybrid_ce','bm25_ce'),'drop_bm25':('hybrid_ce','dense_ce'),'convex_instead_selected':('hybrid','hybrid_convex')}
    if 'hybrid_rrf' in table:
        pairs.pop('convex_instead_selected'); pairs['rrf_instead_convex']=('hybrid','hybrid_rrf')
    return {name:{'reference':ref,'variant':alt,'delta_ndcg@10':table[alt]['ndcg@10']-table[ref]['ndcg@10']} for name,(ref,alt) in pairs.items()}
