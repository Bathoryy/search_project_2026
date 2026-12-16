# ResearchSearch: experimental results

## Corpus and method

Documents: 500000; queries: 150; seed: 20260605.

Title and abstract retrieval over arXiv. BM25 and pretrained dense retrieval are combined using a Dev-selected fusion and reranked with a pretrained cross-encoder. IVF-PQ is the approximate index. Relevance judgments are pooled, LLM-generated in the automated workflow, and not independently human verified. The metrics are proxies on incomplete judgments.

## Test retrieval

| System | nDCG@10 | MAP@100 | MRR@100 | Recall@10 | Judged@10 | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 0.7038 | 0.4707 | 0.9112 | 0.3347 | 1.0000 | 2632.38 |
| dense | 0.7637 | 0.5205 | 0.9389 | 0.3681 | 1.0000 | 48.93 |
| hybrid | 0.7908 | 0.6675 | 0.9281 | 0.3788 | 1.0000 | 4856.88 |
| bm25_ce | 0.7379 | 0.4965 | 0.9222 | 0.3438 | 1.0000 | 4968.05 |
| dense_ce | 0.7807 | 0.5313 | 0.9525 | 0.3681 | 1.0000 | 120.73 |
| hybrid_ce | 0.7986 | 0.6725 | 0.9440 | 0.3788 | 1.0000 | 4919.69 |
| hybrid_convex | 0.7872 | 0.6905 | 0.9535 | 0.3728 | 1.0000 | 4943.13 |
| hybrid_ann | 0.7171 | 0.5530 | 0.9395 | 0.3423 | 1.0000 | 5013.61 |
| final | 0.7367 | 0.5582 | 0.9625 | 0.3423 | 1.0000 | 4940.99 |
| bm25_tuned | 0.7302 | 0.4919 | 0.9373 | 0.3438 | 1.0000 | 5002.48 |
| splade | 0.7579 | 0.5207 | 0.9333 | 0.3711 | 1.0000 | 36.26 |
| splade_dense | 0.7978 | 0.6266 | 0.9567 | 0.3783 | 1.0000 | 95.60 |
| hybrid_colbert | 0.7981 | 0.6733 | 0.9528 | 0.3788 | 1.0000 | 5033.78 |

## Significance

Paired difference (final minus BM25): 0.0329; p = 0.0689; bootstrap 95% CI: [-0.0022695086404389106, 0.067453823661915].

## ANN

| Index | nprobe | Recall@10 | Work fraction | Array bytes | p95 ms |
|---|---:|---:|---:|---:|---:|
| flat | None | 1.0000 | 1.0000 | 768000000 | 33.585 |
| ivf | 1 | 0.4600 | 0.0049 | 770393216 | 2.209 |
| ivf | 4 | 0.6970 | 0.0174 | 770393216 | 5.699 |
| ivf | 8 | 0.7880 | 0.0340 | 770393216 | 13.859 |
| ivf | 16 | 0.8410 | 0.0666 | 770393216 | 22.353 |
| ivf | 32 | 0.9000 | 0.1322 | 770393216 | 42.477 |
| ivf | 64 | 0.9490 | 0.2644 | 770393216 | 77.321 |
| pq | None | 0.4500 | 1.0000 | 16393216 | 107.116 |
| ivfpq | 1 | 0.2740 | 0.0049 | 18786432 | 1.945 |
| ivfpq | 4 | 0.3720 | 0.0174 | 18786432 | 5.330 |
| ivfpq | 8 | 0.4030 | 0.0340 | 18786432 | 10.776 |
| ivfpq | 16 | 0.4090 | 0.0666 | 18786432 | 18.705 |
| ivfpq | 32 | 0.4180 | 0.1322 | 18786432 | 35.630 |
| ivfpq | 64 | 0.4240 | 0.2644 | 18786432 | 68.623 |

## Five low-scoring queries

### Reciprocal rank fusion for hybrid search

Final nDCG@10: 0.2626

Final top three:
- An Analysis of Fusion Functions for Hybrid Retrieval (grade 1)
- CFDA & CLIP at TREC iKAT 2025: Enhancing Personalized Conversational Search via Query Reformulation and Rank Fusion (grade 1)
- Boosting Search Performance Using Query Variations (grade 0)
- Missed judged relevant: DS4DH at TREC Health Misinformation 2021: Multi-Dimensional Ranking Models with Transfer Learning and Rank Fusion; ranks: {'bm25': 32, 'dense': None, 'hybrid': 31, 'bm25_ce': 18, 'dense_ce': None, 'hybrid_ce': 31, 'hybrid_convex': 25, 'hybrid_ann': 49, 'final': 49, 'bm25_tuned': 18, 'splade': 6, 'splade_dense': 18, 'hybrid_colbert': 31}
- Missed judged relevant: RAG-Fusion: a New Take on Retrieval-Augmented Generation; ranks: {'bm25': 10, 'dense': 4, 'hybrid': 3, 'bm25_ce': 13, 'dense_ce': 2, 'hybrid_ce': 4, 'hybrid_convex': 6, 'hybrid_ann': 42, 'final': 42, 'bm25_tuned': 13, 'splade': 15, 'splade_dense': 6, 'hybrid_colbert': 7}

### Text embeddings that support variable representation sizes

Final nDCG@10: 0.2752

Final top three:
- Supervised and Semi-Supervised Text Categorization using LSTM for Region Embeddings (grade 0)
- EmbeddingGemma: Powerful and Lightweight Text Representations (grade 1)
- Out-of-the-Box Conditional Text Embeddings from Large Language Models (grade 1)
- Missed judged relevant: Variable Length Embeddings; ranks: {'bm25': 18, 'dense': 12, 'hybrid': 3, 'bm25_ce': 4, 'dense_ce': 12, 'hybrid_ce': 4, 'hybrid_convex': 2, 'hybrid_ann': 34, 'final': 34, 'bm25_tuned': 7, 'splade': 7, 'splade_dense': 2, 'hybrid_colbert': 4}
- Missed judged relevant: LDIR: Low-Dimensional Dense and Interpretable Text Embeddings with Relative Representations; ranks: {'bm25': 39, 'dense': 51, 'hybrid': 38, 'bm25_ce': 17, 'dense_ce': 51, 'hybrid_ce': 38, 'hybrid_convex': 28, 'hybrid_ann': 29, 'final': 29, 'bm25_tuned': 17, 'splade': 2, 'splade_dense': 10, 'hybrid_colbert': 38}

### How can training focus on examples that are difficult to distinguish?

Final nDCG@10: 0.2756

Final top three:
- RelatIF: Identifying Explanatory Training Examples via Relative Influence (grade 0)
- Are all training examples equally valuable? (grade 1)
- Hard Examples Are All You Need: Maximizing GRPO Post-Training Under Annotation Budgets (grade 2)
- Missed judged relevant: Contextual Speech Recognition with Difficult Negative Training Examples; ranks: {'bm25': 23, 'dense': 6, 'hybrid': 2, 'bm25_ce': 1, 'dense_ce': 1, 'hybrid_ce': 1, 'hybrid_convex': 1, 'hybrid_ann': 22, 'final': 22, 'bm25_tuned': 1, 'splade': 3, 'splade_dense': 1, 'hybrid_colbert': 1}
- Missed judged relevant: Contrastive Learning with Hard Negative Samples; ranks: {'bm25': 7, 'dense': None, 'hybrid': None, 'bm25_ce': None, 'dense_ce': None, 'hybrid_ce': None, 'hybrid_convex': None, 'hybrid_ann': None, 'final': None, 'bm25_tuned': None, 'splade': None, 'splade_dense': None, 'hybrid_colbert': None}

### How can a system retrieve information in a language different from the question?

Final nDCG@10: 0.2830

Final top three:
- A system for information extraction from scientific texts in Russian (grade 0)
- Question Answering in a Natural Language Understanding System Based on Object-Oriented Semantics (grade 0)
- Contrato360 2.0: A Document and Database-Driven Question-Answer System using Large Language Models and Agents (grade 0)
- Missed judged relevant: BiLingual Information Retrieval System for English and Tamil; ranks: {'bm25': None, 'dense': 9, 'hybrid': 10, 'bm25_ce': None, 'dense_ce': 4, 'hybrid_ce': 5, 'hybrid_convex': 19, 'hybrid_ann': 86, 'final': 86, 'bm25_tuned': None, 'splade': 25, 'splade_dense': 5, 'hybrid_colbert': 2}
- Missed judged relevant: Vietnamese Legal Information Retrieval in Question-Answering System; ranks: {'bm25': None, 'dense': None, 'hybrid': None, 'bm25_ce': 63, 'dense_ce': None, 'hybrid_ce': None, 'hybrid_convex': None, 'hybrid_ann': None, 'final': None, 'bm25_tuned': 63, 'splade': 6, 'splade_dense': 22, 'hybrid_colbert': None}

### How can a neural network decide when it should abstain from answering?

Final nDCG@10: 0.2925

Final top three:
- Selectively Answering Ambiguous Questions (grade 2)
- Switchable Decision: Dynamic Neural Generation Networks (grade 1)
- ReasoNet: Learning to Stop Reading in Machine Comprehension (grade 0)
- Missed judged relevant: Playing it Safe: Adversarial Robustness with an Abstain Option; ranks: {'bm25': 21, 'dense': None, 'hybrid': 25, 'bm25_ce': 10, 'dense_ce': None, 'hybrid_ce': 25, 'hybrid_convex': 10, 'hybrid_ann': 21, 'final': 21, 'bm25_tuned': 5, 'splade': None, 'splade_dense': None, 'hybrid_colbert': 25}
- Missed judged relevant: Selective Question Answering under Domain Shift; ranks: {'bm25': 8, 'dense': 83, 'hybrid': 29, 'bm25_ce': 4, 'dense_ce': 83, 'hybrid_ce': 29, 'hybrid_convex': 13, 'hybrid_ann': 34, 'final': 34, 'bm25_tuned': 9, 'splade': 39, 'splade_dense': 7, 'hybrid_colbert': 29}


## Development selection

{'lexical': '1.2:0.3:0.5', 'encoder': 'third_encoder', 'fusion': 'adaptive', 'depth': 10, 'nprobe': 64, 'search': {'candidate_k': 100, 'depth': 10, 'c': 60, 'alpha': 0.5, 'fusion': 'adaptive'}, 'ann': {'nlist': 256, 'nprobe': 64, 'm': 32, 'ks': 256}}

### bm25

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| baseline | 0.6800 | 0.6398 | 0.8933 |
| 0.8:0.5:0 | 0.6602 | 0.6019 | 0.8983 |
| 0.8:0.5:0.5 | 0.7082 | 0.6799 | 0.8883 |
| 0.8:0.5:1.0 | 0.6923 | 0.5960 | 0.8809 |
| 1.2:0.75:0 | 0.6800 | 0.6398 | 0.8933 |
| 1.2:0.75:0.5 | 0.7064 | 0.7035 | 0.9007 |
| 1.2:0.75:1.0 | 0.6947 | 0.6131 | 0.8922 |
| 1.6:0.75:0 | 0.6833 | 0.6467 | 0.8990 |
| 1.6:0.75:0.5 | 0.7010 | 0.7035 | 0.9017 |
| 1.6:0.75:1.0 | 0.6893 | 0.6158 | 0.8745 |
| 1.2:0.3:0 | 0.6848 | 0.6091 | 0.9100 |
| 1.2:0.3:0.5 | 0.7086 | 0.6822 | 0.9162 |
| 1.2:0.3:1.0 | 0.6991 | 0.6020 | 0.8863 |
| 1.2:1.0:0 | 0.6617 | 0.6198 | 0.8700 |
| 1.2:1.0:0.5 | 0.6943 | 0.6806 | 0.9107 |
| 1.2:1.0:1.0 | 0.6868 | 0.5833 | 0.8639 |

### encoders

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| encoder | 0.6586 | 0.3547 | 0.8745 |
| alternative_encoder | 0.6988 | 0.3935 | 0.9329 |
| third_encoder | 0.7488 | 0.4214 | 0.9650 |

### fusion

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| rrf_10 | 0.7659 | 0.6417 | 0.9900 |
| rrf_30 | 0.7584 | 0.6295 | 0.9800 |
| rrf_60 | 0.7635 | 0.6070 | 0.9700 |
| rrf_100 | 0.7626 | 0.5986 | 0.9700 |
| convex_0.1 | 0.7591 | 0.4913 | 0.9750 |
| convex_0.25 | 0.7691 | 0.5547 | 0.9850 |
| convex_0.5 | 0.7602 | 0.6259 | 0.9900 |
| convex_0.75 | 0.7034 | 0.5641 | 0.9195 |
| convex_0.9 | 0.6752 | 0.5149 | 0.9162 |
| adaptive | 0.7844 | 0.5903 | 0.9900 |

### reranking

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| 10 | 0.7616 | 0.5976 | 0.9150 |
| 20 | 0.7535 | 0.5862 | 0.9140 |
| 50 | 0.7437 | 0.5827 | 0.9200 |
| 100 | 0.7367 | 0.5671 | 0.9167 |

### ann_probes

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| 1 | 0.6093 | 0.3860 | 0.8946 |
| 4 | 0.6615 | 0.4475 | 0.9413 |
| 8 | 0.6661 | 0.4570 | 0.9276 |
| 16 | 0.6727 | 0.4654 | 0.9467 |
| 32 | 0.6939 | 0.4789 | 0.9700 |
| 64 | 0.6965 | 0.4826 | 0.9700 |

## LLM audit

901 pairs; agreement 0.6349; quadratic kappa 0.5273340443317096.

## Extended ANN experiments

All parameter sweeps and scaling results are in ann_extended.csv. Largest sample: 500000.

## Limitations

The judge is not human ground truth. Scores on pooled labels may be biased toward contributing systems. Model-specific truncation, incomplete judgments and finite query samples limit interpretation. The result is a generated measurement summary, not a finished defense report; inspect cases and explain the mechanisms before submission.
