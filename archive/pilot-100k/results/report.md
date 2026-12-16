# ResearchSearch: experimental results

## Corpus and method

Documents: 100000; queries: 150; seed: 20260605.

Title and abstract retrieval over arXiv. BM25 and pretrained dense retrieval are combined using a Dev-selected fusion and reranked with a pretrained cross-encoder. IVF-PQ is the approximate index. Relevance judgments are pooled, LLM-generated in the automated workflow, and not independently human verified. The metrics are proxies on incomplete judgments.

## Test retrieval

| System | nDCG@10 | MAP@100 | MRR@100 | Recall@10 | Judged@10 | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 0.6512 | 0.4752 | 0.9012 | 0.3204 | 1.0000 | 485.71 |
| dense | 0.7219 | 0.5209 | 0.9298 | 0.3484 | 1.0000 | 31.65 |
| hybrid | 0.7616 | 0.6478 | 0.9515 | 0.3643 | 1.0000 | 901.38 |
| bm25_ce | 0.7565 | 0.5528 | 0.9320 | 0.3541 | 1.0000 | 1182.37 |
| dense_ce | 0.7765 | 0.5874 | 0.9563 | 0.3693 | 1.0000 | 432.96 |
| hybrid_ce | 0.7700 | 0.6495 | 0.9462 | 0.3626 | 1.0000 | 1229.09 |
| hybrid_convex | 0.7605 | 0.6637 | 0.9542 | 0.3609 | 1.0000 | 898.96 |
| hybrid_ann | 0.5502 | 0.4003 | 0.8411 | 0.2644 | 1.0000 | 857.60 |
| final | 0.7490 | 0.5521 | 0.9400 | 0.3478 | 1.0000 | 1164.90 |
| bm25_tuned | 0.6816 | 0.5024 | 0.9133 | 0.3360 | 1.0000 | 831.61 |
| splade | 0.7358 | 0.5495 | 0.9441 | 0.3529 | 1.0000 | 14.78 |
| splade_dense | 0.7629 | 0.6389 | 0.9573 | 0.3651 | 1.0000 | 44.54 |
| hybrid_colbert | 0.7589 | 0.6359 | 0.9608 | 0.3578 | 1.0000 | 2306.09 |

## Significance

Paired difference (final minus BM25): 0.0978; p = 0.0001; bootstrap 95% CI: [0.06838329809164866, 0.12689382394005327].

## ANN

| Index | nprobe | Recall@10 | Work fraction | Array bytes | p95 ms |
|---|---:|---:|---:|---:|---:|
| flat | None | 1.0000 | 1.0000 | 153600000 | 8.079 |
| ivf | 1 | 0.3970 | 0.0042 | 154393216 | 0.860 |
| ivf | 4 | 0.6300 | 0.0168 | 154393216 | 3.035 |
| ivf | 8 | 0.7250 | 0.0344 | 154393216 | 4.729 |
| ivf | 16 | 0.7930 | 0.0683 | 154393216 | 4.642 |
| ivf | 32 | 0.8690 | 0.1366 | 154393216 | 8.172 |
| ivf | 64 | 0.9330 | 0.2697 | 154393216 | 15.449 |
| pq | None | 0.4650 | 1.0000 | 3593216 | 22.626 |
| ivfpq | 1 | 0.2840 | 0.0042 | 4386432 | 1.021 |
| ivfpq | 4 | 0.3920 | 0.0168 | 4386432 | 2.717 |
| ivfpq | 8 | 0.4220 | 0.0344 | 4386432 | 5.463 |
| ivfpq | 16 | 0.4420 | 0.0683 | 4386432 | 9.362 |
| ivfpq | 32 | 0.4570 | 0.1366 | 4386432 | 17.817 |
| ivfpq | 64 | 0.4670 | 0.2697 | 4386432 | 36.088 |

## Five low-scoring queries

### How can a system retrieve information in a language different from the question?

Final nDCG@10: 0.0000

Final top three:
- To Retrieve or Not to Retrieve? Uncertainty Detection for Dynamic Retrieval Augmented Generation (grade 0)
- Generate rather than Retrieve: Large Language Models are Strong Context Generators (grade 0)
- Question Answering with Texts and Tables through Deep Reinforcement Learning (grade 0)
- Missed judged relevant: Multilingual Answer Sentence Reranking via Automatically Translated Data; ranks: {'bm25': None, 'dense': 5, 'hybrid': 5, 'bm25_ce': None, 'dense_ce': 57, 'hybrid_ce': 67, 'hybrid_convex': 13, 'hybrid_ann': None, 'final': None, 'bm25_tuned': None, 'splade': None, 'splade_dense': 26, 'hybrid_colbert': 72}
- Missed judged relevant: Addressing Issues of Cross-Linguality in Open-Retrieval Question Answering Systems For Emergent Domains; ranks: {'bm25': None, 'dense': 3, 'hybrid': 3, 'bm25_ce': None, 'dense_ce': 23, 'hybrid_ce': 33, 'hybrid_convex': 8, 'hybrid_ann': 6, 'final': 17, 'bm25_tuned': None, 'splade': None, 'splade_dense': 23, 'hybrid_colbert': 47}

### How can search results avoid showing near-identical articles?

Final nDCG@10: 0.0000

Final top three:
- An Improved Algorithm for Fast K-Word Proximity Search Based on Multi-Component Key Indexes (grade 0)
- Full-privacy secured search engine empowered by efficient genome-mapping algorithms (grade 0)
- Evaluating Web Search Engines Results for Personalization and User Tracking (grade 0)
- Missed judged relevant: CNN Retrieval based Unsupervised Metric Learning for Near-Duplicated Video Retrieval; ranks: {'bm25': 46, 'dense': None, 'hybrid': 94, 'bm25_ce': 4, 'dense_ce': None, 'hybrid_ce': 4, 'hybrid_convex': 70, 'hybrid_ann': None, 'final': None, 'bm25_tuned': 42, 'splade': 10, 'splade_dense': 24, 'hybrid_colbert': 10}
- Missed judged relevant: A Comparison of Source Distribution and Result Overlap in Web Search Engines; ranks: {'bm25': None, 'dense': None, 'hybrid': None, 'bm25_ce': None, 'dense_ce': None, 'hybrid_ce': None, 'hybrid_convex': None, 'hybrid_ann': 6, 'final': 11, 'bm25_tuned': None, 'splade': None, 'splade_dense': None, 'hybrid_colbert': None}

### Text retrieval with fewer than one million trainable parameters

Final nDCG@10: 0.1099

Final top three:
- Retrieval Capabilities of Large Language Models Scale with Pretraining FLOPs (grade 0)
- Fast and Light-Weight Answer Text Retrieval in Dialogue Systems (grade 1)
- A Sketch Is Worth a Thousand Words: Image Retrieval with Text and Sketch (grade 0)
- Missed judged relevant: Sparse, Dense, and Attentional Representations for Text Retrieval; ranks: {'bm25': None, 'dense': 10, 'hybrid': 12, 'bm25_ce': None, 'dense_ce': 23, 'hybrid_ce': 31, 'hybrid_convex': 15, 'hybrid_ann': 7, 'final': 30, 'bm25_tuned': None, 'splade': None, 'splade_dense': 38, 'hybrid_colbert': 44}
- Missed judged relevant: Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling; ranks: {'bm25': 64, 'dense': None, 'hybrid': None, 'bm25_ce': 7, 'dense_ce': None, 'hybrid_ce': None, 'hybrid_convex': None, 'hybrid_ann': None, 'final': None, 'bm25_tuned': 48, 'splade': 10, 'splade_dense': 39, 'hybrid_colbert': None}

### Comparison of greedy decoding and beam search in translation

Final nDCG@10: 0.1712

Final top three:
- Follow the Wisdom of the Crowd: Effective Text Generation via Minimum Bayes Risk Decoding (grade 0)
- Amortized Noisy Channel Neural Machine Translation (grade 0)
- Re-evaluating Minimum Bayes Risk Decoding for Automatic Speech Recognition (grade 0)
- Missed judged relevant: On Decoding Strategies for Neural Text Generators; ranks: {'bm25': 18, 'dense': 1, 'hybrid': 1, 'bm25_ce': 20, 'dense_ce': 18, 'hybrid_ce': 20, 'hybrid_convex': 1, 'hybrid_ann': 2, 'final': 20, 'bm25_tuned': 28, 'splade': 19, 'splade_dense': 4, 'hybrid_colbert': 11}
- Missed judged relevant: Accelerating RNN Transducer Inference via One-Step Constrained Beam Search; ranks: {'bm25': 20, 'dense': 75, 'hybrid': 28, 'bm25_ce': 25, 'dense_ce': 20, 'hybrid_ce': 24, 'hybrid_convex': 24, 'hybrid_ann': 23, 'final': 24, 'bm25_tuned': 10, 'splade': 29, 'splade_dense': 36, 'hybrid_colbert': 27}

### Neural reranking with low query latency

Final nDCG@10: 0.1955

Final top three:
- Spatio-Temporal Pruning and Quantization for Low-latency Spiking Neural Networks (grade 0)
- Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling (grade 0)
- Towards Lossless ANN-SNN Conversion under Ultra-Low Latency with Dual-Phase Optimization (grade 0)
- Missed judged relevant: SDR: Efficient Neural Re-ranking using Succinct Document Representation; ranks: {'bm25': 24, 'dense': 5, 'hybrid': 6, 'bm25_ce': 22, 'dense_ce': 9, 'hybrid_ce': 22, 'hybrid_convex': 10, 'hybrid_ann': None, 'final': None, 'bm25_tuned': 75, 'splade': 1, 'splade_dense': 2, 'hybrid_colbert': 1}
- Missed judged relevant: Low Rank Field-Weighted Factorization Machines for Low Latency Item Recommendation; ranks: {'bm25': 37, 'dense': 31, 'hybrid': 11, 'bm25_ce': 32, 'dense_ce': 11, 'hybrid_ce': 28, 'hybrid_convex': 7, 'hybrid_ann': 43, 'final': 21, 'bm25_tuned': 8, 'splade': 76, 'splade_dense': 19, 'hybrid_colbert': 14}


## Development selection

{'lexical': '1.2:0.3:0.5', 'encoder': 'third_encoder', 'fusion': 'adaptive', 'depth': 100, 'nprobe': 1, 'search': {'candidate_k': 100, 'depth': 100, 'c': 60, 'alpha': 0.5, 'fusion': 'adaptive'}, 'ann': {'nlist': 256, 'nprobe': 1, 'm': 32, 'ks': 256}}

### bm25

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| baseline | 0.6666 | 0.6444 | 0.9040 |
| 0.8:0.5:0 | 0.6655 | 0.6094 | 0.9000 |
| 0.8:0.5:0.5 | 0.7027 | 0.6920 | 0.8657 |
| 0.8:0.5:1.0 | 0.6805 | 0.6018 | 0.8484 |
| 1.2:0.75:0 | 0.6666 | 0.6444 | 0.9040 |
| 1.2:0.75:0.5 | 0.6913 | 0.6962 | 0.8490 |
| 1.2:0.75:1.0 | 0.6752 | 0.6171 | 0.8388 |
| 1.6:0.75:0 | 0.6745 | 0.6438 | 0.9083 |
| 1.6:0.75:0.5 | 0.6906 | 0.6890 | 0.8517 |
| 1.6:0.75:1.0 | 0.6750 | 0.6156 | 0.8373 |
| 1.2:0.3:0 | 0.6762 | 0.6197 | 0.9023 |
| 1.2:0.3:0.5 | 0.7128 | 0.6863 | 0.8667 |
| 1.2:0.3:1.0 | 0.6921 | 0.6104 | 0.8647 |
| 1.2:1.0:0 | 0.6556 | 0.6267 | 0.8750 |
| 1.2:1.0:0.5 | 0.6835 | 0.6834 | 0.8400 |
| 1.2:1.0:1.0 | 0.6576 | 0.5940 | 0.8143 |

### encoders

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| encoder | 0.6102 | 0.3762 | 0.8800 |
| alternative_encoder | 0.6548 | 0.4264 | 0.9318 |
| third_encoder | 0.6648 | 0.4325 | 0.9039 |

### fusion

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| rrf_10 | 0.7024 | 0.6302 | 0.9145 |
| rrf_30 | 0.6976 | 0.6145 | 0.9079 |
| rrf_60 | 0.6985 | 0.5892 | 0.9133 |
| rrf_100 | 0.6984 | 0.5809 | 0.9133 |
| convex_0.1 | 0.6715 | 0.4962 | 0.9050 |
| convex_0.25 | 0.7018 | 0.5520 | 0.9507 |
| convex_0.5 | 0.7020 | 0.6172 | 0.9162 |
| convex_0.75 | 0.6733 | 0.5787 | 0.8623 |
| convex_0.9 | 0.6563 | 0.5279 | 0.8600 |
| adaptive | 0.7025 | 0.5850 | 0.9373 |

### reranking

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| 10 | 0.6938 | 0.5912 | 0.9090 |
| 20 | 0.6942 | 0.5836 | 0.9007 |
| 50 | 0.6935 | 0.5812 | 0.8807 |
| 100 | 0.6952 | 0.5729 | 0.8862 |

### ann_probes

| Configuration | nDCG@10 | MAP | MRR |
|---|---:|---:|---:|
| 1 | 0.6818 | 0.4774 | 0.8612 |
| 4 | 0.6808 | 0.5095 | 0.8812 |
| 8 | 0.6759 | 0.5160 | 0.8785 |
| 16 | 0.6754 | 0.5194 | 0.8785 |
| 32 | 0.6755 | 0.5209 | 0.8785 |
| 64 | 0.6748 | 0.5210 | 0.8785 |

## LLM audit

946 pairs; agreement 0.6258; quadratic kappa 0.5696458731731829.

## Extended ANN experiments

All parameter sweeps and scaling results are in ann_extended.csv. Largest sample: 268845.

## Limitations

The judge is not human ground truth. Scores on pooled labels may be biased toward contributing systems. Model-specific truncation, incomplete judgments and finite query samples limit interpretation. The result is a generated measurement summary, not a finished defense report; inspect cases and explain the mechanisms before submission.
