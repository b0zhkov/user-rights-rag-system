# Live benchmark (offline / fixture)

Measured with the deterministic offline hash embedder, lexical reranker, and extractive generator. These figures are not bge-m3 / bge-reranker-v2-m3 / live-LLM results. Reproduce neural retrieval with `rights-rag benchmark --profile neural` on a machine with the optional `pip install -e ".[retrieval]"` extra, and live LLM cost with `rights-rag benchmark --profile full` after setting OPENAI_API_KEY or LLM_API_KEY.

- Measured at: `2026-12-26T12:26:05+00:00`
- Embedding: `hash-offline-1024`
- Reranker: `lexical-overlap-offline`
- Generator: `extractive`
- Retrieval questions: 106
- Generation cases: 42

## Retrieval quality

| Split | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| overall | 0.525 | 0.832 | 0.934 | 1.000 | 0.775 | 0.894 |
| BG | 0.516 | 0.877 | 0.943 | 1.000 | 0.780 | 0.891 |
| EN | 0.535 | 0.786 | 0.925 | 1.000 | 0.771 | 0.896 |

## Generation quality

| Metric | Result |
| --- | ---: |
| Citation precision | 1.000 |
| Fabricated citations | 0 |
| Abstention accuracy | 1.000 |
| Obligations/deadlines presence | 1.000 |
| Clarification accuracy | 1.000 |
| Numeric mismatches slipped | 0 |

## Performance and cost

| Metric | Result |
| --- | ---: |
| Index build time (ms) | 29.116 |
| Retrieval p50 (ms) | 3.409 |
| Retrieval p95 (ms) | 4.633 |
| End-to-end `/ask` p50 (ms) | 6.437 |
| End-to-end `/ask` p95 (ms) | 9.257 |
| Peak RSS memory (MB) | 49.871 |
| Estimated LLM input tokens | 0 |
| Estimated LLM output tokens | 0 |
| Estimated USD / 1,000 queries | 0.0000 |

## Reproduce

```bash
python eval/benchmark_live.py --profile offline --json-out eval/reports/offline_baseline.json --md-out eval/reports/offline_baseline.md
pip install -e ".[retrieval]" && rights-rag benchmark --profile neural
OPENAI_API_KEY=... rights-rag benchmark --profile full --input-price-per-1m 0.15 --output-price-per-1m 0.60
```
