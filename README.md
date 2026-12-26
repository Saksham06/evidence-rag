# Evidence RAG · Support policy answers

A small retrieval-augmented question answering system for a fictional shop. It returns the exact policy text and a source ID. The optional local language model generates a structured evidence selection. Keeping the final answer extractive makes every word traceable to a [policy](policies.json).

## Try it with Python 3.11+

```sh
python rag.py "Where is my bill?"
python evaluate.py
python -m unittest -v
```

> Download invoices from the billing tab under order history. — **receipt**

No packages or keys are required for this path. To use a running local Ollama server, append `--model YOUR_INSTALLED_MODEL` to the first command. The model receives the question and up to three candidate documents. A timeout, malformed response or unknown ID produces an abstention.

## Retrieval evaluation

| Method | Recall@3 | MRR@3 |
| --- | ---: | ---: |
| BM25 | 0.750 | 0.750 |
| BM25 with domain aliases | 1.000 | 0.958 |

On [12 hand-written questions](evaluate.py), the deterministic path selected **11/12** correct sources and abstained on **3/3** unrelated questions. These are development examples built alongside the aliases. They do not measure generalization or LLM quality.

**Failure case** · “What is the deadline for a damaged shipment?” ranks shipping above damage. The word shipment maps to shipping, outweighing the damage clue. The correct passage is still in the top three. This is why recall alone overstates answer quality.

## Boundaries

[Retrieval and selection](rag.py) rebuild the index per request for eight short policies. The 1.3 score cutoff is heuristic. A quoted passage may still be irrelevant. Before serving real customers, validate on unseen paraphrases and near misses, enforce document permissions before retrieval, and instrument latency and incorrect answers.
