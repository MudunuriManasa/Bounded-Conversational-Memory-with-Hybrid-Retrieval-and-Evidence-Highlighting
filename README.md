# Context Persistence Protocol (CPP)

Reproducibility package for the paper **"Bounded Conversational Memory with
Hybrid Retrieval and Evidence Highlighting for Multi-Session Dialogue Systems"**
(SIGDIAL 2026).

CPP is a modular memory layer for multi-session dialogue. It groups dialogue
into topically coherent segments, indexes each segment with hybrid lexical
(BM25) and dense (BGE-M3) retrieval, reranks candidates with a cross-encoder,
and highlights the single most informative sentence in each retrieved segment
before passing context to a local language model. The central finding is that,
holding session-level retrieval fixed, the structure and presentation of
retrieved context is an independent and substantial driver of answer accuracy.

---

## Repository layout

```
.
├── README.md                     This file
├── code/
    ├── cpp_locomo_v19.py         Main CPP pipeline + experiments on LoCoMo
    ├── cpp_longmemeval_v9.py     CPP pipeline + experiments on LongMemEval (final)
    ├── cpp_longmemeval_v6.py     Earlier LongMemEval run (kept for provenance)
    ├── requirements.txt          Python dependencies
    ├── setup.sh                  Server/environment setup (scratch storage, venv)
    └── run_locomo.sh             Launcher for the LoCoMo experiment

```

---

## Requirements

- Python 3.10+
- A CUDA-capable GPU. The paper's main results use a single **NVIDIA RTX 4090
  (24 GB)** with **Qwen2.5-14B-Instruct** in FP16. Smaller backbones (e.g.,
  Qwen2.5-3B-Instruct) run on lower-memory GPUs such as a T4 with reduced
  accuracy.

Install dependencies:

```bash
pip install -r code/requirements.txt
```

Core libraries: `torch`, `transformers`, `accelerate`, `sentence-transformers`,
`rank-bm25`, `scikit-learn`, `nltk`, `evaluate`, `bert-score`, `rouge-score`,
`sacrebleu`.

---

## Models used

| Role        | Model                                |
|-------------|--------------------------------------|
| Generator   | `Qwen/Qwen2.5-14B-Instruct` (FP16)   |
| Embedder    | `BAAI/bge-m3` (dim 1024)             |
| Reranker    | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

All models are downloaded automatically from the Hugging Face Hub on first run.

---

## Data preparation

The experiments use two public benchmarks. Download each from its official
source and place it where the scripts expect it (see the `--data` / path
variables near the top of each script):

- **LoCoMo** (Maharana et al., ACL 2024) — `locomo_mc10` split, 1,986 QA pairs.
- **LongMemEval** (Wu et al., ICLR 2025) — 500 free-form QA pairs.

Neither dataset is redistributed in this package; both are obtained from their
original repositories under their respective licenses.

---

## Running the experiments

### LoCoMo

```bash
# One-time environment setup (creates venv, scratch dirs, caches)
bash code/setup.sh

# Full run (background recommended)
bash code/run_locomo.sh
# Quick smoke test (10 QA pairs, subset of conditions)
bash code/run_locomo.sh --quick
```

`run_locomo.sh` invokes `cpp_locomo_v19.py`. Key configurable variables at the
top of the script: `MODEL`, `EMBED_MODEL`, `MAX_QA`, `CONDITIONS`, `OUTPUT_DIR`.
Paths default to a scratch location; edit `SCRATCH` to match your environment.

### LongMemEval

```bash
python code/cpp_longmemeval_v9.py --k 15
```

`cpp_longmemeval_v9.py` is the final version used for the reported results
(`k = 15`). `cpp_longmemeval_v6.py` is retained for provenance only.

---

## Experimental conditions

The scripts implement the three conditions compared in the paper:

- **C1 (No Memory)** — the LLM answers from parametric knowledge only.
- **C2 (Flat Retrieval)** — an unbounded turn-level store using the identical
  BGE-M3 / BM25 / RRF / MiniLM retrieval stack as CPP, but with no segmentation
  and no evidence highlighting. This isolates CPP's structural contribution.
- **C3 (CPP)** — the full system.

---

## Key configuration (fixed by design)

| Parameter                       | Value                         |
|---------------------------------|-------------------------------|
| Segment size                    | 3–10 turns                    |
| Topic boundary threshold (δ)    | 0.65                          |
| RRF constant (k)                | 60                            |
| Deduplication threshold (τ)     | 0.95 (LoCoMo) / 0.90 (LME)    |
| Storage budget cap (B)          | 400 segments (FIFO eviction)  |
| Retrieved segments (top-k)      | 10 (LoCoMo) / 15 (LME)        |
| Context word budget             | 1,200 (LoCoMo) / 2,400 (LME)  |
| Decoding                        | greedy (temperature 0), seed 42 |

---

## Expected results

**LoCoMo** (`locomo_mc10`, n = 1,986, Qwen2.5-14B), overall multiple-choice
accuracy: C1 = 0.484, C2 = 0.781, **C3 (CPP) = 0.814** (+3.4 pp over C2, +15.9 pp
on multi-hop), using 4.8× fewer indexed retrieval units. Session-level
Recall@k, Hit@k, and MRR are identical between C2 and C3.

**LongMemEval** (n = 500, k = 15, free-form, Qwen2.5-14B judge): C2 = 0.360,
**C3 (CPP) = 0.606** (+24.6 pp), using 4.6× fewer indexed retrieval units.

Exact per-category numbers are in `results/`.

> Note: results may vary slightly with library versions, GPU, and Hugging Face
> model revisions. Greedy decoding with a fixed seed makes runs largely
> deterministic, but tokenizer or model-weight updates upstream can shift
> figures marginally.


