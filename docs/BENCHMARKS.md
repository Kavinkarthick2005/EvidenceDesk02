# EvidenceDesk — Benchmark & Evaluation Evidence

This document records verified performance and quality measurements for EvidenceDesk under its local-first CPU configuration.

---

## 1. Hardware & Model Baseline

- **CPU:** AMD Ryzen 7 5800H (8 cores / 16 logical processors)
- **RAM:** 15.4 GB system memory
- **GPU Offloading:** 0% (CPU-only execution)
- **Embedding Model:** `BAAI/bge-small-en-v1.5` (384 dimensions, CPU-only PyTorch, offline HuggingFace cache)
- **Generation Model:** `qwen3:4b-instruct-2507-q4_K_M` (4B parameters, `Q4_K_M` quantization, served via host Ollama `0.40.6`, `OLLAMA_NUM_CTX=4096`, `OLLAMA_NUM_PREDICT=512`)
- **Retrieval Strategy:** `hybrid_rrf` (`RETRIEVAL_TOP_K=5`, `RRF_K=60`, `RERANKER_ENABLED=false`)

---

## 2. Comparative Model Selection Benchmark (Stage 9.3D.3)

To address interactive latency (>50s–120s timeout) with the initial thinking-mode model (`qwen3:4b`), a controlled comparative evaluation was executed on the same hardware against `qwen3:4b-instruct-2507-q4_K_M`:

| Metric | Previous (`qwen3:4b` Thinking) | Selected (`qwen3:4b-instruct-2507-q4_K_M`) | Delta |
|---|---:|---:|---:|
| Matched-case median latency (4 cases) | `56.569s` | `10.2165s` | `-81.9%` (`~5.54x` speedup) |
| Synthetic acceptance suite | `9/10` (1 timeout at 120s) | `16/16` (`10/10` answerable, `6/6` unsupported) | `+1` reliability, 0 timeouts |
| Overall / warm synthetic median | `62.844s` | `8.562s` overall / `8.508s` warm | — |
| Loaded LLM RAM footprint | — | `~3.19 GB` | — |
| BGE warm query embedding | `13.4–15.5 ms` | `13.4–15.5 ms` (cached provider) | — |

> **Scope Caveat:** The `16/16` result is a bounded synthetic acceptance check on controlled documents and does not represent general-domain accuracy across arbitrary corpora.

---

## 3. Containerized End-to-End Smoke Measurements (Stage 11B)

In the isolated `compose.deploy.yaml` stack (`web` -> `api` -> `deploy-db` + host Ollama), three real `qwen3:4b-instruct-2507-q4_K_M` QA requests (`hybrid_rrf`) were recorded in the passing 18-step smoke run:

| Request | Type | Latency | Outcome |
|---|---|---:|---|
| QA #1 | Grounded factual | `4.77s` | Answered (`is_valid_citations=true`, `1` citation) |
| QA #2 | Grounded factual | `4.57s` | Answered (`is_valid_citations=true`, `1` citation) |
| QA #3 | Unsupported | `4.29s` | Abstained (`is_abstained=true`, `reason=insufficient_evidence`) |

- **Median of the 3 containerized QA requests:** `4.57s`.
- **Caveat:** These three timings reflect a small single-document smoke run with a warm model and are **not** a controlled speedup benchmark comparing native vs. Docker inference.

---

## 4. Authenticated Browser Walkthrough Observations (`v1.0.0-rc.1`)

During manual authenticated browser testing against the isolated Docker deployment (`http://127.0.0.1:3001`, `EvidenceDesk Demo`), the following end-to-end interactions were observed:
- Grounded factual answering: `12.58s`
- Multi-document synthesis: `13.75s` (two correctly grounded source citations)
- Unsupported-question abstention: `16.22s` (`tier_2_generator_gate`)
- Missing-citation rejection: `6.71s` (`tier_3_grounding_gate`)
- Desktop dark-mode rendering and responsive mobile QA rendering verified.

> **Caveat:** These are actual interactive browser observations, not controlled performance benchmarks.

---

## 5. Historical Held-Out Evaluation Status

- Frozen evaluation fixtures (`apps/api/tests/evaluation/fixtures/` + `tiktoken` asset) remain intact with verified SHA-256 checksums.
- The historical Stage 7/8 `evidencedesk_eval` PostgreSQL database and JSON evaluation reports were stored outside Git on the prior development machine and remain unavailable on this workstation. Historical held-out retrieval/quality metrics from those reports are therefore **not** independently reproducible from local artifacts without an authorized evaluation run.
