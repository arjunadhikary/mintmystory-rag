# MintMyStory Knowledge & Catalog RAG Assistant 
[![wakatime](https://wakatime.com/badge/user/6085cf24-02c4-4529-a0d5-a5e3a2e6bfee/project/236eb07b-bfee-43fc-a492-ac59ef383f80.svg)](https://wakatime.com/badge/user/6085cf24-02c4-4529-a0d5-a5e3a2e6bfee/project/236eb07b-bfee-43fc-a492-ac59ef383f80)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
[![License: MPL 2.0](https://img.shields.io/badge/License-MPL%202.0-brightgreen.svg)](https://opensource.org/licenses/MPL-2.0)
[![Website shields.io](https://img.shields.io/website-up-down-green-red/http/shields.io.svg)](http://www.mintmystory.com)
![Repo Size](https://img.shields.io/github/repo-size/arjunadhikary/mintmystory-rag)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg?style=flat-square)](http://makeapullrequest.com)

A standalone Python 3.11 FastAPI retrieval-augmented generation (RAG) service for [MintMyStory](https://mintmystory.com). It answers user questions about **pricing, features, FAQs, public stories, and story series** with verified URL/quote citations and calibrated refusal—kept fresh via an incremental **weekly Saturday-night cron sync**.

---

## Why We Built This (and Not Single-Story Consistency RAG)

Our initial hypothesis was to build a per-story RAG sidecar to prevent character and setting drift across 24-page storybooks. Before shipping it, we audited **22 public 24-page MintMyStory stories (528 pages)** with a cross-family LLM judge (`qwen/qwen3.8-27b` via Groq):

- **Raw high/medium judge flags:** `9 / 528` pages (**1.70%** upper bound; 17/22 stories had zero flags).
- **After inspecting all 9 flags:** 5 were judge false positives or normal narrative progression (e.g., unboxing a parrot from a crate, adding leaves to a bed of sticks), leaving **4 / 528 pages (0.76%, < 1%)** of real minor prop/setting drift.
- **Conclusion:** Full-context generation already solves single-story text consistency (~3k–5k tokens fits in one prompt). See the full analysis in [`docs/DRIFT_AUDIT_REPORT.md`](docs/DRIFT_AUDIT_REPORT.md).

We pivoted the exact same hybrid retrieval + evaluation stack to a problem where **context stuffing genuinely fails**: MintMyStory's growing multi-source corpus of **product docs, pricing plans, FAQs, comparison pages, and hundreds of public stories & series** (`316` live indexed chunks: `58` site pages, `256` public stories, `2` public series, embedded with `gemini-embedding-001` at 768 dimensions).

---

## Architecture

```mermaid
flowchart LR
    Site["MintMyStory Site Pages<br/>(/pricing, /faq, /features, /safety, /vs/*)"] --> SiteSync["Site Connector"]
    PG[("Live Postgres<br/>public stories & series<br/>(zero user PII)")] --> Cron["Weekly Saturday Cron<br/>(0 23 * * 6)"]
    Cron --> CatSync["Incremental Sync<br/>(SHA-256 content_hash diff)"]

    SiteSync --> SQLite[("SQLite + NumPy Index<br/>chunks + float32 embeddings + sync_runs")]
    CatSync --> SQLite

    User["User / NestJS / /demo UI"] -->|POST /ask| API["FastAPI Service"]
    API --> Hybrid["Hybrid Retriever<br/>BM25 + Dense + RRF + optional Rerank"]
    SQLite --> Hybrid
    Hybrid --> QA["Two-Gate Grounded Q&A<br/>(Citations + Low-Score Refusal)"]
    QA --> User
```

### Key Design Decisions
- **SQLite + NumPy `float32` blobs instead of a vector DB:** At hundreds to low-thousands of chunks, L2-normalized matrix multiplication (`docs @ q`) runs in milliseconds with zero vector-DB infrastructure.
- **Incremental weekly Saturday sync (`0 23 * * 6`):** Each chunk carries a deterministic `chunk_id` and SHA-256 `content_hash`. Re-running `make sync-catalog` or `POST /admin/sync` skips unchanged stories (`0` re-embeddings), embeds only new/modified records, and prunes unpublished items.
- **Two-gate grounded Q&A:**
  - *Gate 1 (pre-LLM):* Attaches calibrated `dense_score` (cosine similarity) alongside RRF scores. Out-of-scope queries (e.g., *"What is the weather on Mars?"*, `dense = 0.126 < 0.32`) are refused before calling the LLM—zero hallucination risk and zero LLM tokens spent.
  - *Gate 2 (post-LLM):* Every cited `chunk_id` is mapped back to its SQLite record so URLs, titles, and quotes are never hallucinated.

---

## Quickstart

### Local (Python 3.11 + `uv`)

```bash
cp .env.example .env
# Add LLM_API_KEY (Gemini), JUDGE_LLM_API_KEY (Groq), and DATABASE_URL (for live catalog sync)

make setup-all      # creates .venv (Python 3.11) with dev, local sentence-transformers, and psycopg
make ingest-site    # indexes MintMyStory pricing, FAQs, and public site pages
make sync-catalog   # incrementally syncs public stories & series from Postgres (zero user PII)
make test           # runs pytest
make lint           # runs ruff check
make run            # starts FastAPI on http://localhost:8000 (live chat UI at /demo)
```

### Docker

```bash
cp .env.example .env
docker compose up --build
```

---

## API Reference

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Liveness check + index chunk counts + latest `sync_runs` audit entry |
| `GET /demo` | Single-file live chat UI for a 30-second interactive demo |
| `POST /retrieve` | Retrieve top-$k$ chunks (`bm25`, `dense`, `hybrid`, optional `rerank`, `source_types` filter) |
| `POST /ask` | Grounded assistant returning verified URL/title/quote citations or explicit refusal |
| `POST /admin/sync` | Protected by `x-sync-api-key` header; triggered weekly by `.github/workflows/weekly-catalog-sync.yml` (`0 23 * * 6`) |

---

## Evaluation Harness & Results

> **Policy:** Every number below comes directly from running `eval/eval_retrieval.py` and `eval/eval_qa.py` on **50 hand-labeled queries** (`38` answerable + `12` out-of-scope refusal traps) over MintMyStory's live 315-chunk index at eval time (`316` chunks after adding the unified Pricing Overview chunk; `gemini-embedding-001` 768-dim, `gemini-3.5-flash-lite` generator, `qwen/qwen3.8-27b` Groq cross-family judge).

### 1. Retrieval Evaluation (38 hand-labeled answerable queries)

| Mode | Recall@3 | Recall@5 | Recall@10 | MRR | Hit@3 | Hit@5 | Hit@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.735 | 0.796 | 0.868 | 0.897 | 0.921 | 0.921 | 0.947 |
| **`dense`** | **0.822** | **0.887** | **0.928** | **0.939** | **0.947** | **0.974** | **0.974** |
| `hybrid` | 0.748 | 0.847 | 0.874 | 0.887 | 0.895 | 0.921 | 0.921 |
| `hybrid+rerank` | 0.760 | 0.871 | 0.905 | 0.893 | 0.921 | 0.947 | 0.947 |

### 2. Groundedness, Refusal, Latency & Cost (50 queries)

| Metric | Value |
| --- | ---: |
| Answerable queries | 38 |
| Out-of-scope refusal traps | 12 |
| Citation faithfulness (cross-family judge, `qwen/qwen3.8-27b`) | **100.0%** (36 / 36 grounded) |
| Out-of-scope refusal accuracy | **100.0%** (12 / 12 refused) |
| False refusal rate (answerable) | **5.3%** (2 / 38: `q_017`, `q_030`) |
| Latency p50 / p95 (ms) | **694 / 914** |
| Est. LLM cost / 1,000 queries | **\$0.2021** |
| Judge hallucination stress test (5 synthetic lies) | **5 / 5 caught (100.0% recall)** |
| Judge-human agreement on real answers (20 hand-checked) | **20 / 20 agree** (judge and human both marked every answer faithful) |
| Judge recall on injected lies (5 synthetic hallucinations) | **5 / 5 caught** |
| Cohen's $\kappa$ | **Not reported**: with all 20 real answers positive, $\kappa$ is mathematically undefined (chance agreement = 100%). The 5 synthetic lies are labelled by construction, not by a human, so they do not count as independent agreement. |

---

## Real Failure Cases & Bugs Caught During Evaluation

1. **Why `dense` scored higher than unweighted 50/50 `hybrid` (`MRR 0.939` vs `0.887`; small sample, difference not statistically tested):**
   - `q_030` (*"Are there any Spanish-language stories in the catalog?"*): Spanish stories store `Language: es` rather than the word `"Spanish"`, so BM25 had zero lexical overlap and injected noise into RRF while `gemini-embedding-001` matched Spanish text natively.
   - `q_017` (*"What story series exist on MintMyStory?"*): With only 2 series chunks vs 256 stories, BM25 matched `"MintMyStory"` and `"story"` across FAQ/site pages, pushing series chunks below top-5.
   - **Downstream effect:** Both `q_017` and `q_030` became the only 2 false refusals (`5.3%`) in `eval_qa.py`—confirming Gate 2 failed safely (refused instead of hallucinating) when retrieval missed. Switching default retrieval to `dense` (or weighted RRF favoring dense) plus expanding ISO codes (`es` → `Spanish`) directly fixes both.
2. **TSX ingestion bug caught during manual labeling:** While hand-labeling `q_003` (*"How does the token system work?"*), `/pricing` showed the `<h3>` questions without their multi-line `<p>` answers because our JSX regex excluded leading newlines. Fixing `r">([^<>{}\n][^<>{}]*)<"` → `r">([^<>{}]+)<"` and re-running `make ingest-site` incrementally re-embedded only the 40 changed site chunks without touching the 258 catalog stories.
3. **Judge truncation bug caught in `eval_qa.py`:** Our first QA eval run scored `45.9%` faithfulness because `eval_qa.py` passed the 220-character display snippet (`Citation.source_text`) instead of the full cited chunk text to the Groq judge. Passing `chunk_by_id[c.chunk_id].text` restored true faithfulness to `100.0%`.
4. **Stale source content caught during manual review:** Reviewing `eval/qa_manual_review.csv` revealed an outdated FAQ entry whose copy no longer matched the current children-only product scope (ages 1–12). Updating `faq.ts` and running `make ingest-site` incrementally re-embedded only that 1 changed chunk (`updated=1, unchanged=57`).
5. **Rendered-HTML `sitemap.xml` site connector:** Added `make ingest-sitemap` alongside `make ingest-site` so SSR/SSG pages with nested React components or CMS content can be crawled directly via `sitemap.xml` while keeping Postgres `catalog_connector.py` as the source of truth for public stories (`/@username/slug`) and series.

---

## Limitations & Honest Caveats

Read these before trusting any number above.

- **Small, author-written eval set.** 38 answerable + 12 out-of-scope queries, written for this project and labelled by one person. There are no confidence intervals, so differences like `dense` 0.939 vs `hybrid` 0.887 MRR are a signal, not a proven gap.
- **Threshold tuned on the eval set.** `ASK_MIN_DENSE_SCORE` was raised from 0.32 to 0.45 to 0.55 after looking at the scores of these same queries. The 100% refusal on the 12 traps is therefore partly fitted. A fair test needs a fresh held-out set of out-of-scope questions.
- **Pooling bias in the gold labels.** Gold chunks were chosen from the union of BM25 and dense candidates, so a relevant chunk that neither retriever surfaced can never count as a miss. Recall is likely a little optimistic.
- **Faithfulness is not correctness.** The judge checks an answer against the cited chunk. If the source itself is stale (an outdated FAQ answer was caught this way during manual review), a faithful answer can still be wrong.
- **Single judge family.** Faithfulness was judged by one cross-family model (`qwen/qwen3.8-27b`). Human agreement was 20/20, but all 20 sampled answers were positive, so the judge's ability to catch real-world errors rests on the 5 injected lies.
- **Sitemap crawler hits edge rate-limiting on production.** `--source sitemap` is unit-tested against mock XML/HTML, and a live `--dry-run` against `https://mintmystory.com/sitemap.xml` returned HTTP `429 Too Many Requests` even with a polite `User-Agent` and `Retry-After` backoff (the crawler aborted cleanly without hammering). Production indexing therefore uses `--source local` (or requires allowlisting the indexer / running against a local Next.js build). Note also that `--source sitemap` and `--source local` each replace the other's `site_page` chunks, so use one consistently until a merged mode exists.
- **Single-story drift audit** used public stories only after a re-export; see [`docs/DRIFT_AUDIT_REPORT.md`](docs/DRIFT_AUDIT_REPORT.md).

## NestJS Integration

Drop [`integrations/nestjs/assistant.service.ts`](integrations/nestjs/assistant.service.ts) into MintMyStory's NestJS backend (`apps/api`) and expose a controller route (e.g., `POST /assistant/ask`) that calls `this.assistantService.ask(body.question)`. The client enforces an 8s timeout and fails gracefully if the RAG sidecar restarts.
