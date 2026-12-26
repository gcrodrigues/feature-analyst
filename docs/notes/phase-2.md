# Phase 2 · Documentation search (RAG) as a tool

**Recall@5: 90%** on 20 questions, with both chunk sizes tested. Measured on 2026-12-26.

## How it works

```mermaid
graph LR
    subgraph Ingestion, once
        md[Markdown files] --> sections --> chunks --> v1[vectors] --> pg[(Postgres + pgvector)]
    end
    subgraph Every search_docs call
        q[query] --> v2[vector] --> pg --> top[5 closest chunks] --> model
    end
```

The graph did not change: `search_docs` is one more tool in the `tools` node. The model
decides whether to call it and with which query, and may search again. In a fixed RAG
pipeline, every question would be searched once, as written, before the model sees it.

## Decisions

| Decision | Choice | Reason | Discarded |
| --- | --- | --- | --- |
| Chunk boundary | One Markdown section, never crossing into another | Every chunk has exactly one section to cite | Fixed-size windows over the whole file |
| Chunk size | At most 1,600 characters | Most sections fit whole: on the Fastify docs the median chunk is about 660 characters. A larger chunk mixes subjects in one vector | Measured against 500 |
| Overlap | 200 characters, only between chunks of the same section | An explanation cut in two is still whole in one of them | None |
| Metadata | File and heading path (`Hooks > onRequest`) | They are the citation. They are also embedded with the text, because many sections never name their own subject | Section title alone, which repeats inside a file |
| Embedding model | `openai/text-embedding-3-small` through OpenRouter | USD 0.02 per million tokens, 8,192 tokens per input, same key and client as the chat model | A local model: free, but one more thing to install |
| Distance | Cosine (`<=>`) | Compares direction, not length | |
| Vector index | None, so the search is exact | There are about a thousand rows. HNSW is faster on large tables, but approximate, so it would add its own misses to the recall | HNSW |
| No index or no database | `search_docs` is not offered and the agent runs on the code only | Documentation is optional | Failing |

## Citations

`submit_answer` gained `cited_sections`, a list of `{file, section}`. A section is accepted
only if:

1. the file exists inside the repository;
2. `search_docs` returned that section in this conversation, in an earlier step;
3. the section is still in the file, because the index is a copy and may be outdated.

A file seen only through `search_docs` cannot go in `cited_files`, which means "I opened
this file". That is what forces the section to be named.

## Evaluation

- `evals/fastify-docs.json`: 20 questions about the Fastify v5.12.10 documentation, each
  with the expected file and section. They were written before any search was run, and
  describe the need instead of repeating the title of the section.
- `feature-analyst-recall` embeds each question and checks the same 5 chunks the agent
  would see. **Recall@5** is the share of questions whose expected file is among them.
  **Section recall@5** also requires the expected section, or a subsection of it.
- It measures the search alone. Whether the model writes good queries and good answers is
  not measured here.
- One expected document per question is strict: another document may also answer it, and
  that counts as a miss.
- With 20 questions, one question is 5 points, so small differences mean little.

## Results

Printed by `feature-analyst-recall` on 2026-12-26 and saved, question by question, in
`evals/results/fastify-docs.json`:

| Index | Max chars | Overlap | Chunks | Recall@5 | Section recall@5 | Cost to index (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| `default` | 1,600 | 200 | 826 | 90% (18/20) | 75% (15/20) | 0.0036 |
| `small` | 500 | 60 | 1,840 | 90% (18/20) | 75% (15/20) | 0.0041 |

**Effect of the chunk size: none on recall@5.** Both sizes missed the same questions. What
changed is the order: the expected section came first in 12 questions with 1,600
characters and in 10 with 500. That is too small a difference to call one better.

**Kept 1,600.** With equal recall, it needs less than half the rows and gives the model
whole sections to read instead of pieces.

What was missed, by both:

| Question about | Missed | Expected section |
| --- | --- | --- |
| Preloading assets before the final response | Document | `.writeEarlyHints(hints, callback)` |
| Checking a custom property on the request | Document | `hasRequestDecorator` |
| Header fields after the body | Section | `.trailer(key, function)` |
| Accepting any content type | Section | `Catch-All` |
| Testing without a network port | Section | `Testing with HTTP injection` |

Smaller chunks did not recover any of them, so size is not the cause. The results file does
not keep which passages were returned instead, so the cause was not investigated. The
questions and the expected sections were not changed after seeing the results.

To reproduce:

```bash
git clone --depth 1 --branch v5.12.10 https://github.com/fastify/fastify ~/dev/fastify
uv run feature-analyst-ingest --repo ~/dev/fastify --docs docs
uv run feature-analyst-ingest --repo ~/dev/fastify --docs docs --index small --max-chars 500 --overlap 60
uv run feature-analyst-recall --repo ~/dev/fastify --questions evals/fastify-docs.json --index default --index small
```

## Real run of the agent

"How do I run a hook for one route only?" on Fastify, 2026-12-26, with
deepseek/deepseek-v4.1-flash: 11 model calls, 14 tool calls, USD 0.0092. The answer cited 3
files and 4 sections, including `docs/Reference/Hooks.md § Route level hooks`, the section
expected for this subject in the question set.

It took more calls than needed. `read_file` returns the first 20,000 characters and has no
way to ask for the rest. `Hooks.md` has 30,656, and the section starts at 22,238, so the
agent opened the file three times and always got the same beginning. It then went around
the cut with `search_code`.

## Fixed from phase 1

- The tools no longer list, read or search `.env*` files, except `.env.example`. Links that
  point to them are refused too.
- A run that ends in an error prints its model calls and cost.
