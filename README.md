# 30 Days of GenAI

One small, tested feature per day for 30 days, following the 8-week syllabus of the Udemy course
*AI Engineer Core Track: LLM Engineering, RAG, QLoRA, Agents* (Ligency, Ed Donner).
The code is my own practice implementation of the ideas, not a copy of the course notebooks.

The full day-by-day plan is in [PLAN.md](PLAN.md). Machine-readable progress is in `progress.json`.

## Where it ended up: the capstone

Day 30 puts the work of Days 22, 28 and 29 behind one page: a feed of listings goes through the Day 28 deal scanner, the Day 29 planner
prices each deal with an ensemble of estimators (Day 22 baselines with fitted weights) and alerts about the best one, and a
notification hook (console, a JSONL file, a webhook) says so. The page shows the table, the alerts and the agent log.

```bash
pip install -e .[ui,structured]
python -m genai30.capstone          # opens http://127.0.0.1:7860 with made-up products and a stand-in "model"; no keys, no network
```

```
 feed.json ──► scanner (Day 28, validated + retried) ──► planner (Day 29) ──► notify (Day 30) ──► console / file / webhook
 prices.jsonl ─► estimators (Day 22) ─► ensemble, weights fitted on held-back rows (Day 29)     ▲
                                                           └─ one agent log, read back into the page's table (Days 29-30) ┘
```

Day 30's [README](days/day30_capstone/README.md) explains the parts and what broke on the way.

## Run it

```bash
pip install -e .[dev]
pytest
```

Tests are offline. Real model calls are optional and read keys from environment variables (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`) or use a local Ollama server.
Heavy libraries are optional extras, imported only inside the functions that need them, and their tests skip themselves when the library is missing:

| Extra | Needed for |
|-------|------------|
| `tokens` | exact token counts (Day 3) |
| `ui` | the Gradio pages (Days 6 and 30) |
| `hf`, `templates` | Hugging Face pipelines and tokenizers (Days 9-11) |
| `pdf` | reading PDFs (Day 15) |
| `ml` | the random forest baseline (Day 22) |
| `structured` | Pydantic validated outputs, the deal scanner and the capstone's real-feed mode (Days 28-30) |
| `qlora`, `train`, `wandb`, `eval` | the QLoRA config, the SFT script and the fine-tune evaluation (Days 25-27) |

With only `.[dev]`, which is what CI installs, 1,995 tests pass and 80 skip. In the environment that made the Day 30 commit, with Gradio, pydantic and scikit-learn installed, 2,144 pass and 46 skip (those need torch, transformers or wandb).

## What is where

| Weeks | Packages in `src/genai30/` | Days |
|-------|----------------------------|------|
| 1: first calls, tokens, chained prompts | `llm` (client, token counting, streaming), `web` | 1-4 |
| 2: several models, UIs and tools | `llm` (arena), `ui`, `tools` | 5-8 |
| 3: open models and meetings | `hf`, `meeting` | 9-11 |
| 4: benchmarks and code generation | `leaderboard`, `connect4`, `codegen` | 12-14 |
| 5: RAG | `rag` | 15-19 |
| 6: data and fine-tuning prep | `curation`, `batch`, `pricing`, `finetune` | 20-23 |
| 7: LoRA and QLoRA | `lora` | 24-27 |
| 8: structured outputs, agents, the capstone | `deals`, `agents`, `capstone` | 28-30 |

## What this repo is not

- **It has hardly touched real models.** Nearly every model reply in the tests and demos is scripted, or comes from a rule-based stand-in. Days 26 and 27 ran the real training libraries, but on a tiny random model on a CPU; nothing was run on a GPU, on Colab, or against a paid API, and no day was run against a real feed. Each day's README says where it stops.
- **The data is made up.** Prices, listings and meeting transcripts are generated, so scores say how a piece behaves, not how good it would be on real data.
- **The pages have no login.** The Gradio pages bind to this computer only; do not expose them on a network as they are.

## Day folders

Every finished day also has a self-contained snapshot folder, `Day-1`, `Day-2`, and so on. A snapshot holds that day's
README, code, tests and demo; when a day builds on the previous one, the earlier code is carried forward into it.
Root `pytest` runs the cumulative package in `src/` and `tests/` and skips the snapshots. Run a snapshot with:

```bash
pytest Day-30
python Day-30/demo.py
```

## Progress

| Day | Feature | Status |
|----:|---------|:------:|
| 1 | [OpenAI-compatible LLM client](days/day01_llm_client/README.md) | done |
| 2 | [Website summarizer](days/day02_website_summarizer/README.md) | done |
| 3 | [Token counter and cost estimator](days/day03_token_cost_estimator/README.md) | done |
| 4 | [Two-step brochure generator with streaming](days/day04_brochure_generator/README.md) | done |
| 5 | [Multi-model arena](days/day05_model_arena/README.md) | done |
| 6 | [Gradio streaming chat UI](days/day06_chat_ui/README.md) | done |
| 7 | [Tool registry and dispatch loop](days/day07_tool_registry/README.md) | done |
| 8 | [Airline assistant tools with SQLite](days/day08_airline_assistant/README.md) | done |
| 9 | [Hugging Face pipelines CLI](days/day09_hf_pipelines/README.md) | done |
| 10 | [Chat-template and special-token explorer](days/day10_chat_templates/README.md) | done |
| 11 | [Meeting-minutes generator](days/day11_meeting_minutes/README.md) | done |
| 12 | [Elo leaderboard from model battles](days/day12_elo_leaderboard/README.md) | done |
| 13 | [Connect Four engine, minimax baseline and LLM-player harness](days/day13_connect_four/README.md) | done |
| 14 | [Code-translation harness: Python to C++ or Rust, built and timed in a sandbox](days/day14_code_translation/README.md) | done |
| 15 | [Document loader and chunkers: fixed, recursive and heading-aware](days/day15_document_chunking/README.md) | done |
| 16 | [Embedding store: pluggable embedder, cosine search, saved to disk](days/day16_embedding_store/README.md) | done |
| 17 | [RAG pipeline with conversation history and citations](days/day17_rag_pipeline/README.md) | done |
| 18 | [RAG evals: recall@k, MRR and nDCG on a golden set](days/day18_rag_evals/README.md) | done |
| 19 | [Advanced RAG: query rewriting, expansion, rank fusion and re-ranking](days/day19_advanced_rag/README.md) | done |
| 20 | [Dataset curation: dedupe, length filter, weighted sampling, splits and JSONL export](days/day20_dataset_curation/README.md) | done |
| 21 | [Batch JSONL builder and result parser for batch LLM APIs](days/day21_batch_jsonl/README.md) | done |
| 22 | [Price-prediction baselines: mean, bag-of-words ridge regression, random forest and scores](days/day22_price_baselines/README.md) | done |
| 23 | [Fine-tuning data prep: chat JSONL validator, cost estimate and a job poller with backoff](days/day23_finetune_prep/README.md) | done |
| 24 | [LoRA and QLoRA calculator: trainable weights and GPU memory by quantization](days/day24_lora_calculator/README.md) | done |
| 25 | [QLoRA config builder: paper defaults, strict JSON, and a checker for the model, the library versions and the GPU](days/day25_qlora_config/README.md) | done |
| 26 | [TRL SFT training script: dry run, Colab-ready, Weights & Biases hooks](days/day26_sft_script/README.md) | done |
| 27 | [Fine-tune evaluation: cross-entropy, perplexity and a base-versus-tuned report](days/day27_finetune_eval/README.md) | done |
| 28 | [Structured outputs: a Pydantic deal scanner with validation and retry](days/day28_structured_outputs/README.md) | done |
| 29 | [Multi-agent planner: an ensemble price estimator, tool orchestration and an agent log](days/day29_multi_agent_planner/README.md) | done |
| 30 | [Capstone: the agents in a Gradio page, with a notification hook](days/day30_capstone/README.md) | done |
