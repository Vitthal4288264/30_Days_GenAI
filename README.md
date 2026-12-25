# 30 Days of GenAI

One small, tested feature per day for 30 days, following the 8-week syllabus of the Udemy course
*AI Engineer Core Track: LLM Engineering, RAG, QLoRA, Agents* (Ligency, Ed Donner).
The code is my own practice implementation of the ideas, not a copy of the course notebooks.

The full day-by-day plan is in [PLAN.md](PLAN.md). Machine-readable progress is in `progress.json`.

## Run it

```bash
pip install -e .[dev]
pytest
```

Tests are offline. Real model calls are optional and read keys from environment variables (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`) or use a local Ollama server.

## Day folders

Every finished day also has a self-contained snapshot folder, `Day-1`, `Day-2`, and so on. A snapshot holds that day's
README, code, tests and demo; when a day builds on the previous one, the earlier code is carried forward into it.
Root `pytest` runs the cumulative package in `src/` and `tests/` and skips the snapshots. Run a snapshot with:

```bash
pytest Day-29
python Day-29/demo.py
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
| 30 | Capstone: agents in a Gradio UI | |
