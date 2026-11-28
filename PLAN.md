# 30-Day GenAI Plan

One small, runnable feature per day. The order follows the 8 weeks of the Udemy course
*AI Engineer Core Track: LLM Engineering, RAG, QLoRA, Agents* (Ligency, Ed Donner).
All code in this repo is written from scratch to practise the same ideas; it is not a copy of the course notebooks.

| Day | Feature (what gets committed) | Course source |
|----:|-------------------------------|---------------|
| 1 | OpenAI-compatible LLM client (OpenAI / Ollama / OpenRouter / Gemini) with an offline fake transport | W1 D1-D2: Ollama, first API call, system vs user prompts, OpenAI-compatible endpoints |
| 2 | Website summarizer: HTML to clean text to summary prompt | W1 D1: website summarizer |
| 3 | Token counter plus context-window and cost estimator | W1 D4: tokens, tokenizers, context windows, API costs |
| 4 | Two-step brochure generator (JSON link picker, then brochure) with streaming | W1 D5: chained calls, JSON prompts, streaming |
| 5 | Multi-model arena: one prompt to many models, latency/answer table, LLM-vs-LLM chat | W2 D1: multiple frontier APIs, LLM vs LLM |
| 6 | Gradio streaming chat UI with a system prompt | W2 D2-D3: Gradio, chat UIs, streaming |
| 7 | Tool registry: Python function to JSON schema, dispatch loop for multiple tool calls | W2 D4: how tool calling works |
| 8 | Airline assistant tools backed by SQLite (price lookup, booking) | W2 D4-D5: tools with a database, multi-tool workflows |
| 9 | Hugging Face pipelines CLI (sentiment, NER, Q&A) with lazy imports | W3 D2: pipelines |
| 10 | Chat-template and special-token explorer (render Llama-style prompts, compare tokenizers) | W3 D3: tokenizers, chat templates |
| 11 | Meeting-minutes generator: transcript to structured minutes, Whisper pluggable | W3 D5: Whisper meeting minutes |
| 12 | Elo leaderboard from pairwise model battles (arena style) | W4 D1-D2: benchmarks, leaderboards, LM Arena |
| 13 | Connect Four engine, LLM-player harness and minimax baseline | W4 D1: Connect Four reasoning benchmark |
| 14 | Code-translation harness: Python to C++/Rust prompt, sandboxed compile-and-time runner | W4 D3-D5: code generation showdown |
| 15 | Document loader and chunkers (fixed with overlap, recursive, heading-aware) | W5 D2, D5: chunking strategies |
| 16 | Embedding store: pluggable embedder, cosine vector store with persistence (Chroma optional) | W5 D1-D2: embeddings, vector stores |
| 17 | RAG pipeline with conversation history and citations | W5 D3: complete RAG pipeline |
| 18 | RAG evals: recall@k, MRR, nDCG on a golden set | W5 D4: retrieval metrics, LLM as judge |
| 19 | Advanced RAG: query rewriting and expansion, reciprocal rank fusion, re-ranking | W5 D5: advanced RAG techniques |
| 20 | Dataset curation: dedupe, length filter, weighted sampling, splits, JSONL export | W6 D1: curating datasets |
| 21 | Batch JSONL builder and result parser for batch LLM APIs | W6 D2: batch processing with Groq |
| 22 | Price-prediction baselines: mean, bag-of-words linear regression, random forest, metrics | W6 D3: traditional ML baselines |
| 23 | Fine-tuning data prep: chat-JSONL validator and fine-tune job status poller | W6 D5: fine-tuning a frontier model |
| 24 | LoRA/QLoRA calculator: trainable parameters and memory by quantization | W7 D1: LoRA, QLoRA, parameter calculations |
| 25 | QLoRA config builder (quantization, LoRA, SFT settings) with validation | W7 D2-D3: hyperparameters, training config |
| 26 | TRL SFT training script, Colab-ready, with dry-run mode and Weights & Biases hooks | W7 D3-D4: SFT trainer, W&B monitoring |
| 27 | Fine-tune evaluation: cross-entropy and perplexity utilities, base vs tuned report | W7 D5: loss, inference on fine-tuned models |
| 28 | Structured outputs: Pydantic deal-scanner schema with validation and retry | W8 D3: structured outputs |
| 29 | Multi-agent planner: tool orchestration, ensemble estimator agent, agent logs | W8 D2, D4: ensemble, planning agents |
| 30 | Capstone: wire the agents into a Gradio UI with a notification hook, polish the README | W8 D5: agentic platform wrap-up |

## Rules for every day

- Small: one focused module (about 150 lines or less), its tests, and a short day README.
- Offline first: tests never call a paid API. Real providers are optional and read keys from environment variables.
- Never commit secrets, datasets, model weights or notebooks with outputs.
- Every day also gets a `Day-N` snapshot folder (no zero padding) with its README, code, tests and demo. If the day builds on the previous one, copy `Day-(N-1)` there and apply the update; if the feature is independent, the folder holds only that day's files. Run it with `pytest Day-N`.
- Commit message: `Day NN: <feature>`.
