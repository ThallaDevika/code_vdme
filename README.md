# AI App (Streamlit)

A minimal, production-ready Streamlit app that provides:

- Chat assistant with memory
- File summarization for PDF, TXT, DOCX
- Pluggable providers via OpenAI-compatible API (OpenAI, OpenRouter, Groq, Ollama)


## Quickstart

1) Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

2) Configure a provider

- Copy `.env.example` to `.env` and fill in values
- Or set environment variables directly

Supported providers (OpenAI-compatible):
- OpenAI: base URL inferred by SDK (leave base URL blank)  
- OpenRouter: `https://openrouter.ai/api/v1`  
- Groq: `https://api.groq.com/openai/v1`  
- Ollama (local): `http://localhost:11434/v1`

Common models:
- OpenAI: `gpt-4o-mini`
- OpenRouter: `openrouter/auto`
- Groq: `llama-3.1-8b-instant`
- Ollama: `llama3.1`

3) Run the app

```bash
streamlit run app.py
```

The UI sidebar lets you choose provider, set base URL, API key, and model at runtime.


## Environment variables

You can configure via `.env` or your shell:

- `PROVIDER` — one of: `openai`, `openrouter`, `groq`, `ollama`
- `OPENAI_API_KEY` — API key for OpenAI/OpenRouter/Groq (required if using those)
- `OPENAI_BASE_URL` — custom base URL for OpenAI-compatible endpoints
- `OPENAI_MODEL` — default model name

Note: Ollama typically does not require an API key if running locally.


## Features

- Chat tab with message history and optional streaming
- Summarize tab: upload PDF, DOCX, or TXT, with a map-reduce summarization flow
- Token-aware chunking with `tiktoken` (fallback heuristic used if unavailable)
- Works with any OpenAI-compatible endpoint


## Troubleshooting

- If streaming fails for a given provider, the app automatically falls back to non-streaming
- For PDFs, ensure the file is not scanned-only (use OCR if necessary)
- If using Ollama, ensure the server is running locally: `ollama serve` and pull a model, e.g. `ollama pull llama3.1`


## License

MIT