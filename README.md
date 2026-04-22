# STATOUR

STATOUR is a multi-agent tourism analytics assistant for Moroccan tourism data. It combines:

- a Flask API with a static single-page frontend for production-style use
- a Streamlit UI for local exploration
- an orchestrator that routes requests to three agents:
  - `analytics` for structured APF dataset analysis and chart generation
  - `researcher` for web search plus RAG-backed tourism context
  - `normal` for platform guidance and general conversation

## Project Structure

- `server.py`: Flask server, REST API, SSE streaming, static frontend host
- `frontend/index.html`: single-file frontend client
- `agents/`: orchestrator and agent implementations
- `tools/`: RAG, search, and knowledge-base generation utilities
- `ui/`: Streamlit app and UI state/components
- `config/settings.py`: environment loading and runtime settings
- `data/apf_data.xlsx`: primary bundled dataset
- `knowledge_base/documents/`: markdown documents indexed by the RAG layer
- `tests/`: regression tests for setup, session persistence, and server session isolation

## Requirements

- Python 3.9+
- Access to Azure OpenAI

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file from `.env.example` and fill in the required values.

## Environment Variables

Required:

- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_DEPLOYMENT`
- `AZURE_OPENAI_WEBSEARCH_DEPLOYMENT`

Recommended:
- deploy a model that supports Azure OpenAI `web_search` for the researcher agent

Optional:

- `AZURE_OPENAI_API_VERSION`: defaults to `2024-12-01-preview`
- `CORS_ALLOWED_ORIGINS`: comma-separated list of allowed cross-origin frontends
- `SESSION_COOKIE_NAME`: session cookie name, defaults to `statour_sid`
- `SESSION_COOKIE_SECURE`: set to `true` behind HTTPS in production
- `STATOUR_HISTORY_ROOT`: override the on-disk chat history root

## Run Locally

Primary app:

```bash
python3 server.py
```

Then open `http://localhost:5000`.

Alternative Streamlit UI:

```bash
streamlit run ui/app.py
```

## Build, Test, and Validate

Run the regression suite:

```bash
python3 -m unittest discover -s tests -v
```

Run syntax validation without writing bytecode into system cache paths:

```bash
PYTHONPYCACHEPREFIX=/tmp/statour-pyc python3 -m py_compile \
  server.py \
  config/settings.py \
  utils/base_agent.py \
  utils/cache.py \
  utils/logger.py \
  agents/normal_agent.py \
  agents/researcher_agent.py \
  agents/orchestrator.py \
  agents/data_analytics_agent.py \
  ui/app.py \
  ui/state/session.py \
  tools/search_tools.py \
  tools/rag_tools.py \
  tools/knowledge_generator.py \
  rebuild_knowledge_base.py
```

## Knowledge Base Maintenance

Rebuild the markdown knowledge base and Chroma index:

```bash
python3 rebuild_knowledge_base.py
```

The script prefers `data/fact_statistiques_apf.xlsx` when present and falls back to `data/apf_data.xlsx`.

## Production Notes

- The Flask app now isolates chat history and orchestrator state per browser session instead of sharing a single global conversation context.
- Cross-origin access is disabled by default unless origins are explicitly listed in `CORS_ALLOWED_ORIGINS`.
- Session cookies are `HttpOnly` and `SameSite=Lax`; set `SESSION_COOKIE_SECURE=true` when running behind HTTPS.
- The frontend sanitizes rendered assistant markdown before inserting it into the DOM.
- Azure `web_search` is optional at startup. If the web-search deployment is not configured, the app still boots in degraded mode and the researcher agent falls back to RAG-only behavior where possible.

## Remaining Operational Considerations

- This repository still uses `requirements.txt` rather than a locked dependency file, so fully reproducible builds should use a pinned lockfile in your deployment pipeline.
- For real production deployment, run the Flask app behind a proper WSGI/ASGI process manager and TLS-terminating reverse proxy instead of the built-in development server.
