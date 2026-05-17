# Document RAG Application

This project is a Flask-based Retrieval-Augmented Generation application for PDF corpora. It ingests documents from the local `data/` directory, builds embeddings with OpenAI, stores retrievable vectors in pgvector when configured, and exposes both a browser UI and an agent-backed API for document-grounded Q&A.

## What It Does

- Loads PDF documents from `data/`
- Builds a global LlamaIndex vector index at startup
- Optionally persists retrievable embeddings in PostgreSQL + pgvector
- Shows a document library UI with one detail page per file
- Generates a study-oriented summary for each document on demand
- Exposes a ReAct agent with retrieval, corpus-stats, and general-knowledge tools
- Provides a health endpoint with OpenAI and pgvector readiness information

## Current Architecture At A Glance

- Runtime: Flask application in `app.py`
- Primary corpus source: local PDF files in `data/`
- LLM: `gpt-4o-mini`
- Embeddings: `text-embedding-3-small`
- Retrieval backend: pgvector when `PGVECTOR_*` variables are configured
- UI templates: `templates/index.html` and `templates/document.html`

## Prerequisites

- Python 3.11+
- An OpenAI API key
- PostgreSQL with pgvector if you want retrieval through `document_retrieval_tool`
- `uv` for environment and dependency management

## Setup

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment variables

```bash
cp .env_example .env
```

Set at least:

```dotenv
OPENAI_API_KEY=sk-...
PGVECTOR_HOST=localhost
PGVECTOR_PORT=5432
PGVECTOR_DATABASE=resume_rag
PGVECTOR_USER=postgres
PGVECTOR_PASSWORD=postgres
PGVECTOR_TABLE=document_embeddings
APP_LOG_LEVEL=INFO
```

### 3. Start PostgreSQL with pgvector

If you already have PostgreSQL available, create the database and enable the extension:

```sql
CREATE DATABASE resume_rag;
\c resume_rag;
CREATE EXTENSION IF NOT EXISTS vector;
```

Or use the bundled container setup:

```bash
docker compose up -d pgvector
```

The container initializes pgvector using `db/init/01-init-pgvector.sql`.

### 4. Add documents

Put your target PDF corpus into `data/`.

```text
data/
  textbook.pdf
  vendor-spec.pdf
  lab-manual.pdf
```

### 5. Run the app

```bash
uv run python app.py
```

The server runs on `http://localhost:5001`.

## UI Workflow

1. Open `http://localhost:5001`
2. Browse the indexed document list
3. Open a document detail page at `/document/<id>`
4. Ask the built-in ReAct agent questions from the home page

Each document page shows:

- the source filename
- an AI-generated summary
- an excerpt of the raw extracted text

## API Endpoints

### `GET /`

Returns the main document library UI.

### `GET /document/<id>`

Returns the detail page for a single indexed document.

### `GET /health`

Returns readiness information for:

- OpenAI configuration
- number of loaded documents
- pgvector configuration and table name
- loaded agent tools

### `POST /agent/query`

Request:

```json
{
  "message": "What constraints does the document define for the storage layer?"
}
```

Response:

```json
{
  "answer": "..."
}
```

You can include agent trace output for debugging:

```json
{
  "message": "Compare the sections that define the data model and query execution model.",
  "include_trace": true
}
```

Example traced response:

```json
{
  "answer": "...",
  "trace": [
    {"event": "tool_call", "tool_name": "document_retrieval_tool"},
    {"event": "tool_result", "tool_name": "document_retrieval_tool", "is_error": false}
  ]
}
```

## Agent Tools

The ReAct agent currently uses these tools:

- `document_retrieval_tool`: corpus-grounded retrieval through pgvector
- `document_stats_tool`: compact corpus overview and file listing
- `general_knowledge_tool`: fallback for broader non-corpus questions
- `ArxivToolSpec`: optional pre-built LlamaIndex integration, if available

## Recommended Source Documents

For a strong RAG exercise, choose a source that is specific, long, and structured enough that direct prompting is unreliable without retrieval.

Good document categories:

1. Internal engineering standards, architecture handbooks, or operational runbooks.
2. Niche vendor specifications or integration manuals with limited public circulation.
3. Long academic monographs, dissertations, or specialized technical manuals.
4. Regulatory implementation guides with appendices and procedural detail.
5. Internal platform documentation exports with SOPs, troubleshooting, and API notes.

Selection criteria:

1. The source should be large enough to require retrieval.
2. The facts and terminology should not be broadly memorized by common LLMs.
3. The material should have chapters, sections, appendices, or similarly stable anchors.
4. You should have clear permission to use the material.

## Current Limitations

- All PDFs are loaded at application startup.
- The app builds an in-memory global index every launch.
- Document summaries are cached only in process memory.
- The global in-memory `query_engine` is created but not directly exposed through a dedicated endpoint.
- There is no separate offline ingestion pipeline yet.
- There are no explicit citations by page or section in the UI summary view.

## Development Notes

- If pgvector is not configured, the app still starts, but retrieval will be degraded.
- The health endpoint reports `degraded` when pgvector retrieval is unavailable.
- The architecture reference for this project is in `doc/ARCHITECTURE.md`.
- The operational runbook for setup, ingestion, and validation is in `doc/OPERATIONS.md`.
- The document selection and corpus-prep checklist is in `doc/INGESTION-CHECKLIST.md`.
