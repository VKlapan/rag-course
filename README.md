# CV RAG Application

A web application that processes candidate CVs (PDF files) using **LlamaIndex** and **OpenAI**, and presents them as a browsable list with AI-generated profile summaries.

## Features

- Loads all PDF CVs from the `data/` directory
- Indexes documents using LlamaIndex + OpenAI embeddings
- Web interface listing all candidates
- Per-candidate detail page with an AI-generated summary of skills and professional highlights
- Summaries are cached in memory — generated once per candidate per session
- ReAct agent powered by LlamaIndex with multiple tools
- pgvector-based retrieval tool for candidate search and Q&A
- Additional tools for corpus stats and general knowledge conversations

## Tech Stack

- **LlamaIndex** — document loading, indexing, and querying
- **LlamaIndex ReAct Agent** — tool orchestration (reasoning + acting)
- **PostgreSQL + pgvector** — vector retrieval backend for candidate facts
- **OpenAI** — `gpt-4o-mini` for summaries, `text-embedding-3-small` for embeddings
- **Flask** — lightweight web server
- **Python 3.11+**

---

## Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd rag-course
```

### 2. Install dependencies

The project uses [uv](https://github.com/astral-sh/uv) as the package manager.

```bash
uv sync
```

### 3. Configure environment variables

Copy the example env file and add your OpenAI API key:

```bash
cp .env_example .env
```

Open `.env` and set:

```
OPENAI_API_KEY=sk-...
PGVECTOR_HOST=localhost
PGVECTOR_PORT=5432
PGVECTOR_DATABASE=resume_rag
PGVECTOR_USER=postgres
PGVECTOR_PASSWORD=postgres
PGVECTOR_TABLE=candidate_embeddings
```

### 3.1 Setup PostgreSQL with pgvector

Make sure PostgreSQL is running and pgvector extension is enabled:

```sql
CREATE DATABASE resume_rag;
\c resume_rag;
CREATE EXTENSION IF NOT EXISTS vector;
```

Or run pgvector via Docker Compose:

```bash
docker compose up -d pgvector
```

The compose setup is defined in `docker-compose.yml` and auto-runs `db/init/01-init-pgvector.sql`.

### 4. Add CV files

Place PDF files into the `data/` directory:

```
data/
  candidate1.pdf
  candidate2.pdf
  ...
```

### 5. Run the application

```bash
uv run python app.py
```

The server starts at **http://localhost:5001**

> **Note:** On first launch, LlamaIndex will generate embeddings for all PDFs — this takes a few seconds depending on the number of files.

---

## Usage

1. Open **http://localhost:5001** in your browser
2. You will see a list of all candidates (one card per PDF file)
3. Click any candidate to open their profile page
4. The profile page shows an AI-generated summary including:
   - Profession / job title
   - Years of experience
   - Top skills
   - Key professional highlights

---

## ReAct Agent API

The application exposes an endpoint for agent conversations:

- `POST /agent/query`

Request body:

```json
{
  "message": "Which candidate is strongest in NLP and backend Python?"
}
```

Response:

```json
{
  "answer": "...agent response..."
}
```

You can also request full reasoning/tool trace for debugging:

```json
{
  "message": "Compare top 2 candidates for data engineering role",
  "include_trace": true
}
```

Response example with trace:

```json
{
  "answer": "...agent response...",
  "trace": [
    {"event": "tool_call", "tool_name": "candidate_retrieval_tool"},
    {"event": "tool_result", "tool_name": "candidate_retrieval_tool", "is_error": false}
  ]
}
```

Health endpoint:

- `GET /health`

It returns OpenAI/pgvector readiness plus loaded tool information.

The ReAct agent can use:

- `candidate_retrieval_tool` (pgvector retrieval over CV data)
- `candidate_stats_tool` (dataset-level candidate statistics)
- `general_knowledge_tool` (broader non-CV conversation)
- `ArxivToolSpec` (pre-built LlamaIndex integration tool)
