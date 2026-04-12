# CV RAG Application

A web application that processes candidate CVs (PDF files) using **LlamaIndex** and **OpenAI**, and presents them as a browsable list with AI-generated profile summaries.

## Features

- Loads all PDF CVs from the `data/` directory
- Indexes documents using LlamaIndex + OpenAI embeddings
- Web interface listing all candidates
- Per-candidate detail page with an AI-generated summary of skills and professional highlights
- Summaries are cached in memory — generated once per candidate per session

## Tech Stack

- **LlamaIndex** — document loading, indexing, and querying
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
```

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
