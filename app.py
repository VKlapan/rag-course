import os
import asyncio
import logging
import time
from typing import Any
from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv
from flask import Flask, render_template, abort, jsonify, request

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
    StorageContext,
)
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.agent.workflow.workflow_events import (
    AgentInput,
    AgentOutput,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

load_dotenv()

app = Flask(__name__)

logging.basicConfig(
    level=getattr(logging, os.getenv("APP_LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
agent_logger = logging.getLogger("agent_trace")

EMBED_DIM = 1536

Settings.llm = OpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"), max_tokens=2048)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=os.getenv("OPENAI_API_KEY"))

DATA_DIR = Path("./data")

# Завантажуємо всі PDF при старті сервера
print("Завантаження документів...")
reader = SimpleDirectoryReader(input_dir=str(DATA_DIR), required_exts=[".pdf"])
all_docs = reader.load_data()

# Групуємо сторінки по файлу
docs_by_file = defaultdict(list)
for doc in all_docs:
    source = doc.metadata.get("file_name", "unknown")
    docs_by_file[source].append(doc)

# Список документів (ім'я файлу без розширення)
documents = [
    {"id": i, "filename": fname, "name": Path(fname).stem}
    for i, fname in enumerate(sorted(docs_by_file.keys()))
]

print(f"Знайдено {len(documents)} документів")

# Індекс будується один раз для всіх документів (для пошуку)
index = VectorStoreIndex.from_documents(all_docs, show_progress=True)
query_engine = index.as_query_engine(similarity_top_k=15)


def _build_pgvector_query_engine():
    """Build a pgvector-backed index and return a query engine.

    If pgvector or PostgreSQL is not configured, return None.
    """
    required_vars = [
        "PGVECTOR_HOST",
        "PGVECTOR_PORT",
        "PGVECTOR_DATABASE",
        "PGVECTOR_USER",
        "PGVECTOR_PASSWORD",
    ]
    if any(not os.getenv(name) for name in required_vars):
        print("PGVector is not configured. Set PGVECTOR_* env vars to enable retrieval tool.")
        return None

    try:
        from llama_index.vector_stores.postgres import PGVectorStore

        for i, doc in enumerate(all_docs):
            file_name = doc.metadata.get("file_name", "unknown")
            page_label = doc.metadata.get("page_label", str(i))
            doc.id_ = f"{Path(file_name).stem}-p{page_label}-{i}"

        vector_store = PGVectorStore.from_params(
            host=os.getenv("PGVECTOR_HOST"),
            port=int(os.getenv("PGVECTOR_PORT", "5432")),
            database=os.getenv("PGVECTOR_DATABASE"),
            user=os.getenv("PGVECTOR_USER"),
            password=os.getenv("PGVECTOR_PASSWORD"),
            table_name=os.getenv("PGVECTOR_TABLE", "document_embeddings"),
            embed_dim=EMBED_DIM,
            hnsw_kwargs={
                "hnsw_m": 16,
                "hnsw_ef_construction": 64,
                "hnsw_ef_search": 40,
                "hnsw_dist_method": "vector_cosine_ops",
            },
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        pg_index = VectorStoreIndex.from_documents(
            all_docs,
            storage_context=storage_context,
            show_progress=True,
        )
        print("PGVector index initialized successfully")
        return pg_index.as_query_engine(similarity_top_k=6)
    except Exception as exc:
        print(f"Failed to initialize PGVector retrieval: {exc}")
        return None


pg_query_engine = _build_pgvector_query_engine()

# Кеш summaries щоб не робити повторні запити
_summary_cache = {}


def get_document_summary(document_id: int) -> dict:
    if document_id in _summary_cache:
        return _summary_cache[document_id]

    document = next((doc for doc in documents if doc["id"] == document_id), None)
    if not document:
        return {}

    filename = document["filename"]
    docs = docs_by_file[filename]
    document_text = "\n\n".join(d.text for d in docs)

    # Будуємо окремий індекс тільки для цього документа
    document_index = VectorStoreIndex.from_documents(docs)
    document_qe = document_index.as_query_engine()

    summary = document_qe.query(
        "Generate a concise study-oriented summary of this document including: "
        "1) the main topic or subject, 2) the intended audience if it is inferable, "
        "3) the most important concepts or sections, 4) notable technical terms, "
        "and 5) the main practical takeaways. Be specific and concise."
    )

    result = {
        "id": document_id,
        "name": document["name"],
        "filename": filename,
        "summary": str(summary),
        "document_text": (
            document_text[:3000] + "..." if len(document_text) > 3000 else document_text
        ),
    }
    _summary_cache[document_id] = result
    return result


def document_retrieval_tool(user_query: str) -> str:
    """Retrieve concise document-grounded information from pgvector index by query."""
    if pg_query_engine is None:
        return (
            "PGVector retrieval is unavailable. Configure PGVECTOR_* environment variables "
            "and make sure PostgreSQL with pgvector extension is running."
        )

    prompt = (
        "Find the most relevant document passages for this question. "
        "Answer concisely in 5-8 bullet points and include only facts supported by context. "
        f"Question: {user_query}"
    )
    response = pg_query_engine.query(prompt)
    source_files = []
    for node in response.source_nodes:
        source_name = node.metadata.get("file_name", "unknown")
        if source_name not in source_files:
            source_files.append(source_name)

    sources = ", ".join(source_files[:5]) if source_files else "none"
    return f"{str(response).strip()}\n\nSources: {sources}"


def document_stats_tool() -> str:
    """Return compact statistics about currently indexed documents."""
    names = [doc["name"] for doc in documents]
    top_names = ", ".join(names[:10]) if names else "none"
    return (
        f"Indexed documents: {len(documents)}. "
        f"Available files: {top_names}. "
        "Use document_retrieval_tool for detailed facts grounded in the corpus."
    )


def general_knowledge_tool(question: str) -> str:
    """Answer non-corpus questions using the base LLM."""
    response = Settings.llm.complete(
        "Answer this question briefly and clearly in 3-6 sentences: "
        f"{question}"
    )
    return str(response)


def build_react_agent() -> ReActAgent:
    tool_list = [
        FunctionTool.from_defaults(
            fn=document_retrieval_tool,
            name="document_retrieval_tool",
            description=(
                "Use for questions about the indexed documents, concepts, passages, "
                "or evidence from source files. Powered by pgvector retrieval."
            ),
        ),
        FunctionTool.from_defaults(
            fn=document_stats_tool,
            name="document_stats_tool",
            description="Use to get current corpus stats and document list.",
        ),
        FunctionTool.from_defaults(
            fn=general_knowledge_tool,
            name="general_knowledge_tool",
            description=(
                "Use for general questions unrelated to the indexed documents or when broader context is needed."
            ),
        ),
    ]

    # Pre-built LlamaIndex integration tool (community integration).
    try:
        from llama_index.tools.arxiv import ArxivToolSpec

        tool_list.extend(ArxivToolSpec().to_tool_list())
    except Exception as exc:
        print(f"Arxiv pre-built tool is unavailable: {exc}")

    return ReActAgent(
        name="document_react_agent",
        llm=Settings.llm,
        tools=tool_list,
        streaming=False,
        system_prompt=(
            "You are a document research assistant. Prefer document_retrieval_tool for corpus-grounded facts, "
            "document_stats_tool for corpus overview, and general_knowledge_tool for broader conversation. "
            "Cite concrete facts and avoid inventing document details."
        ),
    )


react_agent = build_react_agent()


def _safe_for_trace(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool, list, dict)):
        return value
    return str(value)


def run_react_query(user_query: str) -> tuple[str, list[dict[str, Any]]]:
    async def _runner() -> tuple[str, list[dict[str, Any]]]:
        trace: list[dict[str, Any]] = []
        handler = react_agent.run(user_msg=user_query)

        async for event in handler.stream_events():
            if isinstance(event, AgentInput):
                trace_item = {
                    "event": "agent_input",
                    "agent": event.current_agent_name,
                }
                trace.append(trace_item)
                agent_logger.info("AGENT_INPUT: %s", trace_item)
            elif isinstance(event, ToolCall):
                trace_item = {
                    "event": "tool_call",
                    "tool_name": event.tool_name,
                    "tool_kwargs": _safe_for_trace(event.tool_kwargs),
                    "tool_id": event.tool_id,
                }
                trace.append(trace_item)
                agent_logger.info("TOOL_CALL: %s", trace_item)
            elif isinstance(event, ToolCallResult):
                trace_item = {
                    "event": "tool_result",
                    "tool_name": event.tool_name,
                    "tool_id": event.tool_id,
                    "is_error": event.tool_output.is_error,
                    "content": _safe_for_trace(event.tool_output.content),
                }
                trace.append(trace_item)
                agent_logger.info("TOOL_RESULT: %s", trace_item)
            elif isinstance(event, AgentOutput):
                trace_item = {
                    "event": "agent_output",
                    "agent": event.current_agent_name,
                    "response": _safe_for_trace(event.response.content),
                }
                trace.append(trace_item)
                agent_logger.info("AGENT_OUTPUT: %s", trace_item)

        result = await handler
        return str(result), trace

    start_ts = time.perf_counter()
    try:
        answer, trace = asyncio.run(_runner())
        agent_logger.info(
            "AGENT_COMPLETED duration_ms=%.2f query=%s",
            (time.perf_counter() - start_ts) * 1000,
            user_query,
        )
        return answer, trace
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            answer, trace = loop.run_until_complete(_runner())
            agent_logger.info(
                "AGENT_COMPLETED duration_ms=%.2f query=%s",
                (time.perf_counter() - start_ts) * 1000,
                user_query,
            )
            return answer, trace
        finally:
            loop.close()


@app.route("/")
def index_page():
    return render_template("index.html", documents=documents)


@app.route("/document/<int:document_id>")
def document_detail(document_id: int):
    document = next((doc for doc in documents if doc["id"] == document_id), None)
    if not document:
        abort(404)
    data = get_document_summary(document_id)
    return render_template("document.html", document=data)


@app.route("/health", methods=["GET"])
def health():
    tool_names = [tool.metadata.name for tool in (react_agent.tools or [])]
    pgvector_configured = all(
        [
            os.getenv("PGVECTOR_HOST"),
            os.getenv("PGVECTOR_PORT"),
            os.getenv("PGVECTOR_DATABASE"),
            os.getenv("PGVECTOR_USER"),
            os.getenv("PGVECTOR_PASSWORD"),
        ]
    )
    payload = {
        "status": "ok" if pg_query_engine is not None else "degraded",
        "openai_configured": bool(os.getenv("OPENAI_API_KEY")),
        "documents_loaded": len(all_docs),
        "documents": len(documents),
        "pgvector": {
            "configured": pgvector_configured,
            "ready": pg_query_engine is not None,
            "table": os.getenv("PGVECTOR_TABLE", "document_embeddings"),
        },
        "agent": {
            "name": react_agent.name,
            "tools_count": len(tool_names),
            "tools": tool_names,
            "arxiv_tool_enabled": any("arxiv" in name.lower() for name in tool_names),
        },
    }
    return jsonify(payload)


@app.route("/agent/query", methods=["POST"])
def agent_query():
    payload = request.get_json(silent=True) or {}
    user_message = (payload.get("message") or "").strip()
    include_trace = bool(payload.get("include_trace", False))
    if not user_message:
        return jsonify({"error": "message is required"}), 400

    try:
        answer, trace = run_react_query(user_message)
        response_payload = {"answer": answer}
        if include_trace:
            response_payload["trace"] = trace
        return jsonify(response_payload)
    except Exception as exc:
        return jsonify({"error": f"Agent failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001)
