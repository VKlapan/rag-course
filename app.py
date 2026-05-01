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

# Список кандидатів (ім'я файлу без розширення)
candidates = [
    {"id": i, "filename": fname, "name": Path(fname).stem}
    for i, fname in enumerate(sorted(docs_by_file.keys()))
]

print(f"Знайдено {len(candidates)} кандидатів")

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
            table_name=os.getenv("PGVECTOR_TABLE", "candidate_embeddings"),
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


def get_candidate_summary(candidate_id: int) -> dict:
    if candidate_id in _summary_cache:
        return _summary_cache[candidate_id]

    candidate = next((c for c in candidates if c["id"] == candidate_id), None)
    if not candidate:
        return {}

    filename = candidate["filename"]
    docs = docs_by_file[filename]
    cv_text = "\n\n".join(d.text for d in docs)

    # Будуємо окремий індекс тільки для цього CV
    candidate_index = VectorStoreIndex.from_documents(docs)
    candidate_qe = candidate_index.as_query_engine()

    summary = candidate_qe.query(
        "Generate a professional summary of this candidate including: "
        "1) Full name if available, 2) Current profession/job title, "
        "3) Total years of experience, 4) Top 5 strongest skills, "
        "5) Key professional highlights and achievements. "
        "Be specific and concise."
    )

    result = {
        "id": candidate_id,
        "name": candidate["name"],
        "filename": filename,
        "summary": str(summary),
        "cv_text": cv_text[:3000] + "..." if len(cv_text) > 3000 else cv_text,
    }
    _summary_cache[candidate_id] = result
    return result


def candidate_retrieval_tool(user_query: str) -> str:
    """Retrieve concise candidate information from pgvector index by query."""
    if pg_query_engine is None:
        return (
            "PGVector retrieval is unavailable. Configure PGVECTOR_* environment variables "
            "and make sure PostgreSQL with pgvector extension is running."
        )

    prompt = (
        "Find the most relevant candidate details for this question. "
        "Answer concisely in 5-8 bullet points, include names and facts only from context. "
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


def candidate_stats_tool() -> str:
    """Return compact statistics about currently indexed candidates."""
    names = [c["name"] for c in candidates]
    top_names = ", ".join(names[:10]) if names else "none"
    return (
        f"Indexed candidates: {len(candidates)}. "
        f"Available profiles: {top_names}. "
        "Use candidate_retrieval_tool for detailed facts from CV content."
    )


def general_knowledge_tool(question: str) -> str:
    """Answer non-CV questions using the base LLM."""
    response = Settings.llm.complete(
        "Answer this question briefly and clearly in 3-6 sentences: "
        f"{question}"
    )
    return str(response)


def build_react_agent() -> ReActAgent:
    tool_list = [
        FunctionTool.from_defaults(
            fn=candidate_retrieval_tool,
            name="candidate_retrieval_tool",
            description=(
                "Use for questions about candidates, skills, experience, matching, "
                "and evidence from CVs. Powered by pgvector retrieval."
            ),
        ),
        FunctionTool.from_defaults(
            fn=candidate_stats_tool,
            name="candidate_stats_tool",
            description="Use to get current dataset stats and candidate list.",
        ),
        FunctionTool.from_defaults(
            fn=general_knowledge_tool,
            name="general_knowledge_tool",
            description=(
                "Use for general questions unrelated to CV documents or when broader context is needed."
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
        name="resume_react_agent",
        llm=Settings.llm,
        tools=tool_list,
        streaming=False,
        system_prompt=(
            "You are a hiring assistant agent. Prefer candidate_retrieval_tool for CV-based facts, "
            "candidate_stats_tool for corpus overview, and general_knowledge_tool for broader conversation. "
            "Cite concrete facts and avoid inventing candidate details."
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
    return render_template("index.html", candidates=candidates)


@app.route("/candidate/<int:candidate_id>")
def candidate_detail(candidate_id: int):
    candidate = next((c for c in candidates if c["id"] == candidate_id), None)
    if not candidate:
        abort(404)
    data = get_candidate_summary(candidate_id)
    return render_template("candidate.html", candidate=data)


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
        "candidates": len(candidates),
        "pgvector": {
            "configured": pgvector_configured,
            "ready": pg_query_engine is not None,
            "table": os.getenv("PGVECTOR_TABLE", "candidate_embeddings"),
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
