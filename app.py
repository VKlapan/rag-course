import os
from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv
from flask import Flask, render_template, abort

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

load_dotenv()

app = Flask(__name__)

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


if __name__ == "__main__":
    app.run(debug=True, port=5001)
