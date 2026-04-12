import os
from dotenv import load_dotenv
import pprint

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")
model = ChatOpenAI(model="gpt-4o-mini", openai_api_key=openai_key, max_tokens=16000)

loader = DirectoryLoader('./data', glob='**/*.pdf', show_progress=True, silent_errors=True, loader_cls=PyPDFLoader)
docs = loader.load()

# split text into sentences
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n"],
    chunk_size=1000,
    chunk_overlap=20,
)
documents = text_splitter.split_documents(docs)
print(f"Number of documents: {len(documents)}")

# get embeddings
embedding = OpenAIEmbeddings(api_key=openai_key, model="text-embedding-3-small")

persist_directory = "./db/chroma_db_v1"
os.makedirs(persist_directory, exist_ok=True)

if os.path.exists(os.path.join(persist_directory, "chroma.sqlite3")):
    # БД вже існує — перевіряємо які документи вже є за source
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)
    existing_sources = set(
        m["source"] for m in vectordb.get(include=["metadatas"])["metadatas"]
    )
    new_documents = [d for d in documents if d.metadata.get("source") not in existing_sources]
    if new_documents:
        vectordb.add_documents(new_documents)
        print(f"Додано {len(new_documents)} нових чанків.")
    else:
        print("Нових документів немає. Пропускаємо індексацію.")
else:
    # БД не існує — створюємо вперше
    vectordb = Chroma.from_documents(
        documents=documents, embedding=embedding, persist_directory=persist_directory
    )
    print(f"БД створено з {len(documents)} чанків.")

print(f"Всього в БД: {vectordb._collection.count()}")

# Отримуємо ВСІ документи з БД без similarity search
total_count = vectordb._collection.count()
all_docs = vectordb.get(include=["documents", "metadatas"], limit=total_count)
all_texts = "\n\n---\n\n".join(all_docs["documents"])
print(f"Всього чанків для аналізу: {len(all_docs['documents'])}")

system_prompt = """You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, say that you don't know.
List ALL candidates found in the context without omitting any.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{question}"),
    ]
)

prompt_with_context = prompt.invoke({"context": all_texts, "question": "Extract and display profession and years of commercial experience of every candidate from current CVs"})
response = model.invoke(prompt_with_context)
response = StrOutputParser().invoke(response)

print("==== Answer ====")
print(response)