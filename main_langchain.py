import os
from dotenv import load_dotenv
import pprint

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
load_dotenv()

openai_key = os.getenv("OPENAI_API_KEY")
model = ChatOpenAI(model="gpt-3.5-turbo", openai_api_key=openai_key)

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

# Now we can query the Chroma object for similar sentences
# retriever = vectordb.as_retriever()

# res_docs = retriever.invoke("how much did microsoft raise?", k=2)
# print(res_docs)
