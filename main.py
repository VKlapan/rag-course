import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

load_dotenv()

# Використовуємо модель зі списку, який ти отримав
# ПРИМІТКА: LlamaIndex з новим SDK очікує повний шлях з "models/"
MODEL_NAME = "models/gemini-2.5-flash"

Settings.llm = GoogleGenAI(
    model=MODEL_NAME, 
    api_key=os.getenv("GOOGLE_API_KEY")
)

# Для Embedding також використаємо актуальну модель з твого списку
Settings.embed_model = GoogleGenAIEmbedding(
    model_name="models/gemini-embedding-001",
    api_key=os.getenv("GOOGLE_API_KEY")
)

try:
    print(f"Запуск з моделлю: {MODEL_NAME}")
    
    # Переконайся, що папка 'data' не порожня
    documents = SimpleDirectoryReader("data").load_data()
    
    index = VectorStoreIndex.from_documents(documents)
    
    query_engine = index.as_query_engine()
    response = query_engine.query("What are the main topics in these documents?")
    
    print("\n--- ВІДПОВІДЬ ---")
    print(response)

except Exception as e:
    print(f"\nПомилка: {e}")






# import google.genai as genai
# import os
# from dotenv import load_dotenv

# load_dotenv()
# client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"), http_options={'api_version': 'v1beta'})
# for m in client.models.list():
#     print(m.name)

# models/gemini-2.5-flash

# models/gemini-2.5-pro

# models/gemini-2.0-flash

# models/gemini-2.0-flash-001

# models/gemini-2.0-flash-lite-001

# models/gemini-2.0-flash-lite

# models/gemini-2.5-flash-preview-tts

# models/gemini-2.5-pro-preview-tts

# models/gemma-3-1b-it

# models/gemma-3-4b-it

# models/gemma-3-12b-it

# models/gemma-3-27b-it

# models/gemma-3n-e4b-it

# models/gemma-3n-e2b-it

# models/gemini-flash-latest

# models/gemini-flash-lite-latest

# models/gemini-pro-latest

# models/gemini-2.5-flash-lite

# models/gemini-2.5-flash-image

# models/gemini-2.5-flash-lite-preview-09-2025

# models/gemini-3-pro-preview

# models/gemini-3-flash-preview

# models/gemini-3.1-pro-preview

# models/gemini-3.1-pro-preview-customtools

# models/gemini-3.1-flash-lite-preview

# models/gemini-3-pro-image-preview

# models/nano-banana-pro-preview

# models/gemini-3.1-flash-image-preview

# models/gemini-robotics-er-1.5-preview

# models/gemini-2.5-computer-use-preview-10-2025

# models/deep-research-pro-preview-12-2025

# models/gemini-embedding-001

# models/gemini-embedding-2-preview

# models/aqa

# models/imagen-4.0-generate-001

# models/imagen-4.0-ultra-generate-001

# models/imagen-4.0-fast-generate-001

# models/veo-2.0-generate-001

# models/veo-3.0-generate-001

# models/veo-3.0-fast-generate-001

# models/veo-3.1-generate-preview

# models/veo-3.1-fast-generate-preview

# models/gemini-2.5-flash-native-audio-latest

# models/gemini-2.5-flash-native-audio-preview-09-2025

# models/gemini-2.5-flash-native-audio-preview-12-2025