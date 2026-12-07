import os
import chromadb
from openai import OpenAI
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from umor import JOKES_TEXT

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ключ теперь берется из настроек Hugging Face (безопасно)
client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"), 
    base_url="https://openrouter.ai/api/v1"
)
chroma = chromadb.Client()

def get_text_from_file(file_path, pdf_path):
    if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    if os.path.exists(pdf_path):
        print(f"Читаем PDF: {pdf_path}")
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
        return text
    return ""

def load_and_index(file_path, pdf_path, collection_name):
    text = get_text_from_file(file_path, pdf_path)
    if not text:
        print(f"Нет данных для {collection_name}.")
        return None
        
    chunks = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 20]
    if len(chunks) < 10:
        chunks = [text[i:i+500] for i in range(0, len(text), 500)]
        
    try:
        chroma.delete_collection(collection_name)
    except:
        pass
    collection = chroma.create_collection(collection_name)
    
    print(f"Векторизация {collection_name} ({len(chunks)} кусков)...")
    for i, chunk in enumerate(chunks):
        emb = client.embeddings.create(input=chunk, model="text-embedding-3-small").data[0].embedding
        collection.add(ids=[str(i)], embeddings=[emb], documents=[chunk])
    return collection

print("Загрузка данных...")
col_book = load_and_index("book.txt", "book.pdf", "book")

with open("temp_jokes.txt", "w", encoding="utf-8") as f:
    f.write(JOKES_TEXT)
col_jokes = load_and_index("temp_jokes.txt", "nonexistent.pdf", "jokes")

print("Базы готовы! Сервер запущен.")

class Question(BaseModel):
    text: str
    mode: str

@app.post("/ask")
def ask_ai(q: Question):
    collection = col_book if q.mode == 'book' else col_jokes
    if not collection:
        return {"answer": "База данных не загружена. Проверьте файлы."}
        
    q_emb = client.embeddings.create(input=q.text, model="text-embedding-3-small").data[0].embedding
    results = collection.query(query_embeddings=[q_emb], n_results=3)
    context = "\n".join(results["documents"][0])
    
    if q.mode == 'book':
        prompt = f"Ты ассистент по учебнику. Ответь на вопрос ОПИРАЯСЬ ТОЛЬКО на этот текст:\n{context}\n\nВопрос: {q.text}"
    else:
        prompt = f"Ты черный юморист. Ответь на вопрос, используя эти анекдоты:\n{context}\n\nВопрос: {q.text}"
        
    resp = client.chat.completions.create(
        model="openrouter/free", 
        messages=[{"role": "user", "content": prompt}]
    )
    return {"answer": resp.choices[0].message.content}
