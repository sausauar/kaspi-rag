import json
import chromadb
from sentence_transformers import SentenceTransformer

# Загружаем чанки из файла
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Загружено чанков: {len(chunks)}")

# Загружаем модель для embeddings (скачается автоматически ~90MB)
print("Загружаем модель...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Создаём локальную векторную базу
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="kaspi")

# Добавляем чанки в базу
print("Создаём embeddings и сохраняем в базу...")
texts = [chunk["text"] for chunk in chunks]
ids = [f"chunk_{i}" for i in range(len(chunks))]
metadatas = [{"source": chunk["source"]} for chunk in chunks]

# Считаем embeddings
embeddings = model.encode(texts, show_progress_bar=True).tolist()

# Сохраняем в ChromaDB
collection.add(
    documents=texts,
    embeddings=embeddings,
    ids=ids,
    metadatas=metadatas
)

print(f"\n✅ Готово! В базе {collection.count()} чанков")

# Тест — проверяем что поиск работает
print("\nТест поиска:")
query = "Как погасить кредит?"
query_embedding = model.encode([query]).tolist()

results = collection.query(
    query_embeddings=query_embedding,
    n_results=3
)

for i, doc in enumerate(results["documents"][0]):
    print(f"\n--- Результат {i+1} ---")
    print(doc[:200])