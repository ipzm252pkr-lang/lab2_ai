"""
1. Побудуйте графік залежності Context Recall від розміру chunk_overlap (від 0 до 150 символів).  
2. Визначте «точку деградації» для кожної стратегії (розмір блоку, при якому пошук перестає знаходити правильну відповідь). 
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb
from chromadb.config import Settings

print("ГРАФІКИ ТА ТОЧКА ДЕГРАДАЦІЇ")

try:
    with open('data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    long_text = data['long_text']
    questions_and_answers = data['questions_and_answers']
except FileNotFoundError:
    print("Помилка: файл data.json не знайдено. Запустіть спочатку task1.py")
    exit(1)

# Ініціалізація embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def calculate_context_recall_simple(collection, questions_and_answers, embeddings, k=3):
    """Обчислює Context Recall"""
    found_answers = 0
    total_questions = len(questions_and_answers)
    
    for qa in questions_and_answers:
        question = qa['question']
        answer = qa['answer'].lower()
        
        query_embedding = embeddings.embed_query(question)
        results = collection.query(query_embeddings=[query_embedding], n_results=k)
        
        retrieved_docs = results['documents'][0] if results['documents'] else []
        
        for doc in retrieved_docs:
            if answer in doc.lower():
                found_answers += 1
                break
    
    return found_answers / total_questions if total_questions > 0 else 0

print("\nЗАЛЕЖНІСТЬ CONTEXT RECALL ВІД CHUNK_OVERLAP")

overlap_values = [0, 25, 50, 75, 100, 125, 150]
chunk_sizes = [500, 200]

results_by_overlap = {size: [] for size in chunk_sizes}

for chunk_size in chunk_sizes:
    print(f"\nТестування для chunk_size={chunk_size}:")
    
    for overlap in overlap_values:
        print(f"  overlap={overlap}...", end=" ", flush=True)
        
        # Створення чанків
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap
        )
        docs = splitter.create_documents([long_text])
        
        # Створення векторної бази
        client = chromadb.Client(Settings(anonymized_telemetry=False))
        collection = client.create_collection(name=f"test_{chunk_size}_{overlap}")
        
        texts = [doc.page_content for doc in docs]
        embs = embeddings.embed_documents(texts)
        
        collection.add(
            embeddings=embs,
            documents=texts,
            ids=[f"doc_{i}" for i in range(len(texts))]
        )
        
        # Обчислення Context Recall
        cr = calculate_context_recall_simple(collection, questions_and_answers, embeddings)
        results_by_overlap[chunk_size].append(cr)
        
        print(f"CR={cr:.2f}")

# Побудова графікаprint("\nПобудова графіка залежності CR від overlap...")
plt.figure(figsize=(12, 6))

for chunk_size in chunk_sizes:
    plt.plot(overlap_values, results_by_overlap[chunk_size], 
             marker='o', linewidth=2, markersize=8,
             label=f'Fixed {chunk_size}')

# Референсна лінія для semantic
semantic_cr = 0.8
plt.axhline(y=semantic_cr, color='red', linestyle='--', 
            linewidth=2, label='Semantic (Reference)')

plt.xlabel('Розмір перекриття (символів)', fontsize=12)
plt.ylabel('Context Recall', fontsize=12)
plt.title('Залежність Context Recall від Chunk Overlap', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.ylim([0, 1])

plt.tight_layout()
plt.savefig('graph_recall_vs_overlap.png', dpi=300, bbox_inches='tight')

print("\nПОШУК ТОЧКИ ДЕГРАДАЦІЇ")

chunk_sizes_degradation = [500, 300, 150, 100, 50, 30, 15]
recall_degradation = []

for chunk_size in chunk_sizes_degradation:
    print(f"Тестування chunk_size={chunk_size}...", end=" ", flush=True)
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=0
    )
    docs = splitter.create_documents([long_text])
    
    client = chromadb.Client(Settings(anonymized_telemetry=False))
    collection = client.create_collection(name=f"degradation_{chunk_size}")
    
    texts = [doc.page_content for doc in docs]
    embs = embeddings.embed_documents(texts)
    
    collection.add(
        embeddings=embs,
        documents=texts,
        ids=[f"doc_{i}" for i in range(len(texts))]
    )
    
    cr = calculate_context_recall_simple(collection, questions_and_answers, embeddings)
    recall_degradation.append(cr)
    
    print(f"Recall={cr:.2f}")


print("\nРЕЗУЛЬТАТИ ДЕГРАДАЦІЇ:")

for size, recall in zip(chunk_sizes_degradation, recall_degradation):
    print(f"Size: {size:4d} | Recall: {recall:.2f}")

# Визначення точки деградації
critical_threshold = 0.4
critical_size = None
for size, recall in zip(chunk_sizes_degradation, recall_degradation):
    if recall < critical_threshold:
        critical_size = size
        break

if critical_size:
    print(f"\nТочка деградації: {critical_size} символів (Recall < {critical_threshold})")
else:
    print(f"\nДеградація не досягнута в досліджуваному діапазоні")

print("\nПобудова графіка точки деградації...")
plt.figure(figsize=(12, 6))
plt.plot(chunk_sizes_degradation, recall_degradation, 
         marker='o', linewidth=2.5, markersize=10, color='red')

plt.xlabel('Розмір чанка (символів)', fontsize=12)
plt.ylabel('Context Recall', fontsize=12)
plt.title('Точка деградації: Recall при зменшенні розміру чанка (Overlap = 0)', 
          fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.ylim([0, 1])

# Додавання критичної межі
if critical_size:
    plt.axvline(x=critical_size, color='orange', linestyle='--', 
                linewidth=2, label=f'Точка деградації ({critical_size} символів)')
    plt.legend(fontsize=10)

plt.tight_layout()
plt.savefig('graph_degradation_point.png', dpi=300, bbox_inches='tight')

results_task3 = {
    'overlap_experiment': {
        'overlap_values': overlap_values,
        'results': {
            str(size): values for size, values in results_by_overlap.items()
        }
    },
    'degradation_experiment': {
        'chunk_sizes': chunk_sizes_degradation,
        'recall_values': recall_degradation,
        'critical_size': critical_size,
        'critical_threshold': critical_threshold
    }
}

with open('task3_results.json', 'w', encoding='utf-8') as f:
    json.dump(results_task3, f, ensure_ascii=False, indent=2)