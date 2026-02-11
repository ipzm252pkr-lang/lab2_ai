"""
Реалізуйте різні стратегії чанкінгу. Створить 3 окремі векторні бази для подальшого дослідження
"""

import json
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb
from chromadb.config import Settings

print("СТРАТЕГІЇ ЧАНКІНГУ ТА CONTEXT RECALL")

try:
    with open('data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    long_text = data['long_text']
    questions_and_answers = data['questions_and_answers']
except FileNotFoundError:
    print("Помилка: файл data.json не знайдено. Запустіть спочатку task1.py")
    exit(1)

print("Завантаження моделі embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("\n1. Fixed-size БЕЗ перекриття (chunk_size=150, overlap=0)")
print("-" * 80)
fixed_no_ov_splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=0)
fixed_no_ov_docs = fixed_no_ov_splitter.create_documents([long_text])
print(f"Кількість чанків: {len(fixed_no_ov_docs)}")
print(f"Середня довжина: {sum(len(doc.page_content) for doc in fixed_no_ov_docs) / len(fixed_no_ov_docs):.1f} символів")

print("\n2. Fixed-size З перекриттям (chunk_size=150, overlap=50)")
print("-" * 80)
fixed_with_ov_splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=50)
fixed_with_ov_docs = fixed_with_ov_splitter.create_documents([long_text])
print(f"Кількість чанків: {len(fixed_with_ov_docs)}")
print(f"Середня довжина: {sum(len(doc.page_content) for doc in fixed_with_ov_docs) / len(fixed_with_ov_docs):.1f} символів")

print("\n3. Semantic chunking (адаптивне розбиття)")
print("-" * 80)
semantic_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
semantic_docs = semantic_splitter.create_documents([long_text])
print(f"Кількість чанків: {len(semantic_docs)}")
print(f"Середня довжина: {sum(len(doc.page_content) for doc in semantic_docs) / len(semantic_docs):.1f} символів")

print("\n СТВОРЕННЯ ВЕКТОРНИХ БАЗ")

# Функція для створення векторної бази
def create_vector_db(docs, collection_name):
    client = chromadb.Client(Settings(anonymized_telemetry=False))
    collection = client.create_collection(name=collection_name)
    
    texts = [doc.page_content for doc in docs]
    embs = embeddings.embed_documents(texts)
    
    collection.add(
        embeddings=embs,
        documents=texts,
        ids=[f"doc_{i}" for i in range(len(texts))]
    )
    
    return client, collection

print("\nСтворення векторних баз...")
client_no_ov, collection_no_ov = create_vector_db(fixed_no_ov_docs, "fixed_no_overlap")
print("fixed_no_overlap створено")

client_with_ov, collection_with_ov = create_vector_db(fixed_with_ov_docs, "fixed_with_overlap")
print("fixed_with_overlap створено")

client_semantic, collection_semantic = create_vector_db(semantic_docs, "semantic")
print("semantic створено")

print("\nОБЧИСЛЕННЯ CONTEXT RECALL")

def calculate_context_recall(collection, questions_and_answers, embeddings, k=3):
    """Обчислює Context Recall для колекції"""
    found_answers = 0
    total_questions = len(questions_and_answers)
    details = []
    
    for qa in questions_and_answers:
        question = qa['question']
        answer = qa['answer'].lower()
        
        # Пошук релевантних фрагментів
        query_embedding = embeddings.embed_query(question)
        results = collection.query(query_embeddings=[query_embedding], n_results=k)
        
        # Перевірка наявності відповіді
        found = False
        retrieved_docs = results['documents'][0] if results['documents'] else []
        
        for doc in retrieved_docs:
            if answer in doc.lower():
                found = True
                break
        
        if found:
            found_answers += 1
        
        details.append({
            'question': question,
            'answer': answer,
            'found': found
        })
    
    context_recall = found_answers / total_questions if total_questions > 0 else 0
    return context_recall, details

# Обчислення для кожної стратегії
strategies = {
    'fixed_no_overlap': (collection_no_ov, fixed_no_ov_docs, "150/0"),
    'fixed_with_overlap': (collection_with_ov, fixed_with_ov_docs, "150/50"),
    'semantic': (collection_semantic, semantic_docs, "95 percentile")
}

results = {}

for strategy_name, (collection, docs, params) in strategies.items():
    print(f"\n{strategy_name}:")
    print("-" * 80)
    
    cr, details = calculate_context_recall(collection, questions_and_answers, embeddings, k=3)
    
    results[strategy_name] = {
        'params': params,
        'chunks': len(docs),
        'avg_distance': sum(len(doc.page_content) for doc in docs) / len(docs),
        'context_recall': cr,
        'details': details
    }
    
    print(f"Context Recall: {cr:.2f}")
    
    for i, detail in enumerate(details, 1):
        status = "✓" if detail['found'] else "✗"
        print(f"  {status} Питання {i}: {detail['question'][:50]}...")

print("\nТАБЛИЦЯ ПОРІВНЯННЯ СТРАТЕГІЙ")

comparison_data = []
for strategy_name, res in results.items():
    comparison_data.append({
        'Strategy': strategy_name,
        'Params': res['params'],
        'Chunks': res['chunks'],
        'Avg Distance': f"{res['avg_distance']:.4f}",
        'Context Recall': f"{res['context_recall']:.1f}"
    })

df = pd.DataFrame(comparison_data)
print("\n" + df.to_string(index=False))

output_data = {
    'strategies_results': {
        k: {
            'params': v['params'],
            'chunks': v['chunks'],
            'avg_distance': v['avg_distance'],
            'context_recall': v['context_recall'],
            'details': [{
                'question': d['question'],
                'answer': d['answer'],
                'found': d['found']
            } for d in v['details']]
        }
        for k, v in results.items()
    },
    'comparison_table': comparison_data
}

with open('task2_results.json', 'w', encoding='utf-8') as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)