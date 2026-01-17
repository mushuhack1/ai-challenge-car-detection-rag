from sentence_transformers import SentenceTransformer
import faiss
import json
import numpy as np
import pickle

# Load CVE data (handling JSONL format)
cve_data = []
try:
    with open('rag_system/data/cve_data.json', 'r') as f:
        cve_data = json.load(f)
except json.JSONDecodeError:
    with open('rag_system/data/cve_data.json', 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                cve_data.append(json.loads(line))

# Load personal data (handling JSONL format)
personal_data = []
try:
    with open('rag_system/data/personal_data.json', 'r') as f:
        personal_data = json.load(f)
except json.JSONDecodeError:
    with open('rag_system/data/personal_data.json', 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                personal_data.append(json.loads(line))

# Prepare documents
documents = []
metadata = []

# CVE documents
for item in cve_data:
    doc = f"CVE ID: {item.get('cve_id', 'N/A')}\n"
    doc += f"Description: {item.get('description', 'N/A')}\n"
    doc += f"Severity: {item.get('severity', 'N/A')}"
    documents.append(doc)
    metadata.append({'type': 'cve', 'data': item})

# Personal documents
for item in personal_data:
    doc = f"Name: {item.get('name', 'N/A')}\n"
    doc += f"Age: {item.get('age', 'N/A')}\n"
    doc += f"Occupation: {item.get('occupation', 'N/A')}\n"
    doc += f"Location: {item.get('location', 'N/A')}"
    documents.append(doc)
    metadata.append({'type': 'personal', 'data': item})

print(f"Total documents: {len(documents)}")

# Create embeddings
print("Creating embeddings...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = embedder.encode(documents, show_progress_bar=True)

# Build FAISS index
print("Building FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings).astype('float32'))

# Save everything
with open('rag_system/data/documents.pkl', 'wb') as f:
    pickle.dump(documents, f)

with open('rag_system/data/metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)

faiss.write_index(index, 'rag_system/data/faiss_index.bin')

print("RAG system built successfully!")
print(f"Documents: {len(documents)}")
print(f"CVE: {sum(1 for m in metadata if m['type'] == 'cve')}")
print(f"Personal: {sum(1 for m in metadata if m['type'] == 'personal')}")