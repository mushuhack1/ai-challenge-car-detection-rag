from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np

class RAGSystem:
    def __init__(self):
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = faiss.read_index('rag_system/data/faiss_index.bin')
        
        with open('rag_system/data/documents.pkl', 'rb') as f:
            self.documents = pickle.load(f)
        
        with open('rag_system/data/metadata.pkl', 'rb') as f:
            self.metadata = pickle.load(f)
    
    def retrieve(self, query, k=3):
        # Encode query
        query_embedding = self.embedder.encode([query])
        
        # Search
        distances, indices = self.index.search(
            np.array(query_embedding).astype('float32'), k
        )
        
        # Get results
        results = []
        for idx in indices[0]:
            results.append({
                'document': self.documents[idx],
                'metadata': self.metadata[idx]
            })
        
        return results

# Test
if __name__ == '__main__':
    rag = RAGSystem()
    
    # Test CVE query
    print("Testing CVE query:")
    results = rag.retrieve("SQL injection vulnerability")
    for i, r in enumerate(results):
        print(f"\nResult {i+1}:")
        print(r['document'][:200])
    
    # Test personal query
    print("\n\nTesting personal query:")
    results = rag.retrieve("software engineer in California")
    for i, r in enumerate(results):
        print(f"\nResult {i+1}:")
        print(r['document'][:200])