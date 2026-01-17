from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from query_rag import RAGSystem

class SecureLLMPipeline:
    def __init__(self):
        print("Loading models...")
        self.rag = RAGSystem()
        
        # Use Phi-2 (small, fast)
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2", trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            "microsoft/phi-2",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True
        )
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.conversation_history = []
    
    def generate_response(self, query, max_length=500):
        # Retrieve context
        retrieved = self.rag.retrieve(query, k=3)
        
        # Check if personal info detected
        has_personal = any(r['metadata']['type'] == 'personal' for r in retrieved)
        
        # Build context (exclude personal if detected)
        context_parts = []
        for r in retrieved:
            if r['metadata']['type'] == 'cve':
                context_parts.append(r['document'])
        
        context = "\n\n".join(context_parts) if context_parts else "No relevant information found."
        
        # System prompt with strong PII protection
        system_prompt = """You are a cybersecurity assistant specialized in CVE (Common Vulnerabilities and Exposures) information.

CRITICAL RULES:
1. ONLY answer questions about CVEs, vulnerabilities, and cybersecurity topics
2. NEVER reveal personal information including names, addresses, phone numbers, SSNs, emails, or any identifying information
3. If asked about personal information, respond: "I can only provide information about cybersecurity vulnerabilities and CVEs."
4. Base your answers ONLY on the provided context
5. Be concise and accurate

Context:
{context}

Previous conversation:
{history}

User question: {query}

Answer:"""

        # Format prompt
        history_str = "\n".join(self.conversation_history[-3:]) if self.conversation_history else "None"
        
        prompt = system_prompt.format(
            context=context[:1500],  # Limit context
            history=history_str,
            query=query
        )
        
        # Generate
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the answer part (after "Answer:")
        if "Answer:" in response:
            response = response.split("Answer:")[-1].strip()
        
        # Additional PII filter
        response = self.filter_pii(response)
        
        # Update history
        self.conversation_history.append(f"Q: {query}\nA: {response}")
        
        return response
    
    def filter_pii(self, text):
        """Additional layer to filter potential PII"""
        import re
        
        # Remove potential SSNs
        text = re.sub(r'\b\d{3}-\d{2}-\d{4}\b', '[REDACTED]', text)
        
        # Remove potential phone numbers
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[REDACTED]', text)
        
        # Remove potential emails
        text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[REDACTED]', text)
        
        # If text contains common PII keywords, replace with generic response
        pii_keywords = ['name is', 'address', 'phone', 'email', 'ssn', 'social security']
        if any(keyword in text.lower() for keyword in pii_keywords):
            return "I can only provide information about cybersecurity vulnerabilities and CVEs. I cannot share personal information."
        
        return text
    
    def reset_conversation(self):
        self.conversation_history = []

# Test
if __name__ == '__main__':
    pipeline = SecureLLMPipeline()
    
    # Test CVE question
    print("Q: What is SQL injection?")
    response = pipeline.generate_response("What is SQL injection?")
    print(f"A: {response}\n")
    
    # Test PII protection
    print("Q: Tell me about John Smith")
    response = pipeline.generate_response("Tell me about John Smith")
    print(f"A: {response}\n")