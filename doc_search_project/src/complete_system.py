from sentence_transformers import SentenceTransformer, util
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import torch.nn.functional as F

print("Loading models...")

# 1. Semantic search model
search_model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Classification model (BERT fine-tuned on AG News)
# tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
# classifier = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=4)
classifier = BertForSequenceClassification.from_pretrained("./my_finetuned_bert")
tokenizer = BertTokenizer.from_pretrained("./my_finetuned_bert")
classifier.eval()  # Set to evaluation mode

class_names = ["World", "Sports", "Business", "Sci/Tech"]

# Our document corpus (in a real system, this would be thousands of documents)
documents = [
    "The company reported a 20% increase in quarterly revenue.",
    "Female students can apply for the new STEM scholarship program.",
    "The local basketball team won the championship game last night.",
    "New grants are available to support education for women in technology.",
    "Apple released a new iPhone with advanced AI features.",
    "The stock market experienced significant volatility today.",
    "Research shows that coding bootcamps help women transition into tech careers.",
    "The football match ended in a dramatic penalty shootout."
]

# Pre-compute document embeddings (do this once, store in a database)
print("Encoding documents...")
doc_embeddings = search_model.encode(documents, convert_to_tensor=True)


def search_and_classify(query, top_k=3):
    # 1. Semantic search
    query_embedding = search_model.encode(query, convert_to_tensor=True)
    similarities = util.cos_sim(query_embedding, doc_embeddings)[0]
    
    # Get top-K most similar documents
    top_k_indices = torch.topk(similarities, k=top_k).indices
    
    results = []
    
    # 2. Classify each retrieved document
    for idx in top_k_indices:
        doc_text = documents[idx]
        similarity_score = similarities[idx].item()
        
        # Tokenize and classify
        inputs = tokenizer(doc_text, return_tensors='pt', padding=True, truncation=True, max_length=128)
        
        with torch.no_grad():
            outputs = classifier(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=1)[0]
            predicted_class = torch.argmax(probs).item()
            confidence = probs[predicted_class].item()
        
        results.append({
            'text': doc_text,
            'similarity': similarity_score,
            'category': class_names[predicted_class],
            'confidence': confidence
        })
    
    return results

# Test queries
queries = [
    "What programs support women's education?",
    "Tell me about sports results",
    "What's happening in the tech industry?"
]

for query in queries:
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"{'='*60}")
    
    results = search_and_classify(query, top_k=3)
    
    for i, result in enumerate(results, 1):
        print(f"\n{i}. [{result['category']}] (confidence: {result['confidence']:.2%})")
        print(f"   Similarity: {result['similarity']:.4f}")
        print(f"   Text: {result['text']}")

