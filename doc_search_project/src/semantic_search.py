from sentence_transformers import SentenceTransformer, util
import torch

print("Loading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

documents = [
    "The company reported a 20% increase in quarterly revenue.",
    "Female students can apply for the new STEM scholarship program.",
    "The local basketball team won the championship game last night.",
    "New grants are available to support education for women in technology."
]

print("Encoding documents...")
doc_embeddings = model.encode(documents, convert_to_tensor=True)
print(f"Document embeddings shape: {doc_embeddings.shape}")

# 4. The User's Query
query = "Are there funding opportunities for girls in tech?"

# 5. Encode the query
query_embedding = model.encode(query, convert_to_tensor=True)

# 6. YOUR TURN: Calculate Cosine Similarity
# Use the `util.cos_sim` function from sentence_transformers
# It takes (query_embedding, doc_embeddings) and returns a tensor of similarity scores.

similarities = util.cos_sim(query_embedding, doc_embeddings)  # shape: torch.Size([1, 4])
best_match_idx = torch.argmax(similarities, dim=1).item()


print(f"Query: {query}")
print(f"Best match: {documents[best_match_idx]}")
print(f"Similarity score: {similarities[0][best_match_idx].item():.4f}")