import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1))
    scaled_scores = scores / math.sqrt(d_k)
    attention_weights = F.softmax(scaled_scores, dim=-1)
    output = torch.matmul(attention_weights, V)


    return output, attention_weights

Q = torch.randn(2, 4, 8)  # Query
K = torch.randn(2, 4, 8)  # Key
V = torch.randn(2, 4, 8)  # Value

output, attention_weights = scaled_dot_product_attention(Q, K, V)

print("Output shape:", output.shape)
print("Attention weights shape:", attention_weights.shape)
print("\nAttention weights for first batch, first query:")
print(attention_weights[0, 0])
print("Sum of attention weights:", attention_weights[0, 0].sum().item())