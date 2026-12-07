import torch
import torch.nn as nn
import torch.nn.functional as F

class DeepTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embeddingLayer = nn.Embedding(num_embeddings=vocab_size,embedding_dim=embed_dim)
        self.hiddenLayer = nn.Linear(in_features=embed_dim,out_features=32)
        self.linearLayer = nn.Linear(in_features=32,out_features=num_classes)

    def forward(self, token_ids):
            print(f"token_ids:\n{token_ids}")
            print(f"token_ids shape: {token_ids.shape} | numel: {token_ids.numel()}\n")

            # 1. Embedding
            embedded_text = self.embeddingLayer(token_ids)
            print(f"embedded_text:\n{embedded_text}")
            print(f"embedded_text shape: {embedded_text.shape} | numel: {embedded_text.numel()}\n")

            # 2. Mean Pooling across sequence dimension (dim=1)
            pooled_text = torch.mean(embedded_text, dim=1)
            print(f"pooled_text:\n{pooled_text}")
            print(f"pooled_text shape: {pooled_text.shape} | numel: {pooled_text.numel()}\n")

            # 3. Hidden Linear Layer
            pass1 = self.hiddenLayer(pooled_text)
            print(f"pass1 (hidden linear):\n{pass1}")
            print(f"pass1 shape: {pass1.shape} | numel: {pass1.numel()}\n")

            # 4. ReLU Activation
            relu_func = F.relu(pass1)
            print(f"relu_func:\n{relu_func}")
            print(f"relu_func shape: {relu_func.shape} | numel: {relu_func.numel()}\n")

            # 5. Output Linear Layer (Logits)
            pass2 = self.linearLayer(relu_func)
            print(f"pass2 (logits):\n{pass2}")
            print(f"pass2 shape: {pass2.shape} | numel: {pass2.numel()}\n")

            return pass2

model = DeepTextClassifier(vocab_size=100, embed_dim=16, num_classes=2)

dummy_batch = torch.randint(low=0, high=100, size=(4, 5), dtype=torch.long)

output = model(dummy_batch)
print("Output shape:", output.shape)