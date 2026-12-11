import torch
import torch.nn as nn

class TransformerTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_classes, max_len=512):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 1. Token Embeddings
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        
        # 2. Positional Embeddings (Simplified: learned positions instead of sinusoidal)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        
        # 3. Transformer Block (PyTorch handles Multi-Head Attention + FFN + Residuals + LayerNorm)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            batch_first=True, # CRUCIAL: keeps shape as (batch, seq, feature)
            dim_feedforward=embed_dim * 4
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        
        # 4. Classifier Head
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, token_ids):
        # token_ids shape: (batch_size, seq_len)

        batch_size, seq_len = token_ids.shape
        
        # YOUR TURN: Write the forward pass below!
        # Step A: Get token embeddings

        token_emb = self.token_emb(token_ids)
        
        # Step B: Create position IDs (0, 1, 2, ..., seq_len-1) and get pos embeddings
        # Hint: positions = torch.arange(seq_len, device=token_ids.device)

        positions = torch.arange(seq_len,device=token_ids.device)
        pos_emb = self.pos_emb(positions)
        
        # Step C: Add token embeddings and positional embeddings

        x = token_emb + pos_emb
        
        # Step D: Pass through the transformer encoder

        encoded = self.transformer_encoder(x)
        
        # Step E: Mean pool across the sequence length dimension (dim=1)

        pooled = encoded.mean(dim=1)
        
        # Step F: Pass through the classifier

        logits = self.classifier(pooled)
        
        return logits

model = TransformerTextClassifier(vocab_size=1000, embed_dim=64, num_heads=8, num_classes=2)
x = torch.randint(0, 1000, (4, 10))
logits = model(x)

print(logits.shape)