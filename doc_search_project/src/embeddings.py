import torch
import torch.nn as nn

token_ids = torch.tensor([
    [3, 4, 1, 0],
    [1, 5, 2, 0],
    [3, 4, 2, 1]
])

embedding_layer = nn.Embedding(num_embeddings=6, embedding_dim=8)

outputlayer = embedding_layer(token_ids)

print("Output of the tensor",outputlayer,"\nshape of output",outputlayer.shape)

