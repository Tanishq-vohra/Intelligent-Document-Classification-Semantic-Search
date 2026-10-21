import torch
import torch.nn as nn

token_ids = torch.tensor([
    [3, 4, 1, 0],
    [1, 5, 2, 0],
    [3, 4, 2, 1]
])
embedding_layer = nn.Embedding(num_embeddings=6, embedding_dim=8)
embedded_text = embedding_layer(token_ids)

pooled_text= torch.mean(embedded_text,dim=1)

print("the pooled text and the shape of the pooled text",pooled_text,pooled_text.shape)

y = torch.tensor([])

classifier = nn.Linear(in_features=8, out_features=2)

output = classifier(pooled_text)

print("Shape of final output:", output.shape)

criterion = nn.MSELoss()