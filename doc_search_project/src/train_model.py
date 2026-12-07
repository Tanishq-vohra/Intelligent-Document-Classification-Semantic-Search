import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

   # 5 sentences, represented as lists of token IDs (uneven lengths!)
raw_texts = [
       [1, 5, 8, 2],             # Length 4
       [3, 4, 1, 9, 2, 7],       # Length 6
       [2, 8],                   # Length 2
       [1, 1, 1, 1, 1],          # Length 5
       [9, 8, 7, 6, 5, 4, 3]     # Length 7
   ]
   # 5 corresponding labels (0 or 1)
labels = [0, 1, 0, 1, 1]

class TextClassificationDataset(Dataset):
    def __init__(self, raw_texts, labels):
        super().__init__()
        self.raw_texts = raw_texts
        self.labels = labels

    def __len__(self):
        return len(self.raw_texts)

    def __getitem__(self, idx):
        text = self.raw_texts[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return text, label

dataset = TextClassificationDataset(raw_texts, labels)

def pad_collate(batch):
    texts = []
    labels = []

    for item in batch:
        text_part = item[0]
        label_part = item[1]

        texts.append(text_part)
        labels.append(label_part)

    max_len = max(len(text) for text in texts)

    padded_texts = []
    for text in texts:
        num_zeros_to_add = max_len - len(text)
        padded = text + [0]*num_zeros_to_add
        padded_texts.append(padded)

    padded_texts_tensor = torch.tensor(padded_texts, dtype=torch.long)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    return padded_texts_tensor, labels_tensor

dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=pad_collate)

# class DeepTextClassifier(nn.Module):
#     def __init__(self, vocab_size, embed_dim, num_classes):
#         super().__init__()
#         self.embeddingLayer = nn.Embedding(num_embeddings=vocab_size,embedding_dim=embed_dim)
#         self.hiddenLayer = nn.Linear(in_features=embed_dim,out_features=32)
#         self.linearLayer = nn.Linear(in_features=32,out_features=num_classes)

#     def forward(self, token_ids):
#             # 1. Embedding
#             embedded_text = self.embeddingLayer(token_ids)
#             # 2. Mean Pooling across sequence dimension (dim=1)
#             pooled_text = torch.mean(embedded_text, dim=1)
#             # 3. Hidden Linear Layer
#             pass1 = self.hiddenLayer(pooled_text)
#             # 4. ReLU Activation
#             relu_func = F.relu(pass1)
#             # 5. Output Linear Layer (Logits)
#             pass2 = self.linearLayer(relu_func)
#             return pass2

class DeepTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.dropout = nn.Dropout(p=0.5)
        self.embeddingLayer = nn.Embedding(num_embeddings=vocab_size,embedding_dim=embed_dim)
        self.hiddenLayer = nn.Linear(in_features=embed_dim,out_features=32)
        self.linearLayer = nn.Linear(in_features=32,out_features=num_classes)

    def forward(self, token_ids):
            # 1. Embedding
            embedded_text = self.embeddingLayer(token_ids)
            # 2. Mean Pooling across sequence dimension (dim=1)
            pooled_text = torch.mean(embedded_text, dim=1)
            # 3. Hidden Linear Layer
            pass1 = self.hiddenLayer(pooled_text)
            # 4. ReLU Activation
            relu_func = F.relu(pass1)
            #new step adding dropout
            dropped_func = self.dropout(relu_func)
            # 5. Output Linear Layer (Logits)
            pass2 = self.linearLayer(dropped_func)
            return pass2

criterion = nn.CrossEntropyLoss()

model = DeepTextClassifier(vocab_size=10, embed_dim=16, num_classes=2)

optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

epochs = 20

model.train()

for epoch in range(epochs):
       total_loss = 0
       
       for batch_texts, batch_labels in dataloader:
           
           # 1. Zero gradients
           optimizer.zero_grad()
           
           # 2. Forward pass (get logits)
           outputs = model(batch_texts)
           
           # 3. Calculate loss
           loss = criterion(outputs,batch_labels)
           
           # 4. Backward pass
           loss.backward()

           # 5. Optimizer step
           optimizer.step()
           
           total_loss += loss.item()
           
       # Print average loss for the epoch
       avg_loss = total_loss / len(dataloader)
       print(f"Epoch {epoch+1:02d} | Average Loss: {avg_loss:.4f}")