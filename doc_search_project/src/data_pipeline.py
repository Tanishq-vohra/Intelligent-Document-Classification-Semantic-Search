import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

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

for batch_idx, (batch_texts, batch_labels) in enumerate(dataloader):
    print(f"--- Batch {batch_idx + 1} ---")
    print(f"Texts Tensor:\n{batch_texts}")
    print(f"Texts Shape:  {batch_texts.shape}")
    print(f"Labels Tensor: {batch_labels}")
    print(f"Labels Shape: {batch_labels.shape}\n")