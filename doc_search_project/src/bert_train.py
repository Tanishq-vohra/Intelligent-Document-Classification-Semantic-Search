import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification

# 1. Mock Data
raw_texts = [
    "I love this product",
    "This is absolutely terrible",
    "Great quality and fast shipping",
    "Worst experience ever",
    "Highly recommend to everyone"
]
labels = [1, 0, 1, 0, 1] # 1 = Positive, 0 = Negative

# 2. Load Tokenizer and Model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# 3. The NEW Collate Function
def bert_collate_fn(batch):
    # batch is a list of tuples: [("text1", label1), ("text2", label2), ...]
    texts = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    # Tokenize the whole batch at once! 
    # padding=True pads to the longest sequence in the batch (efficient!)
    # truncation=True ensures we don't exceed BERT's 512 limit
    # return_tensors='pt' gives us PyTorch tensors directly
    encoded = tokenizer(
        texts, 
        padding=True, 
        truncation=True, 
        return_tensors='pt'
    )
    
    # Add the labels to the dictionary
    encoded['labels'] = torch.tensor(labels, dtype=torch.long)
    
    return encoded

class SimpleTextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

dataset = SimpleTextDataset(raw_texts, labels)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=bert_collate_fn)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5) # 2e-5 is standard for BERT fine-tuning
epochs = 3

model.train() # Crucial for Dropout!

for epoch in range(epochs):
    total_loss = 0
    
    for batch in dataloader:
        # 1. Zero gradients
        optimizer.zero_grad()
        # 2. Forward pass (pass the whole batch dictionary using **)
        # Hint: outputs = model(**batch)
        outputs = model(**batch)
        # 3. Get the loss (Hint: it's inside the outputs object!)
        loss = outputs.loss
        # 4. Backward pass
        loss.backward()
        # 5. Optimizer step
        optimizer.step()
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1} | Average Loss: {total_loss / len(dataloader):.4f}")