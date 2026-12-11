import torch
from datasets import load_dataset, ClassLabel
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import accuracy_score, classification_report
import time
import torch.nn as nn
import torch.nn.functional as F

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# (Assume dataset loading code from before is here)
# train_data, test_data, tokenizer are already defined
dataset = load_dataset(
    "csv",
    data_files={
        "train": "data/train.csv",
        "test": "data/test.csv"
    }
)

# Rename the column
# 1. Rename 'Class Index' -> 'label', shift 1-4 to 0-3, and create 'text'
dataset = dataset.rename_column("Class Index", "label")

def preprocess(example):
    return {
        "text": f"{example['Title']} - {example['Description']}",
        "label": example["label"] - 1
    }

dataset = dataset.map(preprocess, remove_columns=["Title", "Description"])

class_names = ["World", "Sports", "Business", "Sci/Tech"]
dataset = dataset.cast_column("label", ClassLabel(names=class_names))

# Take a small subset for quick experiments
train_data = dataset["train"].select(range(1000))
test_data = dataset["test"].select(range(200))

class AGNewsDataset(Dataset):
    def __init__(self,texts,labels):
        super().__init__()
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index], self.labels[index]

def collate_fn(batch):
    texts = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
    encoded['labels'] = torch.tensor(labels, dtype=torch.long)
    return encoded

train_dataset = AGNewsDataset(train_data["text"],train_data["label"])
test_dataset = AGNewsDataset(test_data["text"],test_data["label"])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)


class AGNewsDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

def collate_fn(batch):
    texts = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
    encoded['labels'] = torch.tensor(labels, dtype=torch.long)
    return encoded

train_dataset = AGNewsDataset(train_data["text"], train_data["label"])
test_dataset = AGNewsDataset(test_data["text"], test_data["label"])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)

# Load BERT
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=4).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

# Train for just 3 epochs (BERT converges much faster!)
epochs = 3
model.train()

for epoch in range(epochs):
    start_time = time.perf_counter()
    total_loss = 0
    
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    elapsed = time.perf_counter() - start_time
    print(f"Epoch {epoch + 1} | Loss: {total_loss / len(train_loader):.4f} | Time: {elapsed:.2f}s")
    
print("Saving fine-tuned model...")
model.save_pretrained("./my_finetuned_bert")
tokenizer.save_pretrained("./my_finetuned_bert")
print("Model saved to ./my_finetuned_bert")

# Evaluate
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**{k: v for k, v in batch.items() if k != 'labels'})
        preds = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch['labels'].cpu().numpy())

acc = accuracy_score(all_labels, all_preds)
report = classification_report(all_labels, all_preds, target_names=["World", "Sports", "Business", "Sci/Tech"])

print(f"\nBERT Test Accuracy: {acc:.4f}")
print(report)