import torch
from datasets import load_dataset, ClassLabel
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer
from sklearn.metrics import accuracy_score, classification_report
import time
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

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

def evaluate_model(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**{k: v for k, v in batch.items() if k != 'labels'})
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch['labels'].cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=["World", "Sports", "Business", "Sci/Tech"])
    return acc, report

class DeepTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes):
        super().__init__()
        self.embeddingLayer = nn.Embedding(num_embeddings=vocab_size,embedding_dim=embed_dim)
        self.hiddenLayer = nn.Linear(in_features=embed_dim,out_features=32)
        self.linearLayer = nn.Linear(in_features=32,out_features=num_classes)

    def forward(self, input_ids, **kwargs):
        embedded_text = self.embeddingLayer(input_ids)
        pooled_text = torch.mean(embedded_text, dim=1)
        pass1 = self.hiddenLayer(pooled_text)
        relu_func = F.relu(pass1)
        logits = self.linearLayer(relu_func)
        return logits

model = DeepTextClassifier(vocab_size=tokenizer.vocab_size, embed_dim=16, num_classes=4).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
epochs = 10

for epoch in range(epochs):
    start_time = time.perf_counter()
    model.train()
    total_loss = 0.0

    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}

        # 1. Zero gradients
        optimizer.zero_grad()

        # 2. Forward pass (pass inputs without 'labels')
        logits = model(input_ids=batch["input_ids"])

        # 3. Compute CrossEntropyLoss explicitly
        loss = criterion(logits, batch["labels"])

        # 4. Backward pass
        loss.backward()

        # 5. Optimizer step
        optimizer.step()
        total_loss += loss.item()

    elapsed = time.perf_counter() - start_time
    print(f"Epoch {epoch + 1} | Average Loss: {total_loss / len(train_loader):.4f} | Time: {elapsed:.2f}s")

acc, report = evaluate_model(model, test_loader, device)
print(f"\nTest Accuracy: {acc:.4f}")
print(report)

model.eval()
sample_texts = [
    "The stock market crashed today",
    "The Lakers won the championship",
    "Apple released a new iPhone"
]

with torch.no_grad():
    for text in sample_texts:
        encoded = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        logits = model(**encoded)
        pred = torch.argmax(logits, dim=1).item()
        probs = F.softmax(logits, dim=1)[0]
        print(f"\nText: {text}")
        print(f"Predicted class: {pred} ({class_names[pred]})")
        print(f"Probabilities: {probs.cpu().numpy()}")