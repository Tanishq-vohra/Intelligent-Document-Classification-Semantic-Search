from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load the tokenizer and model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# Test tokenization
text = "I love deep learning"
encoded = tokenizer(text, return_tensors='pt')
print("Input IDs:", encoded['input_ids'])
print("Attention mask:", encoded['attention_mask'])

# Test forward pass
with torch.no_grad():
    outputs = model(**encoded)
    logits = outputs.logits
    print("Logits shape:", logits.shape)
    print("Logits:", logits)