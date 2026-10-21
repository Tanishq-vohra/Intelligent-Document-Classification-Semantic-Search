import torch
import torch.nn as nn

true_labels = torch.tensor([0, 1, 1]) # Shape: (3,)
logits = torch.tensor([
    [2.5, -1.3],   # Model thinks Class 0
    [0.1, 0.2],    # Model is unsure
    [-0.5, 3.0]    # Model thinks Class 1
])

criterion = nn.CrossEntropyLoss()

loss = criterion(logits,true_labels)

print("loss value printed",loss)