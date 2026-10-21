import torch
import torch.nn as nn
import torch.nn.functional as F

logits = torch.tensor([
    [2.5, -1.3],   # Sentence 1: strongly favors class 0
    [0.1, 0.2],    # Sentence 2: almost equal
    [-0.5, 3.0]    # Sentence 3: strongly favors class 1
])

relu_func = F.relu(logits)

print("Result of relu",relu_func)

softmax_func = torch.softmax(logits,dim=1)

print("Result of softmax",softmax_func)