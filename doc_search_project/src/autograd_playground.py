import torch

# 1. Create tensors
x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)

# 2. Build the computational graph
y = w * x
loss = y ** 2

print("Before backward:")
print("w.grad is:", w.grad)

# 3. Calculate gradients
loss.backward()

print("\nAfter backward:")
print("w.grad is:", w.grad)

loss.backward()
print("\nAfter SECOND backward:")
print("w.grad is:", w.grad)