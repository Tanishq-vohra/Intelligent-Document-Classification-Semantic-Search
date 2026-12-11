import torch
import torch.nn as nn

class LSTMTextClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=100, embedding_dim=16)
        self.lstm = nn.LSTM(input_size=16, hidden_size=32, num_layers=1, batch_first=True)
        self.fc = nn.Linear(in_features=32, out_features=2)

    def forward(self, token_ids):
        embedded_text = self.embedding(token_ids)
        lstm_output, (h_n, c_n) = self.lstm(embedded_text)
        final_hidden_state = h_n[-1]
        pass1 = self.fc(final_hidden_state)

        return pass1

model = LSTMTextClassifier()
dummy_batch = torch.randint(0, 100, (4, 10))
logits = model(dummy_batch)

print(logits.shape)