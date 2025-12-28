import torch
import torch.nn as nn

class SpacingModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, dropout=0.3):
        super(SpacingModel, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Bidirectional LSTM
        # batch_first=True -> (batch, seq_len, features)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        
        self.dropout = nn.Dropout(dropout)
        
        # Output layer: hidden_dim * 2 (because bidirectional) -> 1 (binary classification)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        
        # LSTM output: (batch_size, seq_len, hidden_dim * 2)
        states, _ = self.lstm(embedded)
        
        states = self.dropout(states)
        
        # Fully connected
        output = self.fc(states) # (batch_size, seq_len, 1)
        
        output = self.sigmoid(output)
        
        # Squeeze the last dimension: (batch_size, seq_len)
        return output.squeeze(-1)
