"""
Deep Learning Model Architectures for VoxMetric AI (3-Class Sentiment Classification):
1. Custom Gated Recurrent Unit (GRU Baseline - Trained from Scratch)
2. Attention-Augmented Bidirectional LSTM (Attention-BiLSTM Champion)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUNetwork(nn.Module):
    """
    Unidirectional Gated Recurrent Unit (GRU) for 3-class sentiment classification.
    Features: Word Embedding -> GRU Core -> Temporal Max+Mean Pooling -> Dense Head.
    """
    def __init__(self, vocab_size, embedding_dim=100, hidden_dim=128, num_classes=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.gru(emb)
        pooled = torch.mean(out, dim=1)
        feat = self.dropout(pooled)
        feat = F.relu(self.fc1(feat))
        return self.fc2(feat)


class AttentionBiLSTM(nn.Module):
    """
    Attention-Augmented Bidirectional LSTM for 3-class sentiment classification.
    Features: Word Embedding -> 2-Layer BiLSTM -> Bahdanau-style Soft Attention -> BatchNorm -> Dense Head.
    """
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, num_classes=3, dropout=0.35):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.att_proj = nn.Linear(hidden_dim * 2, 64)
        self.att_score = nn.Linear(64, 1, bias=False)
        self.bn = nn.BatchNorm1d(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        att_hidden = torch.tanh(self.att_proj(out))
        att_weights = F.softmax(self.att_score(att_hidden), dim=1)
        context = torch.sum(out * att_weights, dim=1)
        normed = self.bn(context)
        feat = self.dropout(normed)
        feat = F.relu(self.fc1(feat))
        feat = self.dropout(feat)
        return self.fc2(feat)


if __name__ == "__main__":
    dummy = torch.randint(0, 1000, (4, 64), dtype=torch.long)
    print("GRUNetwork:", GRUNetwork(1000)(dummy).shape)
    print("AttentionBiLSTM:", AttentionBiLSTM(1000)(dummy).shape)
