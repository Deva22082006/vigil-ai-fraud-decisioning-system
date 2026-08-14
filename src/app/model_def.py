import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.fc1(x)))
        out = self.dropout(out)
        out = self.bn2(self.fc2(out))
        out = out + identity
        return F.relu(out)


class FraudMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, n_residual_blocks=3, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout) for _ in range(n_residual_blocks)]
        )
        self.embedding_dim = hidden_dim
        self.classifier_head = nn.Linear(hidden_dim, 1)

    def forward(self, x, return_embedding=False):
        x = self.input_proj(x)
        for block in self.res_blocks:
            x = block(x)
        embedding = x
        logit = self.classifier_head(x).squeeze(-1)
        if return_embedding:
            return logit, embedding
        return logit