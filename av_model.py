import torch
import torch.nn as nn
import numpy as np

class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(TemporalAttention, self).__init__()
        self.attention_layer = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_outputs):
        attention_scores = self.attention_layer(lstm_outputs)
        # Apply temperature scaling to prevent saturation
        attention_weights = torch.softmax(attention_scores / 2.0, dim=1)
        context_vector = torch.sum(attention_weights * lstm_outputs, dim=1)
        return context_vector, attention_weights

class AVExecutionModel(nn.Module):
    def __init__(self, input_dim=109, hidden_dim=128):
        super(AVExecutionModel, self).__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim, 
            hidden_size=hidden_dim, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )
        self.attention = TemporalAttention(hidden_dim * 2)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, return_attention=False):
        lstm_out, _ = self.bilstm(x)
        context, attn_weights = self.attention(lstm_out)
        
        out = self.fc1(context)
        out = self.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        I_expressed = self.sigmoid(out)
        
        if return_attention:
            return I_expressed, attn_weights
        return I_expressed
