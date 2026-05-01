import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pickle
from scipy.stats import pearsonr
import pandas as pd
from collections import defaultdict

class TextAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(TextAttention, self).__init__()
        self.attention_layer = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_outputs):
        attention_scores = self.attention_layer(lstm_outputs)
        attention_weights = torch.softmax(attention_scores, dim=1)
        context_vector = torch.sum(attention_weights * lstm_outputs, dim=1)
        return context_vector, attention_weights

class TextExecutionModel(nn.Module):
    def __init__(self, input_dim=300, hidden_dim=128):
        super(TextExecutionModel, self).__init__()
        self.bilstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.attention = TextAttention(hidden_dim * 2)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, return_attention=False):
        lstm_out, _ = self.bilstm(x)
        context, attn = self.attention(lstm_out)
        out = self.fc1(context)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        if return_attention:
            return out, attn
        return out

def prepare_synchronized_data(data, df_annotations, split_name):
    anno_dict = defaultdict(list)
    for idx, row in df_annotations.iterrows():
        anno_dict[row['video_id']].append({
            'start_time': float(row['start_time']),
            'final_expected': float(row['final_expected'])
        })

    aligned_text = []
    aligned_y = []

    pkl_ids = data[split_name]['id']
    pkl_text = data[split_name]['text']

    for i in range(len(pkl_ids)):
        v_id = pkl_ids[i][0]
        s_time = float(pkl_ids[i][1])
        
        if v_id in anno_dict:
            closest_label = None
            min_diff = 2.5 
            for anno in anno_dict[v_id]:
                diff = abs(anno['start_time'] - s_time)
                if diff < min_diff:
                    min_diff = diff
                    closest_label = anno['final_expected']
            
            if closest_label is not None:
                aligned_text.append(pkl_text[i])
                aligned_y.append(closest_label)
                
    aligned_text = np.array(aligned_text)
    aligned_y = np.array(aligned_y, dtype=np.float32)

    X_tensor = torch.tensor(aligned_text, dtype=torch.float32)
    X_tensor = torch.nan_to_num(X_tensor, nan=0.0)
    y_tensor = torch.tensor(aligned_y.reshape(-1, 1), dtype=torch.float32)
    y_tensor = torch.nan_to_num(y_tensor, nan=0.0)
    
    return X_tensor, y_tensor

if __name__ == "__main__":
    file_path = '/Users/manansingla/Desktop/MLPR/cmu_mosei_data/mosei_senti_data.pkl'
    annotations_path = '/Users/manansingla/Desktop/MLPR/mosei_llm_annotations.csv'
    
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
        
    df_annotations = pd.read_csv(annotations_path)
    df_annotations = df_annotations[df_annotations['text'] != '[EMPTY]']
    df_annotations = df_annotations.dropna(subset=['final_expected'])
        
    X_tensor, y_tensor = prepare_synchronized_data(data, df_annotations, 'train')
    
    train_size = int(0.8 * len(X_tensor))
    X_train, y_train = X_tensor[:train_size], y_tensor[:train_size]
    X_val, y_val = X_tensor[train_size:], y_tensor[train_size:]
    
    batch_size = 128
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    
    model = TextExecutionModel().to(device)
    criterion = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 20
    best_val_mae = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                val_loss += loss.item()
                
                all_preds.extend(predictions.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())
                
        all_preds = np.array(all_preds).flatten()
        all_targets = np.array(all_targets).flatten()
        
        val_mae = np.mean(np.abs(all_preds - all_targets))
        val_pearson, _ = pearsonr(all_preds, all_targets)
        
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), 'best_text_model.pth')
