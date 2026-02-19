
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
import os

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
DATA_PATH = "intraday_dynamics.csv"
MODEL_SAVE_PATH = "models/id_dynamics_lstm.pt"
SEQ_LENGTH = 96  # 24 hours of history
HIDDEN_SIZE = 64
NUM_LAYERS = 2
BATCH_SIZE = 32
EPOCHS = 20
LR = 0.001

# ---------------------------------------------------------------------------
# MODEL DEFINITION
# ---------------------------------------------------------------------------
class DynamicsLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=64, num_layers=2):
        super(DynamicsLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)  # Predict next price
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
class PriceDynamicsDataset(Dataset):
    def __init__(self, data, seq_length=96):
        self.data = torch.from_numpy(data).float()
        self.seq_length = seq_length
        
    def __len__(self):
        return len(self.data) - self.seq_length
    
    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_length]
        y = self.data[idx + self.seq_length, 0] # Next price (column 0)
        return x, y

def train_model():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # Select features: Price, Velocity, Acceleration
    # Identifying column names
    p_col = 'price_id' if 'price_id' in df.columns else 'price'
    features = df[[p_col, 'velocity', 'acceleration']].values
    
    # Scale
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    
    # Split
    train_size = int(len(scaled_features) * 0.8)
    train_data = scaled_features[:train_size]
    test_data = scaled_features[train_size:]
    
    train_ds = PriceDynamicsDataset(train_data, SEQ_LENGTH)
    test_ds = PriceDynamicsDataset(test_data, SEQ_LENGTH)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DynamicsLSTM().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    
    print(f"Starting training on {device}...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x).squeeze()
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {train_loss/len(train_loader):.6f}")
        
    # Save
    if not os.path.exists('models'): os.makedirs('models')
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'config': {
            'input_size': 3,
            'hidden_size': HIDDEN_SIZE,
            'num_layers': NUM_LAYERS,
            'seq_length': SEQ_LENGTH
        }
    }, MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_model()
