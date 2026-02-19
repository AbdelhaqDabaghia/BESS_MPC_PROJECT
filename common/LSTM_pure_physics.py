#!/usr/bin/env python3
"""
LSTM Pure Physics Experiment: Price & Acceleration Only
Window: 5 Days (480 timesteps)
Goal: Learn battery behavior from pure price momentum.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Device: {DEVICE}")

BASE_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT"
PRICE_CSV = os.path.join(BASE_DIR, r"common\prices_physics_features.csv")
ACTION_CSV = os.path.join(BASE_DIR, r"common\battery_schedule_detailed.csv")

# Experiment Params
SEQUENCE_LENGTH = 480      # 5 Days (96 * 5)
FORECAST_HORIZON = 96      # 24 Hours
LSTM_HIDDEN_SIZE = 32      # Light
LSTM_NUM_LAYERS = 1
DROPOUT = 0.5

# Training
BATCH_SIZE = 32            # Smaller batch due to 5x sequence length
EPOCHS = 50
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 1e-3
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15

# Class Weights (MILP Imitation)
CLASS_WEIGHTS = torch.tensor([0.05, 1.0, 1.0]) # Idle, Charge, Discharge

# Output
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class PurePhysicsDataset(Dataset):
    def __init__(self, df, sequence_length=480, forecast_horizon=96, scaler=None, y_price_scaler=None):
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        
        # 1. Select Only Pure Physics Features
        features_list = []
        features_list.append(df['price'].values.reshape(-1, 1))
        features_list.append(df['acceleration'].fillna(0).values.reshape(-1, 1))
        
        self.features_raw = np.concatenate(features_list, axis=1)
        self.targets_price_raw = df['price'].values
        self.targets_action_raw = df['signal'].values.astype(int)
        
        # 2. Normalize
        if scaler is None:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(self.features_raw)
        else:
            self.scaler = scaler
            self.features = self.scaler.transform(self.features_raw)
            
        if y_price_scaler is None:
            self.y_price_scaler = StandardScaler()
            self.targets_price = self.y_price_scaler.fit_transform(self.targets_price_raw.reshape(-1,1)).flatten()
        else:
            self.y_price_scaler = y_price_scaler
            self.targets_price = self.y_price_scaler.transform(self.targets_price_raw.reshape(-1,1)).flatten()
            
        self.targets_action = self.targets_action_raw
        
        # 3. Create Sequences
        self.X, self.y_p, self.y_a = self._create_sequences()
        
    def _create_sequences(self):
        X, yp, ya = [], [], []
        total_len = self.sequence_length + self.forecast_horizon
        for i in range(len(self.features) - total_len + 1):
            X.append(self.features[i : i + self.sequence_length])
            yp.append(self.targets_price[i + self.sequence_length : i + total_len])
            ya.append(self.targets_action[i + self.sequence_length : i + total_len])
        return np.array(X), np.array(yp), np.array(ya)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        return torch.FloatTensor(self.X[idx]), torch.FloatTensor(self.y_p[idx]), torch.LongTensor(self.y_a[idx])

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMPurePhysics(nn.Module):
    def __init__(self, input_size, hidden_size, forecast_horizon):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_size)
        
        self.fc_mu = nn.Linear(hidden_size, forecast_horizon)
        self.fc_sigma = nn.Linear(hidden_size, forecast_horizon)
        self.fc_nu = nn.Linear(hidden_size, 1)
        self.fc_action = nn.Linear(hidden_size, forecast_horizon * 3)
        self.softplus = nn.Softplus()

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        last_hidden = self.bn(h_n[-1])
        
        mu = self.fc_mu(last_hidden)
        sigma = self.softplus(self.fc_sigma(last_hidden)) + 0.1
        nu = self.softplus(self.fc_nu(last_hidden)) + 2.0
        nu = nu.repeat(1, self.forecast_horizon)
        
        action_logits = self.fc_action(last_hidden).view(-1, self.forecast_horizon, 3)
        return mu, sigma, nu, action_logits

# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def student_t_nll(mu, sigma, nu, target):
    half_nu = nu / 2.0
    log_gamma = torch.lgamma((nu + 1)/2) - torch.lgamma(half_nu)
    log_scale = -0.5 * torch.log(nu * np.pi * sigma**2)
    dist = - (nu + 1)/2 * torch.log(1 + (target - mu)**2 / (nu * sigma**2))
    return -(log_gamma + log_scale + dist).mean()

def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # 1. Data
    df_p = pd.read_csv(PRICE_CSV)
    df_a = pd.read_csv(ACTION_CSV)
    df_a['signal'] = df_a['action'].map({'idle': 0, 'charge': 1, 'discharge': 2}).fillna(0).astype(int)
    df = pd.merge(df_p, df_a[['datetime', 'signal']], on='datetime', how='inner').sort_values('datetime')
    
    n = len(df)
    train_df = df.iloc[:int(n*TRAIN_RATIO)]
    val_df = df.iloc[int(n*TRAIN_RATIO):int(n*(TRAIN_RATIO+VAL_RATIO))]
    
    train_ds = PurePhysicsDataset(train_df)
    val_ds = PurePhysicsDataset(val_df, scaler=train_ds.scaler, y_price_scaler=train_ds.y_price_scaler)
    
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, drop_last=False)
    
    # 2. Model
    model = LSTMPurePhysics(2, LSTM_HIDDEN_SIZE, FORECAST_HORIZON).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    print(f"\n🚀 Training Pure Physics LSTM (5-Day Window)")
    print(f"   Inputs: Price, Acceleration | Sequence: {SEQUENCE_LENGTH}\n")
    
    best_val_loss = float('inf')
    weights = CLASS_WEIGHTS.to(DEVICE)
    patience, counter = 7, 0

    for epoch in range(EPOCHS):
        model.train()
        t_loss, v_loss = 0, 0
        for X, yp, ya in loader:
            X, yp, ya = X.to(DEVICE), yp.to(DEVICE), ya.to(DEVICE)
            optimizer.zero_grad()
            mu, sigma, nu, logits = model(X)
            
            l_p = student_t_nll(mu, sigma, nu, yp)
            l_a = F.cross_entropy(logits.view(-1, 3), ya.view(-1), weight=weights)
            loss = l_p + 5.0 * l_a
            
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
            
        model.eval()
        corr, tot = 0, 0
        with torch.no_grad():
            for X, yp, ya in val_loader:
                X, yp, ya = X.to(DEVICE), yp.to(DEVICE), ya.to(DEVICE)
                mu, sigma, nu, logits = model(X)
                l = student_t_nll(mu, sigma, nu, yp) + 5.0 * F.cross_entropy(logits.view(-1, 3), ya.view(-1), weight=weights)
                v_loss += l.item()
                corr += (torch.argmax(logits, 2) == ya).sum().item()
                tot += ya.numel()

        avg_v = v_loss/len(val_loader)
        print(f"Epoch {epoch+1:2d} | Train: {t_loss/len(loader):.4f} | Val: {avg_v:.4f} | Acc: {corr/tot*100:.1f}%")
        
        if avg_v < best_val_loss:
            best_val_loss = avg_v
            counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'scaler': train_ds.scaler,
                'y_price_scaler': train_ds.y_price_scaler,
                'config': {'input_size': 2, 'hidden_size': LSTM_HIDDEN_SIZE, 'forecast_horizon': FORECAST_HORIZON}
            }, os.path.join(MODEL_DIR, "pure_physics_lstm.pt"))
        else:
            counter += 1
            if counter >= patience: break

if __name__ == "__main__":
    train()
