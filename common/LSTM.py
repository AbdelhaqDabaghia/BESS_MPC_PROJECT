#!/usr/bin/env python3
"""
LSTM Multi-Task Forecaster: Price (Student-t) + Optimal Action (Classification)

Capabilities:
1. Predicts Price Distribution (Student-t: μ, σ, ν)
2. Predicts Optimal Action (Classification: 0=Idle, 1=Charge, 2=Discharge)
   - Trained on 'Perfect Foresight' MILP labels.

Architecture:
   [Input Sequence] -> [LSTM] -> [Hidden State] -> [Head 1: Price (μ, σ, ν)]
                                                -> [Head 2: Action Logits (3 classes)]
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from datetime import datetime
import os

# ═══════════════════════════════════════════════════════════════════════════════
# HARDWARE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Device: {DEVICE}")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Validation Paths
BASE_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT"
PRICE_CSV = os.path.join(BASE_DIR, r"common\prices_physics_features.csv")
ACTION_CSV = os.path.join(BASE_DIR, r"common\battery_schedule_detailed.csv") # Updated path

# Model
SEQUENCE_LENGTH = 96
FORECAST_HORIZON = 96
LSTM_HIDDEN_SIZE = 32      # Light: Reduced to 32 to stop overfitting
LSTM_NUM_LAYERS = 1        # Light: Reduced to 1 layer
DROPOUT = 0.5

# Training
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.0005     # Reduced for stability
WEIGHT_DECAY = 1e-3
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15

# Loss Weights
LAMBDA_PRICE = 1.0
LAMBDA_ACTION = 5.0

# Class Weights for Imbalanced Classification
# Idle (~144k) -> Very low weight
# Charge/Discharge (~3k each) -> High weight
CLASS_WEIGHTS = torch.tensor([0.05, 1.0, 1.0]) # Idle, Charge, Discharge

# Student-t Regularization
NU_PRIOR = 10.0
LAMBDA_NU = 1e-2
SIGMA_MIN = 0.1

# Output
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class MultiTaskDataset(Dataset):
    """Dataset for Joint Price (Regression) and Action (Classification)"""
    
    def __init__(self, df, sequence_length=96, forecast_horizon=96, scaler=None, y_price_scaler=None):
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        
        # Features & Targets
        self.features, self.targets_price, self.targets_action = self._create_features(df)
        
        # Normalize Features
        if scaler is None:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(self.features)
        else:
            self.scaler = scaler
            self.features = self.scaler.transform(self.features)
            
        # Normalize Price Target (for stability)
        if y_price_scaler is None:
            self.y_price_scaler = StandardScaler()
            self.targets_price = self.y_price_scaler.fit_transform(self.targets_price.reshape(-1,1)).flatten()
        else:
            self.y_price_scaler = y_price_scaler
            self.targets_price = self.y_price_scaler.transform(self.targets_price.reshape(-1,1)).flatten()
            
        # Create Sequences
        self.X, self.y_price, self.y_action = self._create_sequences()
        
        print(f"Dataset: {len(self.X)} sequences")
        print(f"  X: {self.X.shape}")
        print(f"  y_price: {self.y_price.shape}")
        print(f"  y_action: {self.y_action.shape}")

    def _create_features(self, df):
        features_list = []
        
        # 1. Price
        features_list.append(df['price'].values.reshape(-1, 1))
        
        # 2. DateTime features
        hour = df['datetime'].dt.hour.values
        features_list.append(np.sin(2 * np.pi * hour / 24).reshape(-1, 1))
        features_list.append(np.cos(2 * np.pi * hour / 24).reshape(-1, 1))
        
        dow = df['datetime'].dt.dayofweek.values
        features_list.append(np.sin(2 * np.pi * dow / 7).reshape(-1, 1))
        features_list.append(np.cos(2 * np.pi * dow / 7).reshape(-1, 1))
        
        # 3. Physics (Velocity, Acceleration, Jerk, Snap)
        for col in ['velocity', 'acceleration', 'jerk', 'snap']:
            if col in df.columns:
                features_list.append(df[col].fillna(0).values.reshape(-1, 1))

        # 4. Forecasts (if available)
        for col in ['load_forecast', 'wind_onshore_forecast', 'solar_forecast']:
            if col in df.columns:
                features_list.append(df[col].fillna(0).values.reshape(-1, 1))
                
        # 4. Net Load Proxy
        if all(c in df.columns for c in ['load_forecast', 'wind_onshore_forecast', 'solar_forecast']):
             net_load = df['load_forecast'] - df['wind_onshore_forecast'] - df['solar_forecast']
             features_list.append(net_load.fillna(0).values.reshape(-1, 1))
             
        # Concatenate Features
        X = np.concatenate(features_list, axis=1)
        
        # Targets
        y_price = df['price'].values
        y_action = df['signal'].values.astype(int) # 0, 1, 2
        
        return X, y_price, y_action

    def _create_sequences(self):
        X, y_p, y_a = [], [], []
        total_len = self.sequence_length + self.forecast_horizon
        
        for i in range(len(self.features) - total_len + 1):
            X.append(self.features[i : i + self.sequence_length])
            y_p.append(self.targets_price[i + self.sequence_length : i + total_len])
            y_a.append(self.targets_action[i + self.sequence_length : i + total_len])
            
        return np.array(X), np.array(y_p), np.array(y_a)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.X[idx]),
            torch.FloatTensor(self.y_price[idx]),
            torch.LongTensor(self.y_action[idx])
        )

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMMultiTask(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, forecast_horizon, dropout=0.2):
        super(LSTMMultiTask, self).__init__()
        
        self.forecast_horizon = forecast_horizon
        
        # Shared Encoder
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0 # Dropout needs > 1 layer
        )
        self.bn = nn.BatchNorm1d(hidden_size)
        
        # Head 1: Price Regression (Student-t)
        self.fc_mu = nn.Linear(hidden_size, forecast_horizon)
        self.fc_sigma = nn.Linear(hidden_size, forecast_horizon)
        self.fc_nu = nn.Linear(hidden_size, 1)
        
        # Head 2: Action Classification (3 classes: Idle, Charge, Discharge)
        # Output shape: (Batch, Horizon, 3)
        self.fc_action = nn.Linear(hidden_size, forecast_horizon * 3)
        
        self.softplus = nn.Softplus()
        
    def forward(self, x):
        # Shared LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = self.bn(h_n[-1]) # (Batch, Hidden)
        
        # --- Task 1: Price ---
        mu = self.fc_mu(last_hidden)
        sigma = self.softplus(self.fc_sigma(last_hidden)) + SIGMA_MIN
        nu = self.softplus(self.fc_nu(last_hidden)) + 2.0
        nu = nu.repeat(1, self.forecast_horizon)
        
        # --- Task 2: Action ---
        # Reshape to (Batch, Horizon, 3)
        action_logits = self.fc_action(last_hidden)
        action_logits = action_logits.view(-1, self.forecast_horizon, 3)
        
        return mu, sigma, nu, action_logits

# ═══════════════════════════════════════════════════════════════════════════════
# LOSSES
# ═══════════════════════════════════════════════════════════════════════════════

def student_t_nll_loss(mu, sigma, nu, target):
    """NLL for Price Regression"""
    half_nu = nu / 2.0
    half_nu_plus_1 = (nu + 1.0) / 2.0
    
    log_gamma_term = torch.lgamma(half_nu_plus_1) - torch.lgamma(half_nu)
    log_scale_term = -0.5 * torch.log(nu * np.pi * sigma**2)
    z_squared = (target - mu)**2 / (nu * sigma**2)
    log_density_term = -half_nu_plus_1 * torch.log(1.0 + z_squared)
    
    log_likelihood = log_gamma_term + log_scale_term + log_density_term
    nll = -log_likelihood
    
    # Regularization
    nu_penalty = LAMBDA_NU * torch.mean((nu - NU_PRIOR)**2)
    sigma_penalty = 1e-3 * torch.mean((sigma - 1.0)**2)
    
    return nll.mean() + nu_penalty + sigma_penalty

def multi_task_loss(mu, sigma, nu, action_logits, y_price, y_action):
    # 1. Price Loss
    loss_price = student_t_nll_loss(mu, sigma, nu, y_price)
    
    # 2. Action Loss (CrossEntropy)
    # y_action shape: (Batch, Horizon) -> Flatten to (Batch*Horizon)
    # action_logits shape: (Batch, Horizon, 3) -> Flatten to (Batch*Horizon, 3)
    
    # Send weights to device
    weights = CLASS_WEIGHTS.to(action_logits.device)
    
    loss_action = F.cross_entropy(
        action_logits.reshape(-1, 3), 
        y_action.reshape(-1),
        weight=weights # Handle imbalance
    )
    
    # Weighted Sum
    total_loss = LAMBDA_PRICE * loss_price + LAMBDA_ACTION * loss_action
    
    return total_loss, loss_price, loss_action

# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def train(model, train_loader, val_loader, epochs, lr, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    best_loss = float('inf')
    
    print(f"\n🚀 Training Light Multi-Task LSTM on {DEVICE}")
    print(f"   Tasks: Price (Student-t) + Action (Classification)")
    print(f"   Weights: Price={LAMBDA_PRICE}, Action={LAMBDA_ACTION}\n")
    
    best_val_loss = float('inf')
    patience = 7
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_p_loss = 0.0
        train_a_loss = 0.0
        
        for X, y_p, y_a in train_loader:
            X, y_p, y_a = X.to(device), y_p.to(device), y_a.to(device)
            
            optimizer.zero_grad()
            mu, sigma, nu, logits = model(X)
            loss, lp, la = multi_task_loss(mu, sigma, nu, logits, y_p, y_a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_p_loss += lp.item()
            train_a_loss += la.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        total_steps = 0
        
        with torch.no_grad():
            for X, y_p, y_a in val_loader:
                X, y_p, y_a = X.to(device), y_p.to(device), y_a.to(device)
                
                mu, sigma, nu, logits = model(X)
                loss, _, _ = multi_task_loss(mu, sigma, nu, logits, y_p, y_a)
                val_loss += loss.item()
                
                # Accuracy
                preds = torch.argmax(logits, dim=2) # (Batch, Horizon)
                correct = (preds == y_a).sum().item()
                total = y_a.numel()
                val_acc += correct
                total_steps += total
                
        avg_val_loss = val_loss / len(val_loader)
        avg_val_acc = val_acc / total_steps * 100
        
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1:2d} | Train Loss: {avg_train_loss:.4f} (P:{train_p_loss/len(train_loader):.2f}, A:{train_a_loss/len(train_loader):.2f}) | "
              f"Val Loss: {avg_val_loss:.4f} | Val Acc: {avg_val_acc:.1f}%")
              
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # Save best
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "best_multitask_lstm.pt"))
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"\n🛑 Early Stopping at Epoch {epoch+1}")
            break
            
    return model

# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_and_plot(model, loader, device, y_p_scaler, save_path):
    model.eval()
    all_targets = []
    all_preds = []
    all_mus = []
    
    with torch.no_grad():
        for X, y_p, y_a in loader:
            X, y_a = X.to(device), y_a.to(device)
            mu, _, _, logits = model(X)
            
            probs = F.softmax(logits, dim=2)
            preds = torch.argmax(probs, dim=2)
            
            all_targets.append(y_a.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_mus.append(mu.cpu().numpy())
            
    targets = np.concatenate(all_targets).flatten()
    preds = np.concatenate(all_preds).flatten()
    
    # Plot snippet of classification
    fig, ax = plt.subplots(figsize=(15, 6))
    
    n = 200 # First 200 timesteps
    t = range(n)
    
    ax.step(t, targets[:n], label='True Action (MILP)', alpha=0.6)
    ax.step(t, preds[:n], label='Predicted Action (LSTM)', alpha=0.6, linestyle='--')
    
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Idle', 'Charge', 'Discharge'])
    ax.set_title("Optimal Action Prediction (Multi-Task LSTM)")
    ax.legend()
    
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 1. Load Data
    print(f"Loading Prices: {PRICE_CSV}")
    df_price = pd.read_csv(PRICE_CSV)
    df_price['datetime'] = pd.to_datetime(df_price['datetime'])
    
    print(f"Loading Schedule: {ACTION_CSV}")
    df_action = pd.read_csv(ACTION_CSV)
    df_action['datetime'] = pd.to_datetime(df_action['datetime'])
    
    # Merge
    print("Merging data...")
    # Map string labels to numeric: idle=0, charge=1, discharge=2
    label_map = {'idle': 0, 'charge': 1, 'discharge': 2}
    df_action['signal'] = df_action['action'].map(label_map).fillna(0).astype(int)
    
    df_merged = pd.merge(df_price, df_action[['datetime', 'signal']], on='datetime', how='inner')
    df_merged = df_merged.sort_values('datetime').reset_index(drop=True)
    print(f"Merged Dataset: {len(df_merged)} rows")
    
    # 2. Split
    n = len(df_merged)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    
    df_train = df_merged.iloc[:train_end]
    df_val = df_merged.iloc[train_end:val_end]
    df_test = df_merged.iloc[val_end:]
    
    # 3. Datasets
    train_ds = MultiTaskDataset(df_train)
    val_ds = MultiTaskDataset(df_val, scaler=train_ds.scaler, y_price_scaler=train_ds.y_price_scaler)
    test_ds = MultiTaskDataset(df_test, scaler=train_ds.scaler, y_price_scaler=train_ds.y_price_scaler)
    
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE)
    
    # 4. Model
    model = LSTMMultiTask(
        input_size=train_ds.features.shape[1],
        hidden_size=LSTM_HIDDEN_SIZE,
        num_layers=LSTM_NUM_LAYERS,
        forecast_horizon=FORECAST_HORIZON,
        dropout=DROPOUT
    ).to(DEVICE)
    
    # 5. Train
    model = train(model, train_dl, val_dl, EPOCHS, LEARNING_RATE, DEVICE)
    
    # 6. Eval
    evaluate_and_plot(
        model, test_dl, DEVICE, train_ds.y_price_scaler, 
        os.path.join(RESULTS_DIR, "multitask_action_prediction.png")
    )
    
    # Save full package
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': train_ds.scaler,
        'y_price_scaler': train_ds.y_price_scaler,
        'config': {
            'input_size': train_ds.features.shape[1],
            'hidden_size': LSTM_HIDDEN_SIZE,
            'num_layers': LSTM_NUM_LAYERS,
            'forecast_horizon': FORECAST_HORIZON,
            'dropout': DROPOUT
        }
    }, os.path.join(MODEL_DIR, "best_multitask_lstm.pt"))
    print(f"Saved complete model to {os.path.join(MODEL_DIR, 'best_multitask_lstm.pt')}")

if __name__ == "__main__":
    main()