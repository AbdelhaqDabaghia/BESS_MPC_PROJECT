"""
LSTM Day-Ahead Price Forecaster
Features: velocity, abs_acceleration, hour
Output: 96 quarter-hourly prices (24 hours ahead)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
DATA_PATH = Path(__file__).parent / "forecasting_features.csv"
MODEL_PATH = Path(__file__).parent / "lstm_model.pth"
SEQUENCE_LENGTH = 96  # 24 hours of history (96 quarter-hours)
FORECAST_HORIZON = 96  # 24 hours ahead (96 quarter-hours)
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
EARLY_STOP_PATIENCE = 5
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PriceDataset(Dataset):
    """Dataset for LSTM price forecasting."""
    
    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


class LSTMForecaster(nn.Module):
    """LSTM model for day-ahead price forecasting."""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, 
                 output_size: int, dropout: float = 0.2):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Fully connected decoder
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use the last hidden state
        last_hidden = lstm_out[:, -1, :]  # (batch, hidden_size)
        
        # Decode to forecast horizon
        output = self.fc(last_hidden)  # (batch, forecast_horizon)
        return output


def prepare_data(df: pd.DataFrame) -> tuple:
    """Prepare sequences for LSTM training."""
    
    # Features: velocity, abs_acceleration, hour (cyclical encoding)
    df = df.copy()
    
    # Cyclical encoding for hour (0-23)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Also encode minute for quarter-hourly granularity
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
    
    # Feature matrix
    feature_cols = ['velocity', 'abs_acceleration', 'hour_sin', 'hour_cos', 'minute_sin', 'minute_cos']
    features = df[feature_cols].values
    prices = df['price'].values
    
    # Normalize features
    feature_scaler = StandardScaler()
    features_scaled = feature_scaler.fit_transform(features)
    
    # Normalize prices separately
    price_scaler = StandardScaler()
    prices_scaled = price_scaler.fit_transform(prices.reshape(-1, 1)).flatten()
    
    # Create sequences
    X, y = [], []
    total_len = SEQUENCE_LENGTH + FORECAST_HORIZON
    
    for i in range(len(features_scaled) - total_len + 1):
        X.append(features_scaled[i:i + SEQUENCE_LENGTH])
        y.append(prices_scaled[i + SEQUENCE_LENGTH:i + total_len])
    
    return np.array(X), np.array(y), feature_scaler, price_scaler


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                epochs: int, lr: float) -> dict:
    """Train the LSTM model."""
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                output = model(X_batch)
                loss = criterion(output, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_PATH)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
    
    return history


def evaluate_model(model: nn.Module, test_loader: DataLoader, price_scaler: StandardScaler) -> dict:
    """Evaluate model on test set."""
    
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            output = model(X_batch)
            predictions.extend(output.cpu().numpy())
            actuals.extend(y_batch.numpy())
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    # Inverse transform
    predictions = price_scaler.inverse_transform(predictions.reshape(-1, 1)).reshape(predictions.shape)
    actuals = price_scaler.inverse_transform(actuals.reshape(-1, 1)).reshape(actuals.shape)
    
    # Metrics
    mae = np.mean(np.abs(predictions - actuals))
    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    mape = np.mean(np.abs((predictions - actuals) / (actuals + 1e-8))) * 100
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'predictions': predictions,
        'actuals': actuals
    }


def plot_results(history: dict, metrics: dict, save_path: Path = None):
    """Plot training history and sample predictions."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Training history
    ax1 = axes[0, 0]
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (MSE)')
    ax1.set_title('Training History')
    ax1.legend()
    ax1.grid(True)
    
    # Sample prediction (first test sample)
    ax2 = axes[0, 1]
    sample_idx = 0
    x_axis = np.arange(FORECAST_HORIZON) / 4  # Convert to hours
    ax2.plot(x_axis, metrics['actuals'][sample_idx], label='Actual', linewidth=2)
    ax2.plot(x_axis, metrics['predictions'][sample_idx], label='Predicted', linewidth=2, linestyle='--')
    ax2.set_xlabel('Hours Ahead')
    ax2.set_ylabel('Price (€/MWh)')
    ax2.set_title(f'Sample Day-Ahead Forecast (MAE: {np.mean(np.abs(metrics["predictions"][sample_idx] - metrics["actuals"][sample_idx])):.2f} €/MWh)')
    ax2.legend()
    ax2.grid(True)
    
    # Error distribution
    ax3 = axes[1, 0]
    errors = (metrics['predictions'] - metrics['actuals']).flatten()
    ax3.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='r', linestyle='--')
    ax3.set_xlabel('Prediction Error (€/MWh)')
    ax3.set_ylabel('Frequency')
    ax3.set_title(f'Error Distribution (RMSE: {metrics["RMSE"]:.2f} €/MWh)')
    ax3.grid(True)
    
    # Metrics by hour ahead
    ax4 = axes[1, 1]
    mae_by_hour = np.mean(np.abs(metrics['predictions'] - metrics['actuals']), axis=0)
    x_hours = np.arange(FORECAST_HORIZON) / 4
    ax4.plot(x_hours, mae_by_hour, linewidth=2)
    ax4.set_xlabel('Hours Ahead')
    ax4.set_ylabel('MAE (€/MWh)')
    ax4.set_title('MAE by Forecast Horizon')
    ax4.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Plot saved to {save_path}")
    
    plt.show()


def main():
    print("=" * 60)
    print("LSTM Day-Ahead Price Forecaster")
    print(f"Features: velocity, abs_acceleration, hour (cyclical)")
    print(f"Device: {DEVICE}")
    print("=" * 60)
    
    # Load data
    print("\n📂 Loading data...")
    df = pd.read_csv(DATA_PATH, parse_dates=['datetime'])
    print(f"   Loaded {len(df)} rows from {df['datetime'].min()} to {df['datetime'].max()}")
    
    # Prepare sequences
    print("\n🔧 Preparing sequences...")
    X, y, feature_scaler, price_scaler = prepare_data(df)
    print(f"   Created {len(X)} sequences")
    print(f"   Input shape: {X.shape} (samples, seq_len, features)")
    print(f"   Output shape: {y.shape} (samples, forecast_horizon)")
    
    # Train/val/test split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, shuffle=False)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, shuffle=False)
    
    print(f"\n   Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    # Create dataloaders
    train_loader = DataLoader(PriceDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(PriceDataset(X_val, y_val), batch_size=BATCH_SIZE)
    test_loader = DataLoader(PriceDataset(X_test, y_test), batch_size=BATCH_SIZE)
    
    # Initialize model
    print("\n🧠 Initializing model...")
    model = LSTMForecaster(
        input_size=X.shape[2],
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=FORECAST_HORIZON
    ).to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    # Train
    print(f"\n🚀 Training for {EPOCHS} epochs...")
    history = train_model(model, train_loader, val_loader, EPOCHS, LEARNING_RATE)
    
    # Load best model
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    
    # Evaluate
    print("\n📈 Evaluating on test set...")
    metrics = evaluate_model(model, test_loader, price_scaler)
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"   MAE:  {metrics['MAE']:.2f} €/MWh")
    print(f"   RMSE: {metrics['RMSE']:.2f} €/MWh")
    print(f"   MAPE: {metrics['MAPE']:.2f} %")
    
    # Plot results
    plot_path = Path(__file__).parent / "lstm_results.png"
    plot_results(history, metrics, plot_path)
    
    print("\n✅ Training complete!")
    print(f"   Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
