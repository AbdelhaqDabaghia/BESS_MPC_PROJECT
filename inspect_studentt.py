
import torch
from pathlib import Path

MODEL_PATH = Path(r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\models\lstm_studentt_20260202_163420.pt")

try:
    # Use weights_only=False because likely contains scalers
    checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
    print(f"Keys: {checkpoint.keys()}")
    
    if 'config' in checkpoint:
        print(f"Config: {checkpoint['config']}")
        
    if 'model_state_dict' in checkpoint:
        print("Model state dict keys (first 5):")
        for k in list(checkpoint['model_state_dict'].keys())[:5]:
            print(f"  {k}")
            
    if 'feature_scaler' in checkpoint:
        print(f"Feature Scaler: {type(checkpoint['feature_scaler'])}")
        
except Exception as e:
    print(f"Error: {e}")
