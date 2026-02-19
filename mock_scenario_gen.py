import numpy as np

class MockScenarioGenerator:
    """Mock for StudentTScenarioGenerator to bypass PyTorch DLL issues during verification."""
    def __init__(self, model_path):
        pass
    
    def generate_scenarios(self, df_context, n_scenarios=10):
        # Last price
        last_price = df_context['price'].iloc[-1]
        horizon = 96
        
        # Create a basic random walk / mean reversion forest
        scenarios = np.zeros((n_scenarios, horizon))
        for s in range(n_scenarios):
            noise = np.random.normal(0, 5, horizon)
            scenarios[s, :] = last_price + np.cumsum(noise)
            
        return scenarios
