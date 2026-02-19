
import numpy as np
import pandas as pd

class TradingHeuristics:
    """
    PnL-driven logic for BESS trading.
    Replaces academic 'always-trade' neutrality with 'Edge-First' opportunistic execution.
    """
    def __init__(self, config):
        self.config = config
        self.margin_multiplier = config.get('margin_multiplier', 1.5)
        # 1 - (eta_ch * eta_dis) = Round-Trip loss
        self.rt_loss_pct = 1.0 - (config['eta_ch'] * config['eta_dis'])
        
    def get_asymmetric_da_commitment(self, da_forecast_scenarios):
        """
        Implements 'Quarter-Hedge' Strategy.
        Only commit if price is an outlier (Top/Bottom quartile).
        Returns: masked_median (numpy array)
        """
        median = np.median(da_forecast_scenarios, axis=0)
        # Calculate thresholds based on the forecast itself (or rolling history if available)
        low_thresh = np.percentile(median, 25)
        high_thresh = np.percentile(median, 75)
        
        # Mask: 0 if not extreme, 1 if extreme
        # Logic: If price is average, we don't want to lock energy in DA.
        # We want to be available for ID volatility.
        mask = (median < low_thresh) | (median > high_thresh)
        
        commitment = np.zeros_like(median)
        commitment[mask] = median[mask]
        
        return commitment, mask

    def check_trade_trigger(self, current_price, forecast_scenarios, current_soc, velocity=0, acceleration=0):
        """
        The 'Margin of Safety' Filter v3.1.
        Includes V/A (Velocity/Acceleration) Risk Gating.
        """
        expected_future = np.mean(forecast_scenarios[:, :4]) # 1h ahead
        
        # 1. Base Spread Requirement (RT Loss + Degradation + Multiplier)
        # rt_loss_pct covers efficiency, lambda_deg (approx €20) covers wear.
        deg_cost = self.config.get('lambda_deg', 20.0)
        required_spread = (current_price * self.rt_loss_pct) + (deg_cost * 2) * self.margin_multiplier
        
        # 2. Risk Gating (V, A)
        # High Acceleration (|A| > threshold) means high noise/instability -> increase spread req
        a_threshold = self.config.get('accel_threshold', 5.0)
        risk_multiplier = 1.0 + max(0, abs(acceleration) / a_threshold)
        
        # Velocity must confirm the direction
        # If expected_future > price but V < 0, it's a weak signal.
        total_required_spread = required_spread * risk_multiplier
        
        # Logic
        if expected_future > current_price + total_required_spread:
            # Confirm with velocity
            if velocity > -1.0: # Don't buy if sharp downward trend
                return "BUY_ID"
        elif expected_future < current_price - total_required_spread:
            # Confirm with velocity
            if velocity < 1.0: # Don't sell if sharp upward trend
                return "SELL_ID"
                
        return "NO_TRADE"

    def get_dynamic_risk_penalty(self, current_price, rolling_prices):
        """
        Asymmetric Risk: High prices + Low SoC = Catastrophe.
        Returns a penalty weight for the MPC slacks.
        """
        p_rel = (current_price - np.mean(rolling_prices)) / (np.std(rolling_prices) + 1e-6)
        
        # If price is high (Z > 1), we increase the penalty for SoC falling below min
        # If price is low (Z < -1), we increase the penalty for SoC being too high
        penalty_base = self.config.get('lambda_risk', 50.0)
        
        if p_rel > 1.0:
            return penalty_base * 2.0 # Panic if we run out of energy now
        return penalty_base
