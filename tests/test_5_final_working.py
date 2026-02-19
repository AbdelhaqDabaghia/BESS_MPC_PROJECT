import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime
from common.optimizer_dayahead import DayAheadOptimizer
import json

# ════════════════════════════════════════════════════════════════════════════════

class SimpleBattery:
    def __init__(self, capacity=100, max_power=50):
        self.capacity = capacity / 1000  # MWh
        self.max_power = max_power / 1000  # MW
        self.soc = 0.5
        self.dt = 0.25  # 15 min
    
    def step(self, power_mw):
        # Limit power
        power = np.clip(power_mw, -self.max_power, self.max_power)
        
        # Energy change
        if power >= 0:  # Discharge
            de = power * self.dt / 0.94
        else:  # Charge
            de = power * self.dt * 0.94
        
        self.soc += de / self.capacity
        self.soc = np.clip(self.soc, 0.1, 0.95)
        
        return power, self.soc

# ════════════════════════════════════════════════════════════════════════════════

class SimpleMPC:
    def __init__(self):
        self.optimizer = DayAheadOptimizer()
    
    def optimize(self, prices_da, soc_init):
        """Simple optimize"""
        result = self.optimizer.optimize(
            price_forecast=prices_da,
            pv_forecast=np.zeros(96),
            demand_forecast=np.zeros(96),
            soc_init=soc_init,
            soc_final=soc_init
        )
        
        # Parse power
        power_data = result.get('power', '')
        if isinstance(power_data, str):
            import re
            nums = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
            schedule = np.array([float(x) for x in nums])
        else:
            schedule = np.array(power_data)
        
        if len(schedule) < 96:
            schedule = np.zeros(96)
        
        return schedule[:96]

# ════════════════════════════════════════════════════════════════════════════════

def test_7days():
    """Simulate 7 days with Rolling Horizon MPC"""
    
    print("="*80)
    print("ROLLING HORIZON MPC - 7 DAYS TEST")
    print("="*80)
    
    mpc = SimpleMPC()
    battery = SimpleBattery()
    
    total_revenue = 0
    soc_real = 0.5
    
    results_daily = []
    
    for day in range(7):
        print(f"\n[DAY {day+1}]")
        
        # Generate synthetic prices (varying each day)
        base = 100 + 50 * np.sin(2*np.pi * day / 7)
        prices_da = base + 30 * np.sin(2*np.pi * np.arange(96) / 96)
        prices_id = prices_da + 5 * np.random.randn(96)  # Intraday variation
        
        # ✅ RE-OPTIMIZE with real SoC (Rolling Horizon!)
        print(f"  Optimizing with SoC_real={soc_real:.1%}")
        schedule = mpc.optimize(prices_da, soc_init=soc_real)
        
        # Simulate day
        day_revenue = 0
        battery.soc = soc_real
        
        for t in range(96):
            power, soc = battery.step(schedule[t])
            revenue = power * prices_id[t] * battery.dt
            day_revenue += revenue
        
        soc_real = battery.soc
        total_revenue += day_revenue
        
        print(f"  Revenue: EUR {day_revenue:+.2f}")
        print(f"  SoC end: {soc_real:.1%}")
        
        results_daily.append({
            'day': day + 1,
            'revenue': day_revenue,
            'soc_end': soc_real
        })
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY - 7 DAYS")
    print("="*80)
    
    df = pd.DataFrame(results_daily)
    print(df.to_string(index=False))
    
    print(f"\nTOTAL REVENUE: EUR {total_revenue:+.2f}")
    print(f"AVERAGE/DAY: EUR {total_revenue/7:+.2f}")
    print(f"FINAL SOC: {soc_real:.1%}")
    
    # Save
    output = {
        'test': 'rolling_horizon_mpc_final',
        'duration_days': 7,
        'total_revenue_eur': float(total_revenue),
        'avg_per_day': float(total_revenue / 7),
        'final_soc': float(soc_real),
        'timestamp': datetime.now().isoformat()
    }
    
    with open('tests/output_test_5_final.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✅ Results saved: tests/output_test_5_final.json")
    
    return total_revenue

# ════════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    revenue = test_7days()
    print(f"\n✅ Test complete! Revenue: EUR {revenue:+.2f}")