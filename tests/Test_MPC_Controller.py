# ═══════════════════════════════════════════════════════════════════════════════
# VERSION MPC PURE - Sans dépendance Day-Ahead
# ═══════════════════════════════════════════════════════════════════════════════

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, matplotlib.pyplot as plt

try:
    from common.data_sources import PriceDataLoader
    HAS_MODULES = True
except:
    HAS_MODULES = False

class SimpleBatterySimulator:
    def __init__(self, battery_capacity=100, battery_power=50, **kwargs):
        self.capacity, self.max_power = battery_capacity, battery_power
        self.eta_c, self.eta_d = 0.95, 0.95
        self.soc, self.energy_in, self.energy_out = 0.5, 0, 0
    
    def reset(self, soc_init=0.5):
        self.soc, self.energy_in, self.energy_out = soc_init, 0, 0
    
    def step(self, power_requested):
        dt = 0.25
        power = np.clip(power_requested, -self.max_power, self.max_power)
        
        if power < 0:
            max_energy = (1 - self.soc) * self.capacity
            energy = min(-power * dt * self.eta_c, max_energy)
            power_actual = -energy / dt / self.eta_c
            self.soc += energy / self.capacity
            self.energy_in += abs(energy)
        else:
            max_energy = self.soc * self.capacity
            energy = min(power * dt / self.eta_d, max_energy)
            power_actual = energy / dt * self.eta_d
            self.soc -= energy / self.capacity
            self.energy_out += abs(energy)
        
        self.soc = np.clip(self.soc, 0, 1)
        return power_actual, {'soc': self.soc}
    
    def get_soc_true(self):
        return self.soc
    
    def get_state(self):
        return {
            'soc': self.soc,
            'cycle_count': (self.energy_in + self.energy_out) / (2 * self.capacity)
        }

class MPCPureController:
    """MPC pur avec optimisation glissante."""
    
    def __init__(self, capacity=1000, power=500, horizon=24):
        self.capacity, self.power_max, self.horizon = capacity, power, horizon
        self.name = "MPC_Pure"
    
    def decide(self, state):
        if state is None:
            return 0
        
        soc = state.get('soc', 0.5)
        prices = np.array(state.get('prices_ID_remaining', []))
        
        if len(prices) < 2:
            return 0
        
        h = min(self.horizon, len(prices))
        prices_h = prices[:h]
        
        # Optimisation simple: percentiles
        p_low, p_high = np.percentile(prices_h, [25, 75])
        
        price_now = prices_h[0]
        
        # Décision
        if price_now < p_low and soc < 0.85:
            max_charge = (0.90 - soc) * self.capacity / 0.25 * 0.95
            return -min(self.power_max, max_charge)
        
        elif price_now > p_high and soc > 0.15:
            max_discharge = (soc - 0.10) * self.capacity / 0.25
            return min(self.power_max, max_discharge)
        
        return 0

class NaiveController:
    """Baseline naïve."""
    
    def __init__(self, threshold=0.15):
        self.threshold, self.name = threshold, "Naive"
    
    def decide(self, state):
        if state is None:
            return 0
        
        price = state.get('price_ID', 100)
        if isinstance(price, dict):
            price = price.get('mid', 100)
        
        prices_remaining = state.get('prices_ID_remaining', [price])
        avg = np.mean(prices_remaining) if len(prices_remaining) > 0 else price
        soc = state.get('soc', 0.5)
        power = state.get('max_power', 50)
        
        if soc < 0.15:
            return -power * 0.5
        if soc > 0.85:
            return power * 0.5
        
        if price < avg * (1 - self.threshold):
            return -power
        elif price > avg * (1 + self.threshold):
            return power
        
        return 0

class FinalBacktester:
    def __init__(self, capacity=1000, power=500):
        self.capacity, self.power = capacity, power
        self.strategies = {}
    
    def add_strategy(self, name, controller):
        controller.name = name
        self.strategies[name] = controller
    
    def run_all(self, prices_ID, n_days=7):
        print("\n" + "="*80)
        print(f"BACKTEST MPC PUR ({n_days} jours)")
        print("="*80)
        
        results = {}
        
        for name, ctrl in self.strategies.items():
            print(f"\n[{name}]...")
            
            battery = SimpleBatterySimulator(
                battery_capacity=self.capacity,
                battery_power=self.power
            )
            battery.reset(soc_init=0.5)
            
            revenue_total = 0
            history = []
            
            for day in range(n_days):
                start = day * 96
                end = start + 96
                
                if end > len(prices_ID):
                    break
                
                prices_day = prices_ID[start:end]
                
                for t in range(96):
                    global_t = start + t
                    
                    state = {
                        'soc': battery.get_soc_true(),
                        'price_ID': prices_day[t],
                        'prices_ID_remaining': prices_ID[global_t:].tolist(),
                        'max_power': self.power,
                        't': global_t
                    }
                    
                    action = ctrl.decide(state)
                    power_actual, _ = battery.step(action)
                    
                    revenue = power_actual * prices_day[t] * 0.25 / 1000
                    revenue_total += revenue
                    
                    history.append({
                        'day': day,
                        't': t,
                        'action': power_actual,
                        'revenue': revenue
                    })
            
            results[name] = {
                'name': name,
                'total_revenue': revenue_total,
                'history': history,
                'n_cycles': battery.get_state()['cycle_count']
            }
            
            print(f"     Revenue: {revenue_total:+.2f}€ | Cycles: {results[name]['n_cycles']:.2f}")
        
        self.results = results
        return results
    
    def print_report(self):
        print("\n" + "="*80)
        print("🎯 RÉSULTATS FINAUX")
        print("="*80)
        
        baseline = self.results.get('Naive', {}).get('total_revenue', 0)
        
        for name, r in self.results.items():
            revenue = r['total_revenue']
            gain = revenue - baseline
            gain_pct = (gain / abs(baseline) * 100) if baseline != 0 else 0
            
            print(f"\n{name}:")
            print(f"   Revenue: {revenue:+.2f}€")
            print(f"   Gain vs Naive: {gain:+.2f}€ ({gain_pct:+.1f}%)")
            print(f"   Cycles: {r['n_cycles']:.2f}")
            print(f"   €/cycle: {revenue/r['n_cycles']:.2f}€" if r['n_cycles'] > 0 else "   €/cycle: N/A")
    
    def plot(self):
        if not self.results:
            return
        
        fig, ax = plt.subplots(figsize=(16, 6))
        
        for name, r in self.results.items():
            if len(r['history']) > 0:
                df = pd.DataFrame(r['history'])
                cumulative = df['revenue'].cumsum()
                ax.plot(cumulative.values, 
                       label=f"{name} ({r['total_revenue']:+.2f}€)",
                       linewidth=2)
        
        ax.set_ylabel('Revenue Cumulé (€)', fontsize=12, fontweight='bold')
        ax.set_title('Comparaison Revenue - MPC Pur', fontweight='bold', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='black', linewidth=0.8)
        
        plt.tight_layout()
        
        os.makedirs('outputs', exist_ok=True)
        output_path = 'outputs/comparison_mpc_pure.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\n[SAVED] {output_path}")
        
        plt.show()

def main():
    print("\n" + "="*80)
    print("BACKTEST MPC PUR - Sans Day-Ahead")
    print("Optimisation glissante sur prix Intraday")
    print("="*80)
    
    N_DAYS = 7
    CAPACITY = 1000
    POWER = 500
    
    if HAS_MODULES and PriceDataLoader:
        print("\n[1] Chargement données...")
        loader = PriceDataLoader()
        result = loader.load_all_prices('DE_LU', N_DAYS)
        
        df_da = result['day_ahead']
        prices_DA = []
        for date in sorted(df_da['timestamp'].dt.date.unique()):
            day_data = df_da[df_da['timestamp'].dt.date == date]['price'].values
            if len(day_data) == 24:
                prices_DA.extend(np.repeat(day_data, 4))
            else:
                prices_DA.extend(day_data[:96])
        prices_DA = np.array(prices_DA[:N_DAYS*96])
        
        if isinstance(result['intraday'], pd.DataFrame) and len(result['intraday']) > 0:
            df_id = result['intraday']
            prices_ID = []
            for date in sorted(df_id['timestamp'].dt.date.unique()):
                day_data = df_id[df_id['timestamp'].dt.date == date]['price'].values
                if len(day_data) == 24:
                    prices_ID.extend(np.repeat(day_data, 4))
                else:
                    prices_ID.extend(day_data[:96])
            prices_ID = np.array(prices_ID[:N_DAYS*96])
            
            min_len = min(len(prices_DA), len(prices_ID))
            prices_ID = prices_ID[:min_len]
        else:
            np.random.seed(42)
            prices_ID = prices_DA + np.random.randn(len(prices_DA)) * 10
        
        print(f"   ✅ {len(prices_ID)} points")
    else:
        t = np.arange(N_DAYS * 96)
        hour = (t % 96) / 4
        base = 80
        prices_ID = (base + 40 * np.sin(2*np.pi*(hour-6)/24) + 
                    30 * np.exp(-((hour-8)**2)/4) + 
                    50 * np.exp(-((hour-19)**2)/6) + 
                    np.random.randn(len(t)) * 12)
        prices_ID = np.clip(prices_ID, 15, 320)
    
    n_days_available = len(prices_ID) // 96
    if n_days_available < N_DAYS:
        N_DAYS = n_days_available
        prices_ID = prices_ID[:N_DAYS*96]
    
    print(f"\n[2] Analyse ({N_DAYS} jours):")
    print(f"   Prix ID: {prices_ID.min():.1f} - {prices_ID.max():.1f} €/MWh")
    print(f"   Volatilité: {prices_ID.std():.1f} €/MWh")
    
    backtester = FinalBacktester(capacity=CAPACITY, power=POWER)
    
    backtester.add_strategy('Naive', NaiveController(threshold=0.15))
    backtester.add_strategy('MPC_Pure_H12', MPCPureController(CAPACITY, POWER, horizon=12))
    backtester.add_strategy('MPC_Pure_H24', MPCPureController(CAPACITY, POWER, horizon=24))
    backtester.add_strategy('MPC_Pure_H48', MPCPureController(CAPACITY, POWER, horizon=48))
    
    backtester.run_all(prices_ID, n_days=N_DAYS)
    backtester.print_report()
    backtester.plot()
    
    best = max(backtester.results.items(), key=lambda x: x[1]['total_revenue'])
    print(f"\n🏆 Meilleure stratégie: {best[0]}")
    print(f"   Revenue/an: {best[1]['total_revenue']/N_DAYS*365:,.0f}€")
    
    return backtester

if __name__ == '__main__':
    bt = main()