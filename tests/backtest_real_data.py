# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: tests/backtest_real_data.py
# DESCRIPTION: Backtesting avec données RÉELLES ENTSO-E + Visualisations
# ═══════════════════════════════════════════════════════════════════════════════

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import warnings
warnings.filterwarnings('ignore')

# Imports locaux
from common.data_sources import PriceDataLoader, to_numpy_96, fetch_historical_prices
from common.simulators import IntradayPriceSimulator, BatterySimulator, MarketEnvironment
from common.mpc_controller import MPCController
from common.optimizer_dayahead import DayAheadOptimizer

# Style
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'Day-Ahead': '#E74C3C',
    'Naive': '#95A5A6',
    'MPC_h6': '#3498DB',
    'MPC_h12': '#2980B9',
    'MPC_h24': '#1ABC9C',
    'MPC_Arbitrage': '#27AE60',
    'price_DA': '#2C3E50',
    'price_ID': '#E67E22',
}


# ═══════════════════════════════════════════════════════════════════════════════
#                        CONTRÔLEURS
# ═══════════════════════════════════════════════════════════════════════════════

class NaiveController:
    def __init__(self, threshold: float = 0.1):
        self.threshold = threshold
        self.name = "Naive"
    
    def decide(self, state: Dict) -> float:
        if state is None:
            return 0
        price = state['price_DA']
        avg = np.mean(state['prices_DA_remaining'])
        if price < avg * (1 - self.threshold):
            return -state['max_charge_kw']
        elif price > avg * (1 + self.threshold):
            return state['max_discharge_kw']
        return 0


class DayAheadController:
    def __init__(self):
        self.optimizer = DayAheadOptimizer()
        self.schedule = None
        self.t = 0
        self.name = "Day-Ahead"
    
    def plan(self, prices_DA: np.ndarray, soc_init: float = 0.5):
        result = self.optimizer.optimize(
            price_forecast=prices_DA,
            pv_forecast=np.zeros(len(prices_DA)),
            demand_forecast=np.zeros(len(prices_DA)),
            soc_init=soc_init,
            soc_final=soc_init
        )
        self.schedule = result['power']
        self.t = 0
    
    def decide(self, state: Dict) -> float:
        if self.schedule is None or self.t >= len(self.schedule):
            return 0
        action = self.schedule[self.t]
        self.t += 1
        return float(action)


class MPCController:
    def __init__(self, horizon: int = 24):
        self.horizon = horizon
        self.optimizer = DayAheadOptimizer()
        self.name = f"MPC_h{horizon}"
    
    def decide(self, state: Dict) -> float:
        if state is None:
            return 0
        soc = state['soc']
        prices = state['prices_DA_remaining']
        horizon = min(self.horizon, len(prices))
        if horizon < 2:
            return 0
        try:
            result = self.optimizer.optimize(
                price_forecast=prices[:horizon],
                pv_forecast=np.zeros(horizon),
                demand_forecast=np.zeros(horizon),
                soc_init=soc,
                soc_final=soc
            )
            return float(result['power'][0])
        except:
            return 0


class MPCArbitrage(MPCController):
    def __init__(self, horizon: int = 24, threshold: float = 0.05):
        super().__init__(horizon)
        self.threshold = threshold
        self.name = "MPC_Arbitrage"
    
    def decide(self, state: Dict) -> float:
        if state is None:
            return 0
        price_DA = state['price_DA']
        price_ID = state['price_ID']
        soc = state['soc']
        deviation = (price_ID['mid'] - price_DA) / price_DA
        base = super().decide(state)
        if deviation < -self.threshold and soc < 0.7:
            return max(base - 20, -state['max_charge_kw'])
        elif deviation > self.threshold and soc > 0.3:
            return min(base + 20, state['max_discharge_kw'])
        return base


# ═══════════════════════════════════════════════════════════════════════════════
#                        BACKTESTER AVEC DONNÉES RÉELLES
# ═══════════════════════════════════════════════════════════════════════════════

class RealDataBacktester:
    """
    Backtester utilisant les données réelles avec fallbacks.
    """
    
    def __init__(self,
                 battery_capacity: float = 1000,
                 battery_power: float = 1000,
                 soc_init: float = 0.5,
                 intraday_volatility: float = 0.08):
        
        self.battery_capacity = battery_capacity
        self.battery_power = battery_power
        self.soc_init = soc_init
        self.intraday_volatility = intraday_volatility
        
        self.loader = PriceDataLoader()  # Loader avec fallbacks
        self.strategies = {}
        self.results = {}
        
        self.prices_DA = None
        self.prices_ID = None
        self.dates = []
        
        # Sources utilisées
        self.source_da = None
        self.source_id = None
        self.source_used = None
        self.is_id_real = False
    
    def add_strategy(self, name: str, controller):
        controller.name = name
        self.strategies[name] = controller
    
    def load_real_prices(self, zone: str = 'DE_LU', n_days: int = 7, end_date: datetime = None):
        """
        Charge les prix Day-Ahead ET Intraday (RÉELS si disponibles).
        """
        
        print("\n" + "="*80)
        print(f"CHARGEMENT DES DONNÉES")
        print(f"Zone: {zone} | Période: {n_days} jours")
        print("="*80)
        
        # Charger DA + ID via le loader
        result = self.loader.load_all_prices(zone, n_days)
        
        df_da = result['day_ahead']
        self.source_da = result['source_da']
        self.source_id = result['source_id']
        self.is_id_real = not result['is_id_simulated']
        
        # Pour compatibilité
        self.source_used = f"DA: {self.source_da} | ID: {self.source_id}"
        
        if len(df_da) == 0:
            raise ValueError("Impossible de charger les données")
        
        # Organiser par jour
        df_da['date'] = df_da['timestamp'].dt.date
        self.dates = sorted(df_da['date'].unique())
        
        print(f"\n[OK] {len(df_da)} prix DA chargés pour {len(self.dates)} jours")
        
        # Stocker DA par jour
        self.prices_by_day = {}
        
        for date in self.dates:
            day_data = df_da[df_da['date'] == date]['price'].values
            
            # Convertir en 96 points (15 min)
            if len(day_data) == 24:
                day_prices = np.repeat(day_data, 4)
            elif len(day_data) >= 96:
                day_prices = day_data[:96]
            elif len(day_data) > 0:
                x_old = np.linspace(0, 1, len(day_data))
                x_new = np.linspace(0, 1, 96)
                day_prices = np.interp(x_new, x_old, day_data)
            else:
                continue
            
            self.prices_by_day[date] = day_prices[:96]
        
        # Combiner DA
        self.prices_DA = np.concatenate([self.prices_by_day[d] for d in self.dates])
        self.n_days = len(self.dates)
        self.n_steps = len(self.prices_DA)
        
        print(f"     Total: {self.n_steps} pas de temps ({self.n_days} jours)")
        print(f"     Prix DA: {self.prices_DA.min():.2f} - {self.prices_DA.max():.2f} EUR/MWh")
        
        # Traiter les prix Intraday
        if self.is_id_real and isinstance(result['intraday'], pd.DataFrame) and len(result['intraday']) > 0:
            # VRAIES données Intraday!
            print(f"\n✅ VRAIES données Intraday utilisées ({self.source_id})")
            
            df_id = result['intraday']
            df_id['date'] = df_id['timestamp'].dt.date
            
            # Stocker ID par jour et interpoler à 96 points
            self.prices_ID_by_day = {}
            for date in self.dates:
                if date in df_id['date'].values:
                    day_id = df_id[df_id['date'] == date]['price'].values
                    # Interpoler de 24h à 96 (15min)
                    if len(day_id) == 24:
                        day_id_96 = np.repeat(day_id, 4)
                    elif len(day_id) >= 96:
                        day_id_96 = day_id[:96]
                    else:
                        x_old = np.linspace(0, 1, len(day_id))
                        x_new = np.linspace(0, 1, 96)
                        day_id_96 = np.interp(x_new, x_old, day_id)
                    self.prices_ID_by_day[date] = day_id_96
                else:
                    # Pas de données ID pour ce jour → utiliser DA
                    self.prices_ID_by_day[date] = self.prices_by_day[date]
            
            # Créer le format attendu (dict avec mid, bid, ask)
            prices_id_all = np.concatenate([self.prices_ID_by_day[d] for d in self.dates])
            spread = 0.02 * prices_id_all  # Spread estimé ~2%
            
            self.prices_ID = {
                'mid': prices_id_all,
                'bid': prices_id_all + spread / 2,
                'ask': prices_id_all - spread / 2,
                'spread': spread,
                'is_real': True
            }
            
            print(f"     Prix ID: {prices_id_all.min():.2f} - {prices_id_all.max():.2f} EUR/MWh")
            
        else:
            # Données simulées
            print(f"\n⚠️  Intraday SIMULÉ (pas de vraies données)")
            
            if isinstance(result['intraday'], dict):
                self.prices_ID = result['intraday']
            else:
                # Simuler
                sim = IntradayPriceSimulator(volatility_base=self.intraday_volatility)
                self.prices_ID = sim.generate_full_day(self.prices_DA, seed=42)
            
            print(f"     Prix ID: {self.prices_ID['mid'].min():.2f} - {self.prices_ID['mid'].max():.2f} EUR/MWh")
        
        return df_da
    
    def run_strategy(self, name: str, controller, seed: int = 42) -> Dict:
        """Exécute une stratégie avec les VRAIS prix Intraday."""
        
        print(f"\n[BACKTEST] {name}...")
        
        history = {
            'time': [], 'soc': [], 'action': [], 'power_actual': [],
            'price_DA': [], 'price_ID': [], 'revenue': [], 'cumulative_revenue': []
        }
        
        cumulative_revenue = 0
        soc = self.soc_init
        
        for day_idx, date in enumerate(self.dates):
            start_idx = day_idx * 96
            end_idx = start_idx + 96
            
            prices_DA_day = self.prices_by_day[date]
            
            # Extraire les prix Intraday pour ce jour
            prices_ID_day_mid = self.prices_ID['mid'][start_idx:end_idx]
            prices_ID_day_bid = self.prices_ID['bid'][start_idx:end_idx]
            prices_ID_day_ask = self.prices_ID['ask'][start_idx:end_idx]
            
            env = MarketEnvironment(
                battery_capacity=self.battery_capacity,
                battery_power=self.battery_power,
                intraday_volatility=self.intraday_volatility
            )
            env.reset(prices_DA=prices_DA_day, soc_init=soc, seed=seed + day_idx)
            
            if isinstance(controller, DayAheadController):
                controller.plan(prices_DA_day, soc_init=soc)
            
            for t in range(96):
                state = env.get_state()
                if state is None:
                    break
                
                # INJECTER les VRAIS prix Intraday dans le state
                if t < len(prices_ID_day_mid):
                    state['price_ID'] = {
                        'mid': prices_ID_day_mid[t],
                        'bid': prices_ID_day_bid[t],
                        'ask': prices_ID_day_ask[t]
                    }
                
                action = controller.decide(state)
                
                # Calculer le reward avec le VRAI prix Intraday
                _, _, info = env.step(action)
                
                # Recalculer le reward avec le vrai prix ID
                power_actual = info['power_actual']
                price_id_mid = prices_ID_day_mid[t] if t < len(prices_ID_day_mid) else state['price_DA']
                
                # Revenue = puissance déchargée * prix (positif si décharge)
                # Convention: power > 0 = décharge (vente), power < 0 = charge (achat)
                dt = 0.25  # 15 minutes
                reward = power_actual * price_id_mid * dt / 1000  # kW * EUR/MWh * h / 1000 = EUR
                
                history['time'].append(start_idx + t)
                history['soc'].append(state['soc'])
                history['action'].append(action)
                history['power_actual'].append(power_actual)
                history['price_DA'].append(state['price_DA'])
                history['price_ID'].append(price_id_mid)
                history['revenue'].append(reward)
                cumulative_revenue += reward
                history['cumulative_revenue'].append(cumulative_revenue)
            
            soc = env.battery.get_soc_true()
        
        result = {
            'name': name,
            'total_revenue': cumulative_revenue,
            'final_soc': soc,
            'history': {k: np.array(v) for k, v in history.items()},
            'battery_health': env.battery.get_state()['health'],
            'n_cycles': env.battery.get_state()['cycle_count'],
        }
        
        print(f"     Revenue: {cumulative_revenue:+.2f} EUR | SoC: {soc*100:.1f}%")
        
        return result
    
    def run_all(self, seed: int = 42):
        """Exécute toutes les stratégies."""
        for name, controller in self.strategies.items():
            self.results[name] = self.run_strategy(name, controller, seed)
        return self.results
    
    def get_summary(self) -> pd.DataFrame:
        """Retourne un résumé DataFrame."""
        baseline = self.results.get('Day-Ahead', {}).get('total_revenue', 0)
        
        rows = []
        for name, r in self.results.items():
            gain = r['total_revenue'] - baseline
            gain_pct = (gain / abs(baseline) * 100) if baseline != 0 else 0
            rows.append({
                'Stratégie': name,
                'Revenue (€)': r['total_revenue'],
                'Gain vs DA (€)': gain,
                'Gain (%)': gain_pct,
                'SoC Final': r['final_soc'],
                'Cycles': r['n_cycles'],
                'Santé': r['battery_health']
            })
        
        return pd.DataFrame(rows).sort_values('Revenue (€)', ascending=False)


# ═══════════════════════════════════════════════════════════════════════════════
#                        VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_all(bt: RealDataBacktester, output_dir: str = 'results'):
    """Génère tous les graphiques."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("GÉNÉRATION DES GRAPHIQUES")
    print("="*80)
    
    # 1. Prix DA vs ID
    fig1, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    
    time_hours = np.arange(bt.n_steps) / 4
    
    ax1 = axes[0]
    ax1.plot(time_hours, bt.prices_DA, color=COLORS['price_DA'], 
             label='Day-Ahead (RÉEL)', linewidth=1.5)
    id_label = 'Intraday (RÉEL)' if bt.is_id_real else 'Intraday (simulé)'
    ax1.plot(time_hours, bt.prices_ID['mid'], color=COLORS['price_ID'],
             label=id_label, linewidth=1, alpha=0.8)
    ax1.fill_between(time_hours, bt.prices_ID['bid'], bt.prices_ID['ask'],
                     color=COLORS['price_ID'], alpha=0.2, label='Spread')
    ax1.set_ylabel('Prix (EUR/MWh)')
    id_status = "RÉEL" if bt.is_id_real else "Simulé"
    ax1.set_title(f'Prix Day-Ahead ({bt.source_da}) + Intraday ({id_status})', fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    for d in range(bt.n_days):
        ax1.axvline(x=d * 24, color='gray', linestyle='--', alpha=0.4)
    
    ax2 = axes[1]
    dev = (bt.prices_ID['mid'] - bt.prices_DA) / bt.prices_DA * 100
    colors = ['green' if d < 0 else 'red' for d in dev]
    ax2.bar(time_hours, dev, color=colors, alpha=0.6, width=0.2)
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.axhline(y=5, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(y=-5, color='green', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Temps (heures)')
    ax2.set_ylabel('Déviation ID vs DA (%)')
    ax2.set_ylim(-40, 40)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig1.savefig(f'{output_dir}/01_real_prices.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/01_real_prices.png")
    
    # 2. Revenue cumulé
    fig2, ax = plt.subplots(figsize=(16, 6))
    
    for name, r in bt.results.items():
        h = r['history']
        ax.plot(h['time'] / 4, h['cumulative_revenue'], 
                label=f"{name} ({r['total_revenue']:+.2f}€)",
                color=COLORS.get(name, 'gray'),
                linewidth=2.5 if 'MPC' in name else 1.5)
    
    for d in range(bt.n_days):
        ax.axvline(x=d * 24, color='gray', linestyle='--', alpha=0.3)
    
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xlabel('Temps (heures)')
    ax.set_ylabel('Revenue Cumulé (EUR)')
    id_status = "RÉEL" if bt.is_id_real else "Simulé"
    ax.set_title(f'Revenue Cumulé - {bt.n_days} jours (ID: {id_status})', fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig2.savefig(f'{output_dir}/02_cumulative_revenue.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/02_cumulative_revenue.png")
    
    # 3. Trajectoires SoC
    fig3, ax = plt.subplots(figsize=(16, 6))
    
    for name, r in bt.results.items():
        h = r['history']
        ax.plot(h['time'] / 4, h['soc'] * 100, 
                label=name, color=COLORS.get(name, 'gray'),
                linewidth=2 if 'MPC' in name else 1.5)
    
    ax.axhline(y=20, color='red', linestyle='--', alpha=0.5)
    ax.axhline(y=80, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Temps (heures)')
    ax.set_ylabel('SoC (%)')
    ax.set_title('Trajectoires État de Charge', fontweight='bold')
    ax.legend(loc='upper right')
    ax.set_ylim(15, 85)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig3.savefig(f'{output_dir}/03_soc_trajectories.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/03_soc_trajectories.png")
    
    # 4. Barres de performance
    fig4, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    names = list(bt.results.keys())
    colors_list = [COLORS.get(n, 'gray') for n in names]
    
    # Revenue
    revenues = [bt.results[n]['total_revenue'] for n in names]
    axes[0].bar(names, revenues, color=colors_list, edgecolor='black')
    axes[0].axhline(y=0, color='black', linewidth=0.5)
    axes[0].set_ylabel('Revenue Total (€)')
    axes[0].set_title('Revenue Total', fontweight='bold')
    axes[0].tick_params(axis='x', rotation=45)
    for i, v in enumerate(revenues):
        axes[0].annotate(f'{v:+.1f}€', (i, v), ha='center', 
                        va='bottom' if v >= 0 else 'top', fontweight='bold')
    
    # Gain vs DA
    baseline = bt.results.get('Day-Ahead', {}).get('total_revenue', 0)
    gains = [(bt.results[n]['total_revenue'] - baseline) / abs(baseline) * 100 
             if baseline != 0 else 0 for n in names]
    colors_gain = ['green' if g > 0 else 'red' if g < 0 else 'gray' for g in gains]
    axes[1].bar(names, gains, color=colors_gain, edgecolor='black', alpha=0.7)
    axes[1].axhline(y=0, color='black', linewidth=0.5)
    axes[1].set_ylabel('Gain vs Day-Ahead (%)')
    axes[1].set_title('Performance vs Baseline', fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45)
    for i, v in enumerate(gains):
        axes[1].annotate(f'{v:+.1f}%', (i, v), ha='center',
                        va='bottom' if v >= 0 else 'top', fontweight='bold')
    
    # Cycles
    cycles = [bt.results[n]['n_cycles'] for n in names]
    axes[2].bar(names, cycles, color=colors_list, edgecolor='black', alpha=0.7)
    axes[2].set_ylabel('Cycles')
    axes[2].set_title('Utilisation Batterie', fontweight='bold')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    fig4.savefig(f'{output_dir}/04_performance_bars.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/04_performance_bars.png")
    
    # 5. Analyse jour par jour
    fig5, ax = plt.subplots(figsize=(14, 6))
    
    daily_revenues = {name: [] for name in names}
    
    for day_idx in range(bt.n_days):
        start = day_idx * 96
        end = start + 96
        
        for name, r in bt.results.items():
            h = r['history']
            day_rev = h['revenue'][start:end].sum()
            daily_revenues[name].append(day_rev)
    
    x = np.arange(bt.n_days)
    width = 0.15
    
    for i, name in enumerate(names):
        offset = (i - len(names)/2 + 0.5) * width
        ax.bar(x + offset, daily_revenues[name], width, 
               label=name, color=COLORS.get(name, 'gray'))
    
    ax.set_xlabel('Jour')
    ax.set_ylabel('Revenue (€)')
    ax.set_title('Revenue par Jour', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in bt.dates], rotation=45)
    ax.legend(loc='upper right', ncol=2)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    fig5.savefig(f'{output_dir}/05_daily_revenue.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/05_daily_revenue.png")
    
    # 6. Heatmap des prix
    fig6, ax = plt.subplots(figsize=(14, 6))
    
    prices_matrix = bt.prices_DA.reshape(bt.n_days, 96)
    
    im = ax.imshow(prices_matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax.set_xlabel('Heure (0-24h en pas de 15min)')
    ax.set_ylabel('Jour')
    ax.set_yticks(range(bt.n_days))
    ax.set_yticklabels([str(d) for d in bt.dates])
    ax.set_title('Heatmap des Prix Day-Ahead RÉELS', fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Prix (EUR/MWh)')
    
    plt.tight_layout()
    #fig6.savefig(f'{output_dir}/06_price_heatmap.png', dpi=150, bbox_inches='tight')
    #print(f"[SAVED] {output_dir}/06_price_heatmap.png")
    
    print(f"\n[OK] Tous les graphiques sauvegardés dans '{output_dir}/'")
    
    return [fig1, fig2, fig3, fig4, fig5, fig6]


# ═══════════════════════════════════════════════════════════════════════════════
#                        MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Fonction principale."""
    
    print("\n" + "="*80)
    print("BACKTESTING MPC vs DAY-AHEAD")
    print("Avec données RÉELLES ENTSO-E")
    print("="*80)
    
    # Configuration
    ZONE = 'DE_LU'       # Germany-Luxembourg
    N_DAYS = 7           # 7 jours d'historique
    SEED = 42
    
    # Créer le backtester
    bt = RealDataBacktester(
        battery_capacity=100,  # kWh
        battery_power=50,      # kW
        soc_init=0.5,
        intraday_volatility=0.08
    )
    
    # Charger les données réelles
    bt.load_real_prices(zone=ZONE, n_days=N_DAYS)
    
    # Ajouter les stratégies
    bt.add_strategy('Day-Ahead', DayAheadController())
    bt.add_strategy('Naive', NaiveController(threshold=0.15))
    bt.add_strategy('MPC_h6', MPCController(horizon=6))
    bt.add_strategy('MPC_h12', MPCController(horizon=12))
    bt.add_strategy('MPC_h24', MPCController(horizon=24))
    bt.add_strategy('MPC_Arbitrage', MPCArbitrage(horizon=24, threshold=0.05))
    
    # Exécuter
    bt.run_all(seed=SEED)
    
    # Afficher résumé
    print("\n" + "="*80)
    print("RÉSUMÉ")
    print("="*80)
    
    summary = bt.get_summary()
    print(summary.to_string(index=False))
    
    best = summary.iloc[0]
    print(f"\n🏆 MEILLEURE: {best['Stratégie']} avec {best['Revenue (€)']:+.2f}€")
    
    print(f"\n📊 Sources des données:")
    print(f"   Day-Ahead: {bt.source_da}")
    print(f"   Intraday:  {bt.source_id}")
    if bt.is_id_real:
        print(f"   ✅ Intraday = VRAIES données de marché!")
    else:
        print(f"   ⚠️  Intraday = Simulé (basé sur DA)")
    
    # Graphiques
    figs = plot_all(bt, output_dir='results')
    
    plt.show()
    
    return bt


if __name__ == '__main__':
    bt = main()