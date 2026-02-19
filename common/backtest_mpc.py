# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: tests/backtest_mpc.py
# DESCRIPTION: Backtesting multi-jours avec visualisations graphiques
# ═══════════════════════════════════════════════════════════════════════════════

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Imports locaux
from common.simulators import IntradayPriceSimulator, BatterySimulator, MarketEnvironment
from common.mpc_controller import MPCController
from common.optimizer_dayahead import DayAheadOptimizer
from common.api_prices import fetch_day_ahead_prices, fetch_prices_today, fetch_prices_range

# Style des graphiques
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'Day-Ahead': '#E74C3C',      # Rouge
    'Naive': '#95A5A6',          # Gris
    'MPC_h6': '#3498DB',         # Bleu clair
    'MPC_h12': '#2980B9',        # Bleu
    'MPC_h24': '#1ABC9C',        # Turquoise
    'MPC_Arbitrage': '#27AE60',  # Vert
    'price_DA': '#2C3E50',       # Bleu foncé
    'price_ID': '#E67E22',       # Orange
}


# ═══════════════════════════════════════════════════════════════════════════════
#                        CONTRÔLEURS (Copié du test)
# ═══════════════════════════════════════════════════════════════════════════════

class NaiveController:
    """Contrôleur naïf: charge quand prix bas, décharge quand prix haut."""
    
    def __init__(self, threshold: float = 0.1):
        self.threshold = threshold
        self.name = "Naive"
    
    def decide(self, state: Dict) -> float:
        if state is None:
            return 0
        
        price_current = state['price_DA']
        price_avg = np.mean(state['prices_DA_remaining'])
        
        if price_current < price_avg * (1 - self.threshold):
            return -state['max_charge_kw']
        elif price_current > price_avg * (1 + self.threshold):
            return state['max_discharge_kw']
        return 0


class DayAheadController:
    """Contrôleur Day-Ahead: planifie une fois, exécute aveuglément."""
    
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


class MPCIntraday:
    """Contrôleur MPC pour Intraday."""
    
    def __init__(self, horizon: int = 24):
        self.horizon = horizon
        self.optimizer = DayAheadOptimizer()
        self.name = f"MPC_h{horizon}"
    
    def decide(self, state: Dict) -> float:
        if state is None:
            return 0
        
        t = state['t']
        soc = state['soc']
        prices_remaining = state['prices_DA_remaining']
        
        horizon = min(self.horizon, len(prices_remaining))
        if horizon < 2:
            return 0
        
        try:
            result = self.optimizer.optimize(
                price_forecast=prices_remaining[:horizon],
                pv_forecast=np.zeros(horizon),
                demand_forecast=np.zeros(horizon),
                soc_init=soc,
                soc_final=soc
            )
            return float(result['power'][0])
        except:
            return 0


class MPCWithArbitrage(MPCIntraday):
    """MPC avec arbitrage Intraday."""
    
    def __init__(self, horizon: int = 24, arbitrage_threshold: float = 0.05):
        super().__init__(horizon)
        self.arbitrage_threshold = arbitrage_threshold
        self.name = "MPC_Arbitrage"
    
    def decide(self, state: Dict) -> float:
        if state is None:
            return 0
        
        price_DA = state['price_DA']
        price_ID = state['price_ID']
        soc = state['soc']
        
        deviation = (price_ID['mid'] - price_DA) / price_DA
        base_action = super().decide(state)
        
        if deviation < -self.arbitrage_threshold and soc < 0.7:
            adjusted = base_action - 20
            return max(adjusted, -state['max_charge_kw'])
        elif deviation > self.arbitrage_threshold and soc > 0.3:
            adjusted = base_action + 20
            return min(adjusted, state['max_discharge_kw'])
        
        return base_action


# ═══════════════════════════════════════════════════════════════════════════════
#                        CLASSE BACKTESTER
# ═══════════════════════════════════════════════════════════════════════════════

class Backtester:
    """
    Classe pour effectuer des backtests sur plusieurs jours.
    """
    
    def __init__(self, 
                 battery_capacity: float = 100,
                 battery_power: float = 50,
                 soc_init: float = 0.5,
                 intraday_volatility: float = 0.05):
        
        self.battery_capacity = battery_capacity
        self.battery_power = battery_power
        self.soc_init = soc_init
        self.intraday_volatility = intraday_volatility
        
        self.strategies = {}
        self.results = {}
        self.prices_DA_all = None
        self.prices_ID_all = None
        
    def add_strategy(self, name: str, controller):
        """Ajoute une stratégie à tester."""
        controller.name = name
        self.strategies[name] = controller
    
    def load_prices(self, n_days: int = 1, country: str = 'LU', seed: int = 42):
        """
        Charge les prix pour n jours.
        Pour le moment, on répète les prix d'aujourd'hui n fois avec variations.
        """
        
        print(f"\n[BACKTEST] Loading prices for {n_days} day(s)...")
        
        # Récupérer les prix d'aujourd'hui
        prices_today = fetch_day_ahead_prices(country)
        
        if prices_today is None or len(prices_today) == 0:
            raise ValueError("Failed to fetch prices")
        
        # Pour le backtesting multi-jours, on simule des variations
        np.random.seed(seed)
        
        all_prices_DA = []
        for day in range(n_days):
            # Variation journalière (±10%)
            daily_factor = 1 + np.random.uniform(-0.1, 0.1)
            # Variation horaire
            hourly_noise = np.random.normal(0, 0.05, 96)
            
            day_prices = prices_today * daily_factor * (1 + hourly_noise)
            day_prices = np.clip(day_prices, 20, 500)
            all_prices_DA.append(day_prices)
        
        self.prices_DA_all = np.concatenate(all_prices_DA)
        self.n_days = n_days
        self.n_steps = len(self.prices_DA_all)
        
        # Simuler les prix Intraday
        sim_id = IntradayPriceSimulator(volatility_base=self.intraday_volatility)
        self.prices_ID_all = sim_id.generate_full_day(self.prices_DA_all, seed=seed)
        
        print(f"[OK] Loaded {self.n_steps} price points ({n_days} days)")
        print(f"     DA prices: {self.prices_DA_all.min():.1f} - {self.prices_DA_all.max():.1f} EUR/MWh")
        
    def run_strategy(self, name: str, controller, seed: int = 42) -> Dict:
        """Exécute une stratégie sur toute la période."""
        
        print(f"\n[BACKTEST] Running {name}...")
        
        # Créer l'environnement
        env = MarketEnvironment(
            battery_capacity=self.battery_capacity,
            battery_power=self.battery_power,
            intraday_volatility=self.intraday_volatility
        )
        
        # Historique détaillé
        history = {
            'time': [],
            'soc': [],
            'action': [],
            'power_actual': [],
            'price_DA': [],
            'price_ID': [],
            'revenue': [],
            'cumulative_revenue': [],
        }
        
        cumulative_revenue = 0
        soc = self.soc_init
        
        # Simuler jour par jour
        for day in range(self.n_days):
            start_idx = day * 96
            end_idx = start_idx + 96
            
            prices_DA_day = self.prices_DA_all[start_idx:end_idx]
            
            # Reset environnement pour ce jour
            env.reset(prices_DA=prices_DA_day, soc_init=soc, seed=seed + day)
            
            # Planification Day-Ahead si nécessaire
            if isinstance(controller, DayAheadController):
                controller.plan(prices_DA_day, soc_init=soc)
            
            # Simuler le jour
            for t in range(96):
                state = env.get_state()
                if state is None:
                    break
                
                action = controller.decide(state)
                next_state, reward, info = env.step(action)
                
                # Enregistrer
                global_t = start_idx + t
                history['time'].append(global_t)
                history['soc'].append(state['soc'])
                history['action'].append(action)
                history['power_actual'].append(info['power_actual'])
                history['price_DA'].append(state['price_DA'])
                history['price_ID'].append(state['price_ID']['mid'])
                history['revenue'].append(reward)
                cumulative_revenue += reward
                history['cumulative_revenue'].append(cumulative_revenue)
            
            # SoC final du jour = SoC initial du jour suivant
            soc = env.battery.get_soc_true()
        
        # Résultats
        result = {
            'name': name,
            'total_revenue': cumulative_revenue,
            'final_soc': soc,
            'history': {k: np.array(v) for k, v in history.items()},
            'battery_health': env.battery.get_state()['health'],
            'n_cycles': env.battery.get_state()['cycle_count'],
        }
        
        print(f"     Revenue: {cumulative_revenue:+.2f} EUR")
        print(f"     Final SoC: {soc*100:.1f}%")
        
        return result
    
    def run_all(self, seed: int = 42):
        """Exécute toutes les stratégies."""
        
        print("\n" + "="*80)
        print("BACKTESTING - Exécution de toutes les stratégies")
        print("="*80)
        
        for name, controller in self.strategies.items():
            self.results[name] = self.run_strategy(name, controller, seed)
        
        return self.results
    
    def get_comparison_df(self) -> Dict:
        """Retourne un résumé comparatif."""
        
        baseline = self.results.get('Day-Ahead', {}).get('total_revenue', 0)
        
        comparison = {}
        for name, result in self.results.items():
            revenue = result['total_revenue']
            gain = revenue - baseline
            gain_pct = (gain / abs(baseline) * 100) if baseline != 0 else 0
            
            comparison[name] = {
                'revenue': revenue,
                'gain_vs_DA': gain,
                'gain_pct': gain_pct,
                'final_soc': result['final_soc'],
                'battery_health': result['battery_health'],
                'n_cycles': result['n_cycles'],
            }
        
        return comparison


# ═══════════════════════════════════════════════════════════════════════════════
#                        FONCTIONS DE VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════════

def plot_price_comparison(backtester: Backtester, save_path: str = None):
    """
    Graphique 1: Comparaison Prix DA vs Intraday
    """
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    n_steps = len(backtester.prices_DA_all)
    time_hours = np.arange(n_steps) / 4  # Convertir en heures
    
    # Prix
    ax1 = axes[0]
    ax1.plot(time_hours, backtester.prices_DA_all, 
             color=COLORS['price_DA'], label='Prix Day-Ahead', linewidth=1.5)
    ax1.plot(time_hours, backtester.prices_ID_all['mid'], 
             color=COLORS['price_ID'], label='Prix Intraday (mid)', linewidth=1, alpha=0.8)
    ax1.fill_between(time_hours, 
                     backtester.prices_ID_all['ask'], 
                     backtester.prices_ID_all['bid'],
                     color=COLORS['price_ID'], alpha=0.2, label='Spread Bid-Ask')
    
    ax1.set_ylabel('Prix (EUR/MWh)', fontsize=12)
    ax1.set_title('Comparaison Prix Day-Ahead vs Intraday', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Marquer les jours
    for day in range(backtester.n_days):
        ax1.axvline(x=day * 24, color='gray', linestyle='--', alpha=0.5)
    
    # Déviation
    ax2 = axes[1]
    deviation = (backtester.prices_ID_all['mid'] - backtester.prices_DA_all) / backtester.prices_DA_all * 100
    
    colors = ['green' if d < 0 else 'red' for d in deviation]
    ax2.bar(time_hours, deviation, color=colors, alpha=0.6, width=0.2)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.axhline(y=5, color='red', linestyle='--', alpha=0.5, label='Seuil arbitrage (±5%)')
    ax2.axhline(y=-5, color='green', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Temps (heures)', fontsize=12)
    ax2.set_ylabel('Déviation ID vs DA (%)', fontsize=12)
    ax2.set_title('Opportunités d\'Arbitrage (ID - DA)', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-50, 50)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[SAVED] {save_path}")
    
    return fig


def plot_soc_comparison(backtester: Backtester, save_path: str = None):
    """
    Graphique 2: Comparaison des trajectoires SoC
    """
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for name, result in backtester.results.items():
        history = result['history']
        time_hours = history['time'] / 4
        soc_pct = history['soc'] * 100
        
        color = COLORS.get(name, 'gray')
        ax.plot(time_hours, soc_pct, label=f"{name} ({result['total_revenue']:+.2f}€)", 
                color=color, linewidth=2 if 'MPC' in name else 1.5,
                alpha=1 if 'MPC' in name else 0.7)
    
    # Limites SoC
    ax.axhline(y=20, color='red', linestyle='--', alpha=0.5, label='SoC min (20%)')
    ax.axhline(y=80, color='red', linestyle='--', alpha=0.5, label='SoC max (80%)')
    
    # Marquer les jours
    for day in range(backtester.n_days):
        ax.axvline(x=day * 24, color='gray', linestyle='--', alpha=0.3)
    
    ax.set_xlabel('Temps (heures)', fontsize=12)
    ax.set_ylabel('État de Charge (%)', fontsize=12)
    ax.set_title('Trajectoires SoC par Stratégie', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(15, 85)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[SAVED] {save_path}")
    
    return fig


def plot_cumulative_revenue(backtester: Backtester, save_path: str = None):
    """
    Graphique 3: Revenue cumulé au cours du temps
    """
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for name, result in backtester.results.items():
        history = result['history']
        time_hours = history['time'] / 4
        cumrev = history['cumulative_revenue']
        
        color = COLORS.get(name, 'gray')
        ax.plot(time_hours, cumrev, label=name, color=color, 
                linewidth=2.5 if 'MPC' in name else 1.5,
                alpha=1 if 'MPC' in name else 0.7)
    
    # Marquer les jours
    for day in range(backtester.n_days):
        ax.axvline(x=day * 24, color='gray', linestyle='--', alpha=0.3)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    ax.set_xlabel('Temps (heures)', fontsize=12)
    ax.set_ylabel('Revenue Cumulé (EUR)', fontsize=12)
    ax.set_title('Évolution du Revenue Cumulé par Stratégie', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[SAVED] {save_path}")
    
    return fig


def plot_performance_bars(backtester: Backtester, save_path: str = None):
    """
    Graphique 4: Barres de comparaison des performances
    """
    
    comparison = backtester.get_comparison_df()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    names = list(comparison.keys())
    colors = [COLORS.get(n, 'gray') for n in names]
    
    # Revenue total
    ax1 = axes[0]
    revenues = [comparison[n]['revenue'] for n in names]
    bars1 = ax1.bar(names, revenues, color=colors, edgecolor='black', linewidth=0.5)
    ax1.axhline(y=0, color='black', linewidth=0.5)
    ax1.set_ylabel('Revenue Total (EUR)', fontsize=11)
    ax1.set_title('Revenue Total', fontsize=12, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    
    # Ajouter les valeurs sur les barres
    for bar, val in zip(bars1, revenues):
        height = bar.get_height()
        ax1.annotate(f'{val:+.2f}€',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Gain vs Day-Ahead
    ax2 = axes[1]
    gains = [comparison[n]['gain_pct'] for n in names]
    colors_gain = ['green' if g > 0 else 'red' if g < 0 else 'gray' for g in gains]
    bars2 = ax2.bar(names, gains, color=colors_gain, edgecolor='black', linewidth=0.5, alpha=0.7)
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.set_ylabel('Gain vs Day-Ahead (%)', fontsize=11)
    ax2.set_title('Performance vs Baseline', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    for bar, val in zip(bars2, gains):
        height = bar.get_height()
        ax2.annotate(f'{val:+.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -12), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Cycles batterie
    ax3 = axes[2]
    cycles = [comparison[n]['n_cycles'] for n in names]
    bars3 = ax3.bar(names, cycles, color=colors, edgecolor='black', linewidth=0.5, alpha=0.7)
    ax3.set_ylabel('Nombre de Cycles', fontsize=11)
    ax3.set_title('Utilisation Batterie', fontsize=12, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)
    
    for bar, val in zip(bars3, cycles):
        height = bar.get_height()
        ax3.annotate(f'{val:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[SAVED] {save_path}")
    
    return fig


def plot_actions_heatmap(backtester: Backtester, save_path: str = None):
    """
    Graphique 5: Heatmap des actions par stratégie
    """
    
    n_strategies = len(backtester.results)
    n_steps = backtester.n_steps
    
    # Créer la matrice des actions
    actions_matrix = np.zeros((n_strategies, n_steps))
    strategy_names = []
    
    for i, (name, result) in enumerate(backtester.results.items()):
        actions_matrix[i, :] = result['history']['action']
        strategy_names.append(name)
    
    fig, ax = plt.subplots(figsize=(16, 6))
    
    # Heatmap
    im = ax.imshow(actions_matrix, aspect='auto', cmap='RdYlGn', 
                   vmin=-50, vmax=50, interpolation='nearest')
    
    # Labels
    ax.set_yticks(range(n_strategies))
    ax.set_yticklabels(strategy_names)
    
    # X-axis: heures
    n_hours = n_steps // 4
    tick_positions = np.arange(0, n_steps, 16)  # Toutes les 4 heures
    tick_labels = [f'{int(t/4)}h' for t in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    
    ax.set_xlabel('Temps', fontsize=12)
    ax.set_title('Actions par Stratégie (kW): Vert=Charge, Rouge=Décharge', 
                 fontsize=14, fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label('Puissance (kW)', fontsize=11)
    
    # Lignes de séparation des jours
    for day in range(1, backtester.n_days):
        ax.axvline(x=day * 96 - 0.5, color='white', linewidth=2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[SAVED] {save_path}")
    
    return fig


def plot_detailed_day(backtester: Backtester, day: int = 0, save_path: str = None):
    """
    Graphique 6: Analyse détaillée d'une journée
    """
    
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.25)
    
    start_idx = day * 96
    end_idx = start_idx + 96
    time_hours = np.arange(24, step=0.25)
    
    prices_DA = backtester.prices_DA_all[start_idx:end_idx]
    prices_ID = backtester.prices_ID_all['mid'][start_idx:end_idx]
    
    # 1. Prix (haut gauche)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(time_hours, prices_DA, color=COLORS['price_DA'], 
             label='Day-Ahead', linewidth=2)
    ax1.plot(time_hours, prices_ID, color=COLORS['price_ID'], 
             label='Intraday', linewidth=1.5, alpha=0.8)
    ax1.fill_between(time_hours, prices_DA, prices_ID, 
                     where=(prices_ID > prices_DA), color='red', alpha=0.2)
    ax1.fill_between(time_hours, prices_DA, prices_ID, 
                     where=(prices_ID < prices_DA), color='green', alpha=0.2)
    ax1.set_ylabel('Prix (EUR/MWh)')
    ax1.set_title(f'Prix - Jour {day+1}', fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # 2. SoC (haut droite)
    ax2 = fig.add_subplot(gs[0, 1])
    for name, result in backtester.results.items():
        soc = result['history']['soc'][start_idx:end_idx] * 100
        color = COLORS.get(name, 'gray')
        ax2.plot(time_hours, soc, label=name, color=color, 
                 linewidth=2 if 'MPC' in name else 1.5)
    ax2.axhline(y=20, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(y=80, color='red', linestyle='--', alpha=0.5)
    ax2.set_ylabel('SoC (%)')
    ax2.set_title(f'État de Charge - Jour {day+1}', fontweight='bold')
    ax2.legend(loc='upper right', ncol=2, fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(15, 85)
    
    # 3. Actions MPC_h24 vs Day-Ahead (milieu gauche)
    ax3 = fig.add_subplot(gs[1, 0])
    
    if 'Day-Ahead' in backtester.results and 'MPC_h24' in backtester.results:
        actions_da = backtester.results['Day-Ahead']['history']['action'][start_idx:end_idx]
        actions_mpc = backtester.results['MPC_h24']['history']['action'][start_idx:end_idx]
        
        ax3.bar(time_hours - 0.1, actions_da, width=0.2, label='Day-Ahead', 
                color=COLORS['Day-Ahead'], alpha=0.7)
        ax3.bar(time_hours + 0.1, actions_mpc, width=0.2, label='MPC_h24', 
                color=COLORS['MPC_h24'], alpha=0.7)
    
    ax3.axhline(y=0, color='black', linewidth=0.5)
    ax3.set_ylabel('Puissance (kW)')
    ax3.set_title('Actions: Day-Ahead vs MPC_h24', fontweight='bold')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    
    # 4. Revenue cumulé (milieu droite)
    ax4 = fig.add_subplot(gs[1, 1])
    for name, result in backtester.results.items():
        cumrev = result['history']['cumulative_revenue'][start_idx:end_idx]
        # Normaliser au début du jour
        if start_idx > 0:
            cumrev = cumrev - result['history']['cumulative_revenue'][start_idx-1]
        color = COLORS.get(name, 'gray')
        ax4.plot(time_hours, cumrev, label=name, color=color,
                 linewidth=2 if 'MPC' in name else 1.5)
    ax4.axhline(y=0, color='black', linewidth=0.5)
    ax4.set_ylabel('Revenue Cumulé (EUR)')
    ax4.set_title(f'Revenue du Jour {day+1}', fontweight='bold')
    ax4.legend(loc='upper left', fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # 5. Revenue instantané (bas gauche)
    ax5 = fig.add_subplot(gs[2, 0])
    for name, result in backtester.results.items():
        revenue = result['history']['revenue'][start_idx:end_idx]
        color = COLORS.get(name, 'gray')
        ax5.plot(time_hours, revenue, label=name, color=color, alpha=0.7)
    ax5.axhline(y=0, color='black', linewidth=0.5)
    ax5.set_xlabel('Heure')
    ax5.set_ylabel('Revenue Instantané (EUR)')
    ax5.set_title('Revenue par Pas de Temps', fontweight='bold')
    ax5.legend(loc='upper right', fontsize=8)
    ax5.grid(True, alpha=0.3)
    
    # 6. Résumé du jour (bas droite)
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis('off')
    
    summary_text = f"RÉSUMÉ JOUR {day+1}\n" + "="*40 + "\n\n"
    
    for name, result in backtester.results.items():
        rev_start = result['history']['cumulative_revenue'][start_idx-1] if start_idx > 0 else 0
        rev_end = result['history']['cumulative_revenue'][end_idx-1]
        day_revenue = rev_end - rev_start
        
        summary_text += f"{name:20s}: {day_revenue:+.2f} EUR\n"
    
    summary_text += "\n" + "="*40 + "\n"
    summary_text += f"\nPrix DA: {prices_DA.min():.0f} - {prices_DA.max():.0f} EUR/MWh"
    summary_text += f"\nPrix ID: {prices_ID.min():.0f} - {prices_ID.max():.0f} EUR/MWh"
    
    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'Analyse Détaillée - Jour {day+1}', fontsize=16, fontweight='bold', y=1.02)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[SAVED] {save_path}")
    
    return fig


def generate_all_plots(backtester: Backtester, output_dir: str = 'results'):
    """Génère tous les graphiques et les sauvegarde."""
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("GÉNÉRATION DES GRAPHIQUES")
    print("="*80)
    
    figures = {}
    
    # 1. Prix
    figures['prices'] = plot_price_comparison(
        backtester, save_path=f'{output_dir}/01_prices_comparison.png')
    
    # 2. SoC
    figures['soc'] = plot_soc_comparison(
        backtester, save_path=f'{output_dir}/02_soc_trajectories.png')
    
    # 3. Revenue cumulé
    figures['revenue'] = plot_cumulative_revenue(
        backtester, save_path=f'{output_dir}/03_cumulative_revenue.png')
    
    # 4. Barres de performance
    figures['performance'] = plot_performance_bars(
        backtester, save_path=f'{output_dir}/04_performance_comparison.png')
    
    # 5. Heatmap actions
    figures['heatmap'] = plot_actions_heatmap(
        backtester, save_path=f'{output_dir}/05_actions_heatmap.png')
    
    # 6. Détail jour 1
    figures['day1'] = plot_detailed_day(
        backtester, day=0, save_path=f'{output_dir}/06_detailed_day1.png')
    
    print(f"\n[OK] All plots saved to '{output_dir}/'")
    
    return figures


# ═══════════════════════════════════════════════════════════════════════════════
#                        MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Fonction principale de backtesting."""
    
    print("\n" + "="*80)
    print("BACKTESTING MPC vs DAY-AHEAD - Multi-jours avec Visualisations")
    print("="*80)
    
    # Configuration
    N_DAYS = 3
    SEED = 42
    
    # Créer le backtester
    backtester = Backtester(
        battery_capacity=100,
        battery_power=50,
        soc_init=0.5,
        intraday_volatility=0.08
    )
    
    # Ajouter les stratégies
    backtester.add_strategy('Day-Ahead', DayAheadController())
    backtester.add_strategy('Naive', NaiveController(threshold=0.15))
    backtester.add_strategy('MPC_h6', MPCIntraday(horizon=6))
    backtester.add_strategy('MPC_h12', MPCIntraday(horizon=12))
    backtester.add_strategy('MPC_h24', MPCIntraday(horizon=24))
    backtester.add_strategy('MPC_Arbitrage', MPCWithArbitrage(horizon=24, arbitrage_threshold=0.05))
    
    # Charger les prix
    backtester.load_prices(n_days=N_DAYS, country='LU', seed=SEED)
    
    # Exécuter toutes les stratégies
    backtester.run_all(seed=SEED)
    
    # Afficher le résumé
    print("\n" + "="*80)
    print("RÉSUMÉ FINAL")
    print("="*80)
    
    comparison = backtester.get_comparison_df()
    
    print(f"\n{'Stratégie':<20} │ {'Revenue':>12} │ {'vs DA':>15} │ {'SoC':>8} │ {'Cycles':>8}")
    print("─"*20 + "┼" + "─"*14 + "┼" + "─"*17 + "┼" + "─"*10 + "┼" + "─"*10)
    
    for name, data in comparison.items():
        print(f"{name:<20} │ {data['revenue']:>+10.2f}€ │ "
              f"{data['gain_pct']:>+10.1f}% │ "
              f"{data['final_soc']*100:>6.1f}% │ "
              f"{data['n_cycles']:>8.2f}")
    
    # Identifier le meilleur
    best_strategy = max(comparison.keys(), key=lambda k: comparison[k]['revenue'])
    best_revenue = comparison[best_strategy]['revenue']
    
    print("\n" + "="*80)
    print(f"🏆 MEILLEURE STRATÉGIE: {best_strategy} avec {best_revenue:+.2f}€")
    print("="*80)
    
    # Générer les graphiques
    figures = generate_all_plots(backtester, output_dir='results')
    
    # Afficher les graphiques
    plt.show()
    
    return backtester, figures


if __name__ == '__main__':
    backtester, figures = main()