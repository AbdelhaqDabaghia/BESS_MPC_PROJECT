# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: common/metrics_advanced.py
# DESCRIPTION: Métriques avancées pour évaluer les stratégies MPC
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass

@dataclass
class PerformanceMetrics:
    """Classe pour stocker toutes les métriques de performance."""
    
    # Revenus
    total_revenue: float = 0.0
    revenue_per_day: float = 0.0
    revenue_per_cycle: float = 0.0
    
    # Risque
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    
    # Efficacité
    n_cycles: float = 0.0
    cycles_per_day: float = 0.0
    energy_throughput: float = 0.0
    avg_spread_captured: float = 0.0
    
    # Batterie
    battery_health: float = 1.0
    soc_min_reached: float = 0.0
    soc_max_reached: float = 1.0
    soc_std: float = 0.0
    
    # Trading
    n_trades: int = 0
    n_profitable_trades: int = 0
    win_rate: float = 0.0
    avg_trade_duration: float = 0.0
    
    # Comparaison
    gain_vs_baseline: float = 0.0
    gain_vs_baseline_pct: float = 0.0


def calculate_metrics(history: Dict[str, np.ndarray],
                      baseline_revenue: float = 0.0,
                      n_days: int = 1,
                      battery_capacity: float = 100,
                      risk_free_rate: float = 0.0) -> PerformanceMetrics:
    """
    Calcule toutes les métriques de performance.
    
    Args:
        history: Dict avec 'revenue', 'cumulative_revenue', 'soc', 'power_actual', 
                 'price_DA', 'price_ID'
        baseline_revenue: Revenue de la stratégie baseline (Day-Ahead)
        n_days: Nombre de jours de backtest
        battery_capacity: Capacité batterie en kWh
        risk_free_rate: Taux sans risque annualisé
    
    Returns:
        PerformanceMetrics avec toutes les métriques
    """
    
    metrics = PerformanceMetrics()
    
    revenue = history.get('revenue', np.array([0]))
    cumulative = history.get('cumulative_revenue', np.cumsum(revenue))
    soc = history.get('soc', np.array([0.5]))
    power = history.get('power_actual', np.array([0]))
    price_da = history.get('price_DA', np.array([100]))
    price_id = history.get('price_ID', np.array([100]))
    
    n_steps = len(revenue)
    dt = 0.25  # 15 minutes
    
    # ─────────────────────────────────────────────────────────
    # REVENUS
    # ─────────────────────────────────────────────────────────
    
    metrics.total_revenue = float(np.sum(revenue))
    metrics.revenue_per_day = metrics.total_revenue / max(n_days, 1)
    
    # ─────────────────────────────────────────────────────────
    # CYCLES ET EFFICACITÉ
    # ─────────────────────────────────────────────────────────
    
    energy_charged = np.sum(np.maximum(-power, 0)) * dt  # kWh
    energy_discharged = np.sum(np.maximum(power, 0)) * dt  # kWh
    metrics.energy_throughput = energy_charged + energy_discharged
    
    # Cycles = (énergie chargée + déchargée) / (2 * capacité)
    metrics.n_cycles = metrics.energy_throughput / (2 * battery_capacity)
    metrics.cycles_per_day = metrics.n_cycles / max(n_days, 1)
    
    # Revenue par cycle
    metrics.revenue_per_cycle = metrics.total_revenue / max(metrics.n_cycles, 0.01)
    
    # Spread moyen capturé
    if len(price_da) == len(price_id):
        spreads = []
        for i in range(len(power)):
            if power[i] > 1:  # Décharge
                spreads.append(price_id[i] - np.mean(price_da))
            elif power[i] < -1:  # Charge
                spreads.append(np.mean(price_da) - price_da[i])
        
        if len(spreads) > 0:
            metrics.avg_spread_captured = float(np.mean(spreads))
    
    # ─────────────────────────────────────────────────────────
    # RISQUE
    # ─────────────────────────────────────────────────────────
    
    # Max Drawdown
    peak = np.maximum.accumulate(cumulative)
    drawdown = peak - cumulative
    metrics.max_drawdown = float(np.max(drawdown))
    
    if np.max(peak) > 0:
        metrics.max_drawdown_pct = metrics.max_drawdown / np.max(peak) * 100
    
    # Volatilité des rendements (annualisée)
    if len(revenue) > 1:
        # Rendements par pas de 15 min
        returns = revenue
        metrics.volatility = float(np.std(returns) * np.sqrt(96 * 365))  # Annualisé
    
    # Sharpe Ratio
    if metrics.volatility > 0:
        # Rendement annualisé
        annual_return = metrics.revenue_per_day * 365
        metrics.sharpe_ratio = (annual_return - risk_free_rate) / metrics.volatility
    
    # Sortino Ratio (utilise seulement la volatilité négative)
    negative_returns = revenue[revenue < 0]
    if len(negative_returns) > 1:
        downside_vol = float(np.std(negative_returns) * np.sqrt(96 * 365))
        if downside_vol > 0:
            annual_return = metrics.revenue_per_day * 365
            metrics.sortino_ratio = (annual_return - risk_free_rate) / downside_vol
    
    # ─────────────────────────────────────────────────────────
    # BATTERIE
    # ─────────────────────────────────────────────────────────
    
    metrics.soc_min_reached = float(np.min(soc))
    metrics.soc_max_reached = float(np.max(soc))
    metrics.soc_std = float(np.std(soc))
    
    # ─────────────────────────────────────────────────────────
    # TRADING
    # ─────────────────────────────────────────────────────────
    
    # Compter les trades (changement de direction)
    trades = []
    in_trade = False
    trade_start = 0
    trade_revenue = 0
    
    for i in range(len(power)):
        if abs(power[i]) > 1:
            if not in_trade:
                in_trade = True
                trade_start = i
                trade_revenue = 0
            trade_revenue += revenue[i]
        else:
            if in_trade:
                trades.append({
                    'start': trade_start,
                    'end': i,
                    'duration': i - trade_start,
                    'revenue': trade_revenue
                })
                in_trade = False
    
    metrics.n_trades = len(trades)
    
    if len(trades) > 0:
        profitable = [t for t in trades if t['revenue'] > 0]
        metrics.n_profitable_trades = len(profitable)
        metrics.win_rate = len(profitable) / len(trades) * 100
        metrics.avg_trade_duration = np.mean([t['duration'] for t in trades]) * dt  # heures
    
    # ─────────────────────────────────────────────────────────
    # COMPARAISON BASELINE
    # ─────────────────────────────────────────────────────────
    
    metrics.gain_vs_baseline = metrics.total_revenue - baseline_revenue
    
    if abs(baseline_revenue) > 0.01:
        metrics.gain_vs_baseline_pct = metrics.gain_vs_baseline / abs(baseline_revenue) * 100
    
    return metrics


def create_metrics_dataframe(results: Dict[str, Dict],
                             baseline_name: str = 'Day-Ahead',
                             n_days: int = 1,
                             battery_capacity: float = 100) -> pd.DataFrame:
    """
    Crée un DataFrame avec toutes les métriques pour toutes les stratégies.
    
    Args:
        results: Dict {strategy_name: {'history': {...}, 'total_revenue': ...}}
        baseline_name: Nom de la stratégie baseline
        n_days: Nombre de jours
        battery_capacity: Capacité batterie
    
    Returns:
        DataFrame avec une ligne par stratégie et colonnes pour chaque métrique
    """
    
    baseline_revenue = results.get(baseline_name, {}).get('total_revenue', 0)
    
    rows = []
    
    for name, data in results.items():
        history = data.get('history', {})
        
        metrics = calculate_metrics(
            history=history,
            baseline_revenue=baseline_revenue,
            n_days=n_days,
            battery_capacity=battery_capacity
        )
        
        # Ajouter les métriques de la batterie si disponibles
        metrics.battery_health = data.get('battery_health', 1.0)
        
        rows.append({
            'Strategy': name,
            
            # Revenus
            'Revenue (€)': round(metrics.total_revenue, 2),
            '€/day': round(metrics.revenue_per_day, 2),
            '€/cycle': round(metrics.revenue_per_cycle, 2),
            
            # Risque
            'Max Drawdown (€)': round(metrics.max_drawdown, 2),
            'Drawdown (%)': round(metrics.max_drawdown_pct, 1),
            'Sharpe': round(metrics.sharpe_ratio, 2),
            'Sortino': round(metrics.sortino_ratio, 2),
            
            # Efficacité
            'Cycles': round(metrics.n_cycles, 2),
            'Cycles/day': round(metrics.cycles_per_day, 2),
            'Spread (€/MWh)': round(metrics.avg_spread_captured, 2),
            
            # Trading
            'Trades': metrics.n_trades,
            'Win Rate (%)': round(metrics.win_rate, 1),
            
            # Batterie
            'Health': round(metrics.battery_health * 100, 2),
            'SOC min': round(metrics.soc_min_reached * 100, 1),
            'SOC max': round(metrics.soc_max_reached * 100, 1),
            
            # Vs Baseline
            'Gain vs DA (€)': round(metrics.gain_vs_baseline, 2),
            'Gain (%)': round(metrics.gain_vs_baseline_pct, 1)
        })
    
    df = pd.DataFrame(rows)
    
    # Trier par revenue
    df = df.sort_values('Revenue (€)', ascending=False).reset_index(drop=True)
    
    return df


def print_metrics_report(results: Dict[str, Dict],
                         baseline_name: str = 'Day-Ahead',
                         n_days: int = 1):
    """
    Affiche un rapport détaillé des métriques.
    """
    
    df = create_metrics_dataframe(results, baseline_name, n_days)
    
    print("\n" + "="*100)
    print("RAPPORT DE PERFORMANCE DÉTAILLÉ")
    print("="*100)
    
    # Top stratégies
    print("\n🏆 CLASSEMENT PAR REVENUE:")
    print("-"*60)
    for i, row in df.head(5).iterrows():
        emoji = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "  "
        print(f"{emoji} {row['Strategy']:20} {row['Revenue (€)']:+8.2f}€  "
              f"(Gain: {row['Gain (%)']:+.1f}%)")
    
    # Tableau complet - Revenus
    print("\n" + "-"*80)
    print("MÉTRIQUES DE REVENUS")
    print("-"*80)
    cols_rev = ['Strategy', 'Revenue (€)', '€/day', '€/cycle', 'Gain vs DA (€)', 'Gain (%)']
    print(df[cols_rev].to_string(index=False))
    
    # Tableau - Risque
    print("\n" + "-"*80)
    print("MÉTRIQUES DE RISQUE")
    print("-"*80)
    cols_risk = ['Strategy', 'Max Drawdown (€)', 'Drawdown (%)', 'Sharpe', 'Sortino']
    print(df[cols_risk].to_string(index=False))
    
    # Tableau - Efficacité
    print("\n" + "-"*80)
    print("MÉTRIQUES D'EFFICACITÉ")
    print("-"*80)
    cols_eff = ['Strategy', 'Cycles', 'Cycles/day', '€/cycle', 'Spread (€/MWh)']
    print(df[cols_eff].to_string(index=False))
    
    # Tableau - Trading
    print("\n" + "-"*80)
    print("MÉTRIQUES DE TRADING")
    print("-"*80)
    cols_trade = ['Strategy', 'Trades', 'Win Rate (%)', 'Health']
    print(df[cols_trade].to_string(index=False))
    
    # Meilleures métriques
    print("\n" + "-"*80)
    print("🎯 MEILLEURES PERFORMANCES PAR MÉTRIQUE")
    print("-"*80)
    
    metric_cols = ['Revenue (€)', '€/cycle', 'Sharpe', 'Win Rate (%)']
    for col in metric_cols:
        best = df.loc[df[col].idxmax()]
        print(f"  {col:20}: {best['Strategy']:20} ({best[col]:.2f})")
    
    # Pire drawdown
    worst_dd = df.loc[df['Max Drawdown (€)'].idxmin()]
    print(f"  {'Lowest Drawdown':20}: {worst_dd['Strategy']:20} ({worst_dd['Max Drawdown (€)']:.2f}€)")
    
    print("\n" + "="*100)
    
    return df


def compare_strategies_radar(results: Dict[str, Dict], 
                             metrics_to_plot: List[str] = None) -> Dict:
    """
    Prépare les données pour un graphique radar comparant les stratégies.
    
    Returns:
        Dict avec les données normalisées pour chaque stratégie
    """
    
    if metrics_to_plot is None:
        metrics_to_plot = ['Revenue (€)', '€/cycle', 'Sharpe', 'Win Rate (%)', 'Health']
    
    df = create_metrics_dataframe(results)
    
    # Normaliser chaque métrique entre 0 et 1
    normalized = {}
    
    for strategy in df['Strategy']:
        row = df[df['Strategy'] == strategy].iloc[0]
        values = []
        
        for metric in metrics_to_plot:
            val = row[metric]
            col_min = df[metric].min()
            col_max = df[metric].max()
            
            if col_max - col_min > 0:
                norm_val = (val - col_min) / (col_max - col_min)
            else:
                norm_val = 0.5
            
            values.append(norm_val)
        
        normalized[strategy] = values
    
    return {
        'strategies': list(normalized.keys()),
        'metrics': metrics_to_plot,
        'values': normalized
    }


# ═══════════════════════════════════════════════════════════════════════════════
#                        TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    
    print("="*70)
    print("TEST MODULE MÉTRIQUES")
    print("="*70)
    
    # Simuler des résultats
    np.random.seed(42)
    n_steps = 96 * 7  # 7 jours
    
    # Stratégie 1: Day-Ahead (baseline)
    revenue_da = np.random.normal(0.1, 0.3, n_steps)
    cumulative_da = np.cumsum(revenue_da)
    
    results_da = {
        'history': {
            'revenue': revenue_da,
            'cumulative_revenue': cumulative_da,
            'soc': 0.5 + np.cumsum(np.random.normal(0, 0.01, n_steps)),
            'power_actual': np.random.normal(0, 10, n_steps),
            'price_DA': 100 + np.random.normal(0, 20, n_steps),
            'price_ID': 100 + np.random.normal(0, 25, n_steps)
        },
        'total_revenue': np.sum(revenue_da),
        'battery_health': 0.999
    }
    
    # Stratégie 2: MPC (meilleure)
    revenue_mpc = np.random.normal(0.15, 0.35, n_steps)
    cumulative_mpc = np.cumsum(revenue_mpc)
    
    results_mpc = {
        'history': {
            'revenue': revenue_mpc,
            'cumulative_revenue': cumulative_mpc,
            'soc': 0.5 + np.cumsum(np.random.normal(0, 0.015, n_steps)),
            'power_actual': np.random.normal(5, 15, n_steps),
            'price_DA': 100 + np.random.normal(0, 20, n_steps),
            'price_ID': 100 + np.random.normal(0, 25, n_steps)
        },
        'total_revenue': np.sum(revenue_mpc),
        'battery_health': 0.998
    }
    
    results = {
        'Day-Ahead': results_da,
        'MPC_h24': results_mpc
    }
    
    # Test calcul métriques
    metrics = calculate_metrics(
        results_mpc['history'],
        baseline_revenue=results_da['total_revenue'],
        n_days=7
    )
    
    print(f"\nMétriques MPC:")
    print(f"  Revenue: {metrics.total_revenue:.2f}€")
    print(f"  €/cycle: {metrics.revenue_per_cycle:.2f}")
    print(f"  Sharpe: {metrics.sharpe_ratio:.2f}")
    print(f"  Max Drawdown: {metrics.max_drawdown:.2f}€")
    print(f"  Win Rate: {metrics.win_rate:.1f}%")
    
    # Test rapport complet
    df = print_metrics_report(results, n_days=7)
    
    print("\n" + "="*70)
    print("TEST TERMINÉ")
    print("="*70)