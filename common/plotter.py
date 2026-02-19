"""
Plotting utilities for BESS MPC results
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import logging

from .utils import setup_logging

logger = setup_logging(__name__)


def plot_comparison(results, figsize=(16, 12)):
    """
    Plot comprehensive comparison between strategies
    
    Args:
        results: dict from simulation with strategy results
    """
    
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(3, 2, figsize=figsize)
    
    strategies = ['day_ahead', 'mpc', 'rule_based']
    colors = {'day_ahead': '#1f77b4', 'mpc': '#ff7f0e', 'rule_based': '#2ca02c'}
    
    # ─────────────────────────────────────
    # Plot 1: Power profiles
    # ─────────────────────────────────────
    
    ax = axes[0, 0]
    for strategy in strategies:
        if strategy in results:
            power = results[strategy]['history']['action']
            ax.plot(power, label=strategy, alpha=0.7, color=colors[strategy], linewidth=1.5)
    
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.set_ylabel('Power (kW)')
    ax.set_title('Power Profiles')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ─────────────────────────────────────
    # Plot 2: SoC trajectories
    # ─────────────────────────────────────
    
    ax = axes[0, 1]
    for strategy in strategies:
        if strategy in results:
            soc = results[strategy]['history']['soc_pct']
            ax.plot(soc, label=strategy, alpha=0.7, color=colors[strategy], linewidth=1.5)
    
    ax.axhline(10, color='r', linestyle='--', alpha=0.5, label='Min limit')
    ax.axhline(95, color='r', linestyle='--', alpha=0.5, label='Max limit')
    ax.set_ylabel('SoC (%)')
    ax.set_title('State of Charge')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ─────────────────────────────────────
    # Plot 3: Cumulative revenue
    # ─────────────────────────────────────
    
    ax = axes[1, 0]
    for strategy in strategies:
        if strategy in results:
            revenue = results[strategy]['history']['revenue']
            cumsum = np.cumsum(revenue)
            ax.plot(cumsum, label=strategy, alpha=0.7, color=colors[strategy], linewidth=2)
    
    ax.set_ylabel('Cumulative Revenue (€)')
    ax.set_title('Revenue Accumulation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ─────────────────────────────────────
    # Plot 4: Revenue comparison bar chart
    # ─────────────────────────────────────
    
    ax = axes[1, 1]
    revenues = [results[s]['revenue_total'] for s in strategies if s in results]
    labels = [s for s in strategies if s in results]
    bar_colors = [colors[l] for l in labels]
    
    bars = ax.bar(labels, revenues, color=bar_colors, alpha=0.7, edgecolor='black')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'€{height:.2f}',
               ha='center', va='bottom', fontweight='bold')
    
    ax.set_ylabel('Total Revenue (€)')
    ax.set_title('Revenue Comparison')
    ax.grid(True, alpha=0.3, axis='y')
    
    # ─────────────────────────────────────
    # Plot 5: Price and demand
    # ─────────────────────────────────────
    
    ax = axes[2, 0]
    
    if 'day_ahead' in results:
        price = results['day_ahead']['history']['price']
        demand = results['day_ahead']['history']['demand']
        
        ax2 = ax.twinx()
        
        line1 = ax.plot(price, label='Price', color='red', linewidth=2)
        line2 = ax2.plot(demand, label='Demand', color='blue', linewidth=2)
        
        ax.set_ylabel('Price (€/MWh)', color='red')
        ax2.set_ylabel('Demand (kW)', color='blue')
        ax.set_title('Market Conditions')
        ax.grid(True, alpha=0.3)
    
    # ─────────────────────────────────────
    # Plot 6: Performance metrics
    # ─────────────────────────────────────
    
    ax = axes[2, 1]
    ax.axis('off')
    
    # Create summary table
    metrics_text = "PERFORMANCE METRICS\n" + "="*40 + "\n\n"
    
    if 'comparison' in results:
        comp = results['comparison']
        metrics_text += f"Revenue Comparison:\n"
        metrics_text += f"  Day-Ahead: €{comp['revenue_da']:.2f}\n"
        metrics_text += f"  MPC:       €{comp['revenue_mpc']:.2f}\n"
        metrics_text += f"  Gain:      €{comp['gain_euro']:.2f} ({comp['gain_pct']:.2f}%)\n\n"
    
    for strategy in strategies:
        if strategy in results:
            metrics_text += f"\n{strategy.upper()}:\n"
            
            stats = results[strategy]['soc_stats']
            metrics_text += f"  SoC Mean:  {stats['mean']*100:.1f}%\n"
            metrics_text += f"  SoC Range: {stats['min']*100:.1f} - {stats['max']*100:.1f}%\n"
            
            if 'cycles' in results[strategy]:
                cycles = results[strategy]['cycles']
                metrics_text += f"  Cycles:    {cycles['cycles_equivalent']:.1f}\n"
    
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
           fontfamily='monospace', fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    logger.info("✅ Comparison plot generated")
    
    return fig


def plot_strategy_detail(strategy_name, history_df, figsize=(14, 10)):
    """Plot detailed analysis for single strategy"""
    
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Power
    axes[0, 0].plot(history_df['action'], color='steelblue', linewidth=1)
    axes[0, 0].fill_between(range(len(history_df)), 0, history_df['action'], 
                           where=(history_df['action']>=0), alpha=0.3, color='green', label='Discharge')
    axes[0, 0].fill_between(range(len(history_df)), 0, history_df['action'],
                           where=(history_df['action']<0), alpha=0.3, color='red', label='Charge')
    axes[0, 0].set_ylabel('Power (kW)')
    axes[0, 0].set_title(f'{strategy_name} - Power Profile')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # SoC
    axes[0, 1].plot(history_df['soc_pct'], color='darkgreen', linewidth=2)
    axes[0, 1].fill_between(range(len(history_df)), history_df['soc_pct'], 100,
                           alpha=0.2, color='green')
    axes[0, 1].axhline(10, color='r', linestyle='--', alpha=0.7, label='Min')
    axes[0, 1].axhline(95, color='r', linestyle='--', alpha=0.7, label='Max')
    axes[0, 1].set_ylabel('SoC (%)')
    axes[0, 1].set_title(f'{strategy_name} - State of Charge')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim([0, 100])
    
    # Revenue
    cumsum = np.cumsum(history_df['revenue'])
    axes[1, 0].plot(cumsum, color='darkgreen', linewidth=2)
    axes[1, 0].fill_between(range(len(cumsum)), cumsum, alpha=0.3, color='green')
    axes[1, 0].set_ylabel('Cumulative Revenue (€)')
    axes[1, 0].set_title(f'{strategy_name} - Revenue')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Price and action correlation
    ax = axes[1, 1]
    ax2 = ax.twinx()
    
    ax.bar(range(len(history_df)), history_df['price'], alpha=0.3, color='blue', label='Price')
    ax2.plot(history_df['action'], color='red', linewidth=2, label='Power')
    
    ax.set_ylabel('Price (€/MWh)', color='blue')
    ax2.set_ylabel('Power (kW)', color='red')
    ax.set_title(f'{strategy_name} - Price Correlation')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return fig


def plot_metrics_summary(results_dict):
    """Create metrics summary visualization"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    strategies = list(results_dict.keys())
    strategies = [s for s in strategies if isinstance(results_dict[s], dict) and 'revenue_total' in results_dict[s]]
    
    # Revenue
    revenues = [results_dict[s]['revenue_total'] for s in strategies]
    axes[0, 0].barh(strategies, revenues, color='steelblue')
    axes[0, 0].set_xlabel('Revenue (€)')
    axes[0, 0].set_title('Total Revenue')
    axes[0, 0].grid(True, alpha=0.3, axis='x')
    
    # SoC range
    soc_ranges = [results_dict[s]['soc_stats']['range']*100 for s in strategies]
    axes[0, 1].barh(strategies, soc_ranges, color='forestgreen')
    axes[0, 1].set_xlabel('SoC Range (%)')
    axes[0, 1].set_title('SoC Utilization')
    axes[0, 1].grid(True, alpha=0.3, axis='x')
    
    # Cycles
    cycles = []
    for s in strategies:
        if 'cycles' in results_dict[s]:
            cycles.append(results_dict[s]['cycles']['cycles_equivalent'])
        else:
            cycles.append(0)
    
    axes[1, 0].barh(strategies, cycles, color='orange')
    axes[1, 0].set_xlabel('Equivalent Cycles')
    axes[1, 0].set_title('Battery Stress')
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    # Power smoothness
    smoothness = []
    for s in strategies:
        if 'power_smoothness' in results_dict[s]:
            smoothness.append(results_dict[s]['power_smoothness']['mean_ramp'])
        else:
            smoothness.append(0)
    
    axes[1, 1].barh(strategies, smoothness, color='red')
    axes[1, 1].set_xlabel('Avg Power Ramp (kW)')
    axes[1, 1].set_title('Power Smoothness')
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    return fig


logger.info("✅ Plotter module loaded")
