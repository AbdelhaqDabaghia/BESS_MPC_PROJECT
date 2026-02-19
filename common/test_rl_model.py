#!/usr/bin/env python3
"""
test_rl_model.py

Teste le modèle RL entraîné et compare avec l'optimiseur.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC
from Bess_environment import create_bess_env
import os

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Fichiers
MODEL_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\models\bess_model_final.zip"
CSV_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_with_forecasts_ML.csv"
OPTIMAL_SCHEDULE = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\battery_schedule_detailed.csv"

# Test
N_TEST_EPISODES = 10  # Nombre d'épisodes à tester

# ═══════════════════════════════════════════════════════════════════════════════
# FONCTION TEST
# ═══════════════════════════════════════════════════════════════════════════════

def test_single_episode(model, env, episode_idx=None, render=False):
    """
    Teste le modèle sur un épisode.
    
    Returns:
        dict avec résultats
    """
    # Reset
    if episode_idx is not None:
        obs, info = env.reset(options={'episode_idx': episode_idx})
    else:
        obs, info = env.reset()
    
    # Récupérer date depuis l'environnement
    episode_idx = info.get('episode_idx', 0)
    episode_date = env.episodes[episode_idx].iloc[0]['date']
    
    # Storage
    results = {
        'date': episode_date,
        'episode_idx': episode_idx,
        'timesteps': [],
        'actions': [],
        'powers': [],
        'socs': [],
        'prices': [],
        'rewards': []
    }
    
    terminated = False
    truncated = False
    total_reward = 0
    
    # Run episode
    while not (terminated or truncated):
        # Prédire action
        action, _states = model.predict(obs, deterministic=True)
        
        # Step
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Store
        results['timesteps'].append(info['timestep'])
        results['actions'].append(action[0])
        results['powers'].append(info['power_kw'])
        results['socs'].append(info['soc'])
        results['rewards'].append(reward)
        
        # Prix (récupérer depuis env)
        current_price = env.episodes[episode_idx].iloc[info['timestep']]['price']
        results['prices'].append(current_price)
        
        total_reward += reward
        
        if render:
            print(f"  t={info['timestep']:2d}: "
                  f"action={action[0]:+.3f}, "
                  f"power={info['power_kw']:+7.1f} kW, "
                  f"SOC={info['soc']:.1%}, "
                  f"price={current_price:.2f}, "
                  f"reward={reward:+8.2f}")
    
    results['total_reward'] = total_reward
    
    # Convertir en arrays
    for key in ['timesteps', 'actions', 'powers', 'socs', 'prices', 'rewards']:
        results[key] = np.array(results[key])
    
    return results


def test_multiple_episodes(model, env, n_episodes=10):
    """
    Teste sur plusieurs épisodes.
    """
    print("="*80)
    print(f"TEST SUR {n_episodes} ÉPISODES")
    print("="*80)
    
    all_results = []
    
    for i in range(n_episodes):
        print(f"\n[{i+1}/{n_episodes}] Test épisode...")
        
        results = test_single_episode(model, env, render=False)
        all_results.append(results)
        
        print(f"  Date: {results['date']}")
        print(f"  Total reward: {results['total_reward']:.2f} EUR")
        print(f"  SOC min: {results['socs'].min():.1%}, max: {results['socs'].max():.1%}")
        print(f"  Power avg: {np.abs(results['powers']).mean():.1f} kW")
    
    # Statistiques
    total_rewards = [r['total_reward'] for r in all_results]
    
    print("\n" + "="*80)
    print("STATISTIQUES")
    print("="*80)
    print(f"Reward moyen: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f} EUR/jour")
    print(f"Reward min: {np.min(total_rewards):.2f} EUR")
    print(f"Reward max: {np.max(total_rewards):.2f} EUR")
    
    return all_results


def compare_with_optimal(rl_results, optimal_schedule_path):
    """
    Compare les résultats RL avec l'optimiseur.
    """
    print("\n" + "="*80)
    print("COMPARAISON AVEC OPTIMISEUR")
    print("="*80)
    
    if not os.path.exists(optimal_schedule_path):
        print("⚠️  Fichier optimiseur introuvable, skip comparaison")
        return None
    
    # Charger schedules optimaux
    optimal_df = pd.read_csv(optimal_schedule_path)
    optimal_df['date'] = pd.to_datetime(optimal_df['datetime']).dt.date
    
    comparison = []
    
    for result in rl_results:
        date = result['date']
        
        # Trouver jour correspondant
        optimal_day = optimal_df[optimal_df['date'] == date]
        
        if len(optimal_day) == 0:
            continue
        
        # Revenue RL
        rl_revenue = result['total_reward']
        
        # Revenue Optimal (calculer depuis schedule)
        # Revenue = sum(price × power × dt)
        optimal_powers = optimal_day['power_kw'].values
        prices = result['prices']
        dt = 0.25  # 15 min
        
        optimal_revenue = 0
        for i in range(len(optimal_powers)):
            if i < len(prices):
                power = optimal_powers[i]
                price = prices[i]
                
                if power > 0:  # Charge
                    cost = -(price * power * dt / 1000) / 0.95
                else:  # Décharge
                    cost = -(price * power * dt / 1000) * 0.95
                
                optimal_revenue += cost
        
        comparison.append({
            'date': date,
            'rl_revenue': rl_revenue,
            'optimal_revenue': optimal_revenue,
            'ratio': rl_revenue / optimal_revenue if optimal_revenue != 0 else 0
        })
    
    if comparison:
        comp_df = pd.DataFrame(comparison)
        
        print(f"\nJours comparés: {len(comp_df)}")
        print(f"\nRevenue moyen:")
        print(f"  RL: {comp_df['rl_revenue'].mean():.2f} EUR/jour")
        print(f"  Optimal: {comp_df['optimal_revenue'].mean():.2f} EUR/jour")
        print(f"  Ratio: {comp_df['ratio'].mean():.1%}")
        
        print(f"\nDistribution ratio:")
        print(f"  Min: {comp_df['ratio'].min():.1%}")
        print(f"  25%: {comp_df['ratio'].quantile(0.25):.1%}")
        print(f"  50%: {comp_df['ratio'].quantile(0.50):.1%}")
        print(f"  75%: {comp_df['ratio'].quantile(0.75):.1%}")
        print(f"  Max: {comp_df['ratio'].max():.1%}")
        
        return comp_df
    
    return None


def plot_episode_results(results, save_path=None):
    """
    Visualise les résultats d'un épisode.
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    
    timesteps = results['timesteps']
    hours = timesteps / 4  # Convertir en heures
    
    # 1. Prix
    axes[0].plot(hours, results['prices'], 'b-', linewidth=2)
    axes[0].set_ylabel('Prix (EUR/MWh)', fontsize=12)
    axes[0].set_title(f"Épisode: {results['date']}", fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # 2. Puissance
    colors = ['green' if p > 0 else 'red' if p < 0 else 'gray' for p in results['powers']]
    axes[1].bar(hours, results['powers'], width=0.2, color=colors, alpha=0.7)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].set_ylabel('Puissance (kW)', fontsize=12)
    axes[1].set_ylim(-1000, 1000)
    axes[1].grid(True, alpha=0.3)
    
    # 3. SOC
    axes[2].plot(hours, results['socs'] * 100, 'purple', linewidth=2)
    axes[2].axhline(y=20, color='red', linestyle='--', label='SOC min (20%)')
    axes[2].axhline(y=80, color='red', linestyle='--', label='SOC max (80%)')
    axes[2].fill_between(hours, 20, 80, alpha=0.1, color='green')
    axes[2].set_ylabel('SOC (%)', fontsize=12)
    axes[2].set_ylim(0, 100)
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)
    
    # 4. Reward cumulatif
    cumulative_reward = np.cumsum(results['rewards'])
    axes[3].plot(hours, cumulative_reward, 'orange', linewidth=2)
    axes[3].set_ylabel('Reward Cumulatif (EUR)', fontsize=12)
    axes[3].set_xlabel('Heure de la journée', fontsize=12)
    axes[3].grid(True, alpha=0.3)
    
    # Ajouter reward total
    axes[3].text(0.02, 0.95, f"Total: {results['total_reward']:.2f} EUR",
                 transform=axes[3].transAxes,
                 fontsize=12, fontweight='bold',
                 verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Graphique sauvegardé: {save_path}")
    
    plt.show()


def plot_comparison(comparison_df, save_path=None):
    """
    Visualise la comparaison RL vs Optimal.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Revenues comparés
    x = range(len(comparison_df))
    axes[0, 0].plot(x, comparison_df['optimal_revenue'], 'b-o', label='Optimal', linewidth=2)
    axes[0, 0].plot(x, comparison_df['rl_revenue'], 'r-s', label='RL Agent', linewidth=2)
    axes[0, 0].set_xlabel('Épisode')
    axes[0, 0].set_ylabel('Revenue (EUR)')
    axes[0, 0].set_title('Revenue: RL vs Optimal')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Ratio distribution
    axes[0, 1].hist(comparison_df['ratio'] * 100, bins=20, color='green', alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(x=100, color='red', linestyle='--', linewidth=2, label='100% (optimal)')
    axes[0, 1].axvline(x=comparison_df['ratio'].mean() * 100, color='blue', linestyle='--', linewidth=2, 
                       label=f"Moyenne: {comparison_df['ratio'].mean():.1%}")
    axes[0, 1].set_xlabel('Ratio RL/Optimal (%)')
    axes[0, 1].set_ylabel('Nombre d\'épisodes')
    axes[0, 1].set_title('Distribution du Ratio')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Scatter plot
    axes[1, 0].scatter(comparison_df['optimal_revenue'], comparison_df['rl_revenue'], 
                      s=100, alpha=0.6, c=comparison_df['ratio'], cmap='RdYlGn', vmin=0.7, vmax=1.0)
    
    # Ligne y=x (perfection)
    max_val = max(comparison_df['optimal_revenue'].max(), comparison_df['rl_revenue'].max())
    min_val = min(comparison_df['optimal_revenue'].min(), comparison_df['rl_revenue'].min())
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='y=x (perfect)')
    
    axes[1, 0].set_xlabel('Revenue Optimal (EUR)')
    axes[1, 0].set_ylabel('Revenue RL (EUR)')
    axes[1, 0].set_title('Scatter: RL vs Optimal')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    plt.colorbar(axes[1, 0].collections[0], ax=axes[1, 0], label='Ratio')
    
    # 4. Stats texte
    axes[1, 1].axis('off')
    stats_text = f"""
STATISTIQUES COMPARAISON

Nombre d'épisodes: {len(comparison_df)}

REVENUE MOYEN:
  Optimal: {comparison_df['optimal_revenue'].mean():.2f} EUR/jour
  RL Agent: {comparison_df['rl_revenue'].mean():.2f} EUR/jour

RATIO RL/OPTIMAL:
  Moyen: {comparison_df['ratio'].mean():.1%}
  Médiane: {comparison_df['ratio'].median():.1%}
  Min: {comparison_df['ratio'].min():.1%}
  Max: {comparison_df['ratio'].max():.1%}

ÉVALUATION:
  {get_performance_rating(comparison_df['ratio'].mean())}
    """
    
    axes[1, 1].text(0.1, 0.9, stats_text, transform=axes[1, 1].transAxes,
                    fontsize=11, verticalalignment='top',
                    family='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Graphique sauvegardé: {save_path}")
    
    plt.show()


def get_performance_rating(ratio):
    """Évalue la performance."""
    if ratio >= 0.95:
        return "⭐⭐⭐⭐⭐ EXCELLENT!"
    elif ratio >= 0.90:
        return "⭐⭐⭐⭐ TRÈS BON"
    elif ratio >= 0.85:
        return "⭐⭐⭐ BON"
    elif ratio >= 0.80:
        return "⭐⭐ ACCEPTABLE"
    else:
        return "⭐ À AMÉLIORER"


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """
    Fonction principale de test.
    """
    print("="*80)
    print("TEST MODÈLE RL BESS")
    print("="*80)
    
    # 1. Vérifier que le modèle existe
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ ERREUR: Modèle introuvable: {MODEL_PATH}")
        print("\n💡 Vous devez d'abord entraîner le modèle avec:")
        print("   python train_rl_agent.py")
        return
    
    print(f"\n📁 Modèle: {MODEL_PATH}")
    print(f"📁 Données: {CSV_PATH}")
    
    # 2. Charger modèle
    print("\n[1/5] Chargement du modèle...")
    try:
        model = PPO.load(MODEL_PATH)
        print("✓ Modèle PPO chargé")
    except:
        try:
            model = SAC.load(MODEL_PATH)
            print("✓ Modèle SAC chargé")
        except Exception as e:
            print(f"❌ Erreur chargement modèle: {e}")
            return
    
    # 3. Créer environnement
    print("\n[2/5] Création environnement...")
    env = create_bess_env(CSV_PATH)
    
    # 4. Test sur 1 épisode (détaillé)
    print("\n[3/5] Test détaillé sur 1 épisode...")
    single_result = test_single_episode(model, env, render=True)
    
    # Plot
    plot_episode_results(single_result, save_path="test_episode_detailed.png")
    
    # 5. Test sur plusieurs épisodes
    print("\n[4/5] Test sur plusieurs épisodes...")
    all_results = test_multiple_episodes(model, env, n_episodes=N_TEST_EPISODES)
    
    # 6. Comparaison avec optimal
    print("\n[5/5] Comparaison avec optimiseur...")
    comparison = compare_with_optimal(all_results, OPTIMAL_SCHEDULE)
    
    if comparison is not None:
        plot_comparison(comparison, save_path="test_comparison.png")
    
    print("\n" + "="*80)
    print("✅ TEST TERMINÉ!")
    print("="*80)
    print("\n📊 Graphiques générés:")
    print("   - test_episode_detailed.png (détail 1 épisode)")
    if comparison is not None:
        print("   - test_comparison.png (comparaison RL vs Optimal)")


if __name__ == "__main__":
    main()