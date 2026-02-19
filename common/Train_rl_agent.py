#!/usr/bin/env python3
"""
train_rl_agent.py

Entraîne un agent RL (PPO) pour optimiser le scheduling BESS.
"""

import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
import matplotlib.pyplot as plt
from datetime import datetime
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Bess_environment import create_bess_env, BESSEnvironment

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Données
CSV_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_with_forecasts_ML.csv"

# Entraînement
ALGORITHM = "PPO"  # "PPO" ou "SAC"
TOTAL_TIMESTEPS = 1_000_000  # Nombre total de steps d'entraînement
LEARNING_RATE = 3e-4
N_STEPS = 2048  # Steps avant update (pour PPO)
BATCH_SIZE = 64
N_EPOCHS = 10
GAMMA = 0.99  # Discount factor

# Sauvegarde
MODEL_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\models"
LOG_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\logs"
SAVE_FREQ = 10000  # Sauvegarder tous les X steps

# ═══════════════════════════════════════════════════════════════════════════════
# CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════════

class RewardLoggerCallback(BaseCallback):
    """
    Callback pour logger les rewards moyens par épisode.
    """
    
    def __init__(self, verbose=0):
        super(RewardLoggerCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_rewards = []
        self.current_length = 0
    
    def _on_step(self) -> bool:
        # Récupérer rewards
        rewards = self.locals.get('rewards')
        dones = self.locals.get('dones')
        
        if rewards is not None:
            self.current_rewards.extend(rewards)
            self.current_length += 1
            
            # Épisode terminé?
            if dones is not None and np.any(dones):
                episode_reward = sum(self.current_rewards)
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(self.current_length)
                
                # Log
                if len(self.episode_rewards) % 10 == 0:
                    avg_reward = np.mean(self.episode_rewards[-100:])
                    print(f"Épisodes: {len(self.episode_rewards)}, "
                          f"Avg Reward (100 derniers): {avg_reward:.2f}")
                
                # Reset
                self.current_rewards = []
                self.current_length = 0
        
        return True
    
    def get_stats(self):
        """Retourne les statistiques d'entraînement."""
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'mean_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0,
            'std_reward': np.std(self.episode_rewards) if self.episode_rewards else 0,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# FONCTIONS PRINCIPALES
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_environment(csv_path: str):
    """
    Prépare l'environnement pour entraînement.
    """
    print("="*80)
    print("PRÉPARATION ENVIRONNEMENT")
    print("="*80)
    
    # Créer environnement
    env = create_bess_env(csv_path)
    
    # Wrapper Monitor pour logging
    env = Monitor(env)
    
    # Vectoriser (pour accélération)
    env = DummyVecEnv([lambda: env])
    
    return env


def create_model(env, algorithm="PPO"):
    """
    Créée le modèle RL.
    
    Args:
        env: Environnement vectorisé
        algorithm: "PPO" ou "SAC"
    
    Returns:
        Modèle Stable-Baselines3
    """
    print("\n" + "="*80)
    print(f"CRÉATION MODÈLE {algorithm}")
    print("="*80)
    
    if algorithm == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=LEARNING_RATE,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=N_EPOCHS,
            gamma=GAMMA,
            verbose=1,
            tensorboard_log=LOG_DIR
        )
    
    elif algorithm == "SAC":
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=LEARNING_RATE,
            buffer_size=100000,
            batch_size=BATCH_SIZE,
            gamma=GAMMA,
            verbose=1,
            tensorboard_log=LOG_DIR
        )
    
    else:
        raise ValueError(f"Algorithm {algorithm} non supporté. Utilisez 'PPO' ou 'SAC'.")
    
    print(f"\n✓ Modèle {algorithm} créé")
    print(f"   Policy: MlpPolicy")
    print(f"   Learning rate: {LEARNING_RATE}")
    print(f"   Gamma: {GAMMA}")
    
    return model


def train_model(model, total_timesteps, model_dir, log_dir):
    """
    Entraîne le modèle.
    
    Args:
        model: Modèle SB3
        total_timesteps: Nombre de steps d'entraînement
        model_dir: Dossier pour sauvegarder modèles
        log_dir: Dossier pour logs
    """
    print("\n" + "="*80)
    print("ENTRAÎNEMENT")
    print("="*80)
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Sauvegarde: {model_dir}")
    
    # Créer dossiers
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Callbacks
    reward_logger = RewardLoggerCallback()
    
    checkpoint_callback = CheckpointCallback(
        save_freq=SAVE_FREQ,
        save_path=model_dir,
        name_prefix="bess_model"
    )
    
    # Entraîner
    print("\n🚀 Démarrage entraînement...\n")
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=[reward_logger, checkpoint_callback],
        progress_bar=True
    )
    
    print("\n✓ Entraînement terminé!")
    
    # Sauvegarder modèle final
    final_model_path = os.path.join(model_dir, "bess_model_final")
    model.save(final_model_path)
    print(f"✓ Modèle final sauvegardé: {final_model_path}")
    
    # Statistiques
    stats = reward_logger.get_stats()
    print(f"\n📊 Statistiques entraînement:")
    print(f"   Épisodes: {len(stats['episode_rewards'])}")
    print(f"   Reward moyen: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
    
    return model, stats


def plot_training_stats(stats, save_path=None):
    """
    Affiche les statistiques d'entraînement.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Rewards
    axes[0].plot(stats['episode_rewards'], alpha=0.3, label='Reward par épisode')
    
    # Moving average
    window = 100
    if len(stats['episode_rewards']) >= window:
        moving_avg = pd.Series(stats['episode_rewards']).rolling(window).mean()
        axes[0].plot(moving_avg, linewidth=2, label=f'Moyenne mobile ({window})')
    
    axes[0].set_xlabel('Épisode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Rewards pendant Entraînement')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Lengths
    axes[1].plot(stats['episode_lengths'], alpha=0.6)
    axes[1].set_xlabel('Épisode')
    axes[1].set_ylabel('Longueur (timesteps)')
    axes[1].set_title('Longueur des Épisodes')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Graphique sauvegardé: {save_path}")
    
    plt.show()


def evaluate_model(model, env, n_episodes=10):
    """
    Évalue le modèle sur plusieurs épisodes.
    """
    print("\n" + "="*80)
    print("ÉVALUATION")
    print("="*80)
    
    episode_rewards = []
    episode_summaries = []
    
    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_reward += reward[0]
        
        episode_rewards.append(episode_reward)
        
        # Récupérer summary (si disponible)
        if hasattr(env.envs[0], 'get_episode_summary'):
            summary = env.envs[0].get_episode_summary()
            episode_summaries.append(summary)
            
            print(f"Épisode {ep+1}/{n_episodes}: "
                  f"Reward={episode_reward:.2f}, "
                  f"Revenue={summary.get('total_revenue', 0):.2f}")
    
    print(f"\n📊 Résultats ({n_episodes} épisodes):")
    print(f"   Reward moyen: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    
    if episode_summaries:
        avg_revenue = np.mean([s.get('total_revenue', 0) for s in episode_summaries])
        print(f"   Revenue moyen: {avg_revenue:.2f} EUR/jour")
    
    return episode_rewards, episode_summaries


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """
    Fonction principale d'entraînement.
    """
    print("\n" + "="*80)
    print("ENTRAÎNEMENT RL AGENT BESS")
    print("="*80)
    print(f"\nAlgorithme: {ALGORITHM}")
    print(f"Dataset: {CSV_PATH}")
    print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
    
    # 1. Préparer environnement
    env = prepare_environment(CSV_PATH)
    
    # 2. Créer modèle
    model = create_model(env, algorithm=ALGORITHM)
    
    # 3. Entraîner
    model, stats = train_model(
        model,
        total_timesteps=TOTAL_TIMESTEPS,
        model_dir=MODEL_DIR,
        log_dir=LOG_DIR
    )
    
    # 4. Plot stats
    plot_path = os.path.join(MODEL_DIR, f"training_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    plot_training_stats(stats, save_path=plot_path)
    
    # 5. Évaluation finale
    eval_rewards, eval_summaries = evaluate_model(model, env, n_episodes=20)
    
    print("\n" + "="*80)
    print("✅ ENTRAÎNEMENT COMPLET!")
    print("="*80)
    print(f"\n📁 Modèle sauvegardé: {MODEL_DIR}")
    print(f"📁 Logs TensorBoard: {LOG_DIR}")
    print(f"\n💡 Pour visualiser avec TensorBoard:")
    print(f"   tensorboard --logdir {LOG_DIR}")


if __name__ == "__main__":
    main()