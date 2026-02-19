#!/usr/bin/env python3
"""
bess_environment.py

Environnement OpenAI Gym pour optimisation BESS avec RL.
Chaque jour = 1 épisode de 96 timesteps (15 minutes).
"""

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Optional

# ═══════════════════════════════════════════════════════════════════════════════
# PARAMÈTRES BATTERIE
# ═══════════════════════════════════════════════════════════════════════════════

BATTERY_CAPACITY = 900  # kWh
MAX_POWER = 900  # kW
SOC_MIN = 0.20  # 20%
SOC_MAX = 0.80  # 80%
SOC_INIT = 0.50  # 50% initial
EFFICIENCY_CHARGE = 0.95
EFFICIENCY_DISCHARGE = 0.95
TIMESTEPS_PER_DAY = 96
DT = 0.25  # 15 minutes = 0.25h

# Pénalités
PENALTY_SOC_VIOLATION = 1000.0  # Grosse pénalité si SOC hors limites
PENALTY_POWER_VIOLATION = 500.0  # Pénalité si power > max


# ═══════════════════════════════════════════════════════════════════════════════
# ENVIRONNEMENT GYM
# ═══════════════════════════════════════════════════════════════════════════════

class BESSEnvironment(gym.Env):
    """
    Environnement pour optimisation batterie BESS.
    
    State:
        - SOC actuel [0, 1]
        - Timestep dans la journée [0, 95]
        - Prix actuel (normalisé)
        - Load forecast (normalisé)
        - Wind forecast (normalisé)
        - Solar forecast (normalisé)
        - Prix passés (3 derniers timesteps)
        - Heure de la journée (sin/cos encoding)
    
    Action:
        - Power continu [-1, 1]
          -1 = décharge max (-900 kW)
          0 = idle
          +1 = charge max (+900 kW)
    
    Reward:
        - Revenue: prix × power (positif si décharge, négatif si charge)
        - Pénalités si contraintes violées
    """
    
    metadata = {'render.modes': ['human']}
    
    def __init__(self, data_df: pd.DataFrame, episode_length: int = TIMESTEPS_PER_DAY):
        """
        Args:
            data_df: DataFrame avec colonnes:
                - datetime, price, load_forecast, wind_onshore_forecast, 
                  wind_offshore_forecast, solar_forecast
            episode_length: Nombre de timesteps par épisode (96 = 1 jour)
        """
        super(BESSEnvironment, self).__init__()
        
        self.data_df = data_df.copy()
        self.episode_length = episode_length
        
        # Normaliser les données
        self._normalize_data()
        
        # Diviser en épisodes (chaque jour)
        self._create_episodes()
        
        # État initial
        self.current_episode_idx = 0
        self.current_timestep = 0
        self.soc = SOC_INIT
        self.cumulative_reward = 0.0
        self.episode_history = []
        
        # Spaces
        # State: [SOC, timestep_normalized, price, load, wind_on, wind_off, solar, 
        #         price_lag1, price_lag2, price_lag3, hour_sin, hour_cos]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(12,),
            dtype=np.float32
        )
        
        # Action: power continu [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32
        )
    
    def _normalize_data(self):
        """Normalise les features entre 0 et 1."""
        
        # Prix
        self.price_max = self.data_df['price'].max()
        self.price_min = self.data_df['price'].min()
        self.data_df['price_norm'] = (self.data_df['price'] - self.price_min) / (self.price_max - self.price_min)
        
        # Load
        if 'load_forecast' in self.data_df.columns:
            self.load_max = self.data_df['load_forecast'].max()
            self.data_df['load_norm'] = self.data_df['load_forecast'] / self.load_max
        else:
            self.data_df['load_norm'] = 0.5
        
        # Wind Onshore
        if 'wind_onshore_forecast' in self.data_df.columns:
            self.wind_on_max = self.data_df['wind_onshore_forecast'].max()
            self.data_df['wind_on_norm'] = self.data_df['wind_onshore_forecast'] / self.wind_on_max
        else:
            self.data_df['wind_on_norm'] = 0.5
        
        # Wind Offshore
        if 'wind_offshore_forecast' in self.data_df.columns:
            self.wind_off_max = self.data_df['wind_offshore_forecast'].max()
            self.data_df['wind_off_norm'] = self.data_df['wind_offshore_forecast'] / self.wind_off_max
        else:
            self.data_df['wind_off_norm'] = 0.5
        
        # Solar
        if 'solar_forecast' in self.data_df.columns:
            self.solar_max = self.data_df['solar_forecast'].max()
            self.data_df['solar_norm'] = self.data_df['solar_forecast'] / self.solar_max
        else:
            self.data_df['solar_norm'] = 0.5
        
        print(f"[ENV] Données normalisées:")
        print(f"   Prix: {self.price_min:.2f} - {self.price_max:.2f} EUR/MWh")
        if 'load_forecast' in self.data_df.columns:
            print(f"   Load max: {self.load_max:.0f} MW")
        if 'wind_onshore_forecast' in self.data_df.columns:
            print(f"   Wind Onshore max: {self.wind_on_max:.0f} MW")
        if 'solar_forecast' in self.data_df.columns:
            print(f"   Solar max: {self.solar_max:.0f} MW")
    
    def _create_episodes(self):
        """Divise les données en épisodes (1 jour = 1 épisode)."""
        
        self.data_df['date'] = pd.to_datetime(self.data_df['datetime']).dt.date
        self.dates = self.data_df['date'].unique()
        
        self.episodes = []
        for date in self.dates:
            day_data = self.data_df[self.data_df['date'] == date].reset_index(drop=True)
            
            # Vérifier qu'on a bien 96 timesteps
            if len(day_data) == self.episode_length:
                self.episodes.append(day_data)
        
        print(f"[ENV] {len(self.episodes)} épisodes créés (jours complets)")
    
    def _get_observation(self) -> np.ndarray:
        """
        Construit l'état observé à l'instant t.
        
        Returns:
            Array de 12 features normalisées
        """
        episode_data = self.episodes[self.current_episode_idx]
        current_data = episode_data.iloc[self.current_timestep]
        
        # Features principales
        soc_norm = self.soc  # Déjà entre 0 et 1
        timestep_norm = self.current_timestep / (self.episode_length - 1)
        price_norm = current_data['price_norm']
        load_norm = current_data['load_norm']
        wind_on_norm = current_data['wind_on_norm']
        wind_off_norm = current_data['wind_off_norm']
        solar_norm = current_data['solar_norm']
        
        # Prix passés (lags)
        if self.current_timestep >= 1:
            price_lag1 = episode_data.iloc[self.current_timestep - 1]['price_norm']
        else:
            price_lag1 = price_norm
        
        if self.current_timestep >= 2:
            price_lag2 = episode_data.iloc[self.current_timestep - 2]['price_norm']
        else:
            price_lag2 = price_norm
        
        if self.current_timestep >= 3:
            price_lag3 = episode_data.iloc[self.current_timestep - 3]['price_norm']
        else:
            price_lag3 = price_norm
        
        # Encoding temporel (sin/cos pour heure)
        hour = current_data['hour'] if 'hour' in current_data else self.current_timestep // 4
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        
        # Normaliser sin/cos à [0, 1]
        hour_sin = (hour_sin + 1) / 2
        hour_cos = (hour_cos + 1) / 2
        
        obs = np.array([
            soc_norm,
            timestep_norm,
            price_norm,
            load_norm,
            wind_on_norm,
            wind_off_norm,
            solar_norm,
            price_lag1,
            price_lag2,
            price_lag3,
            hour_sin,
            hour_cos
        ], dtype=np.float32)
        
        return obs
    
    def _calculate_reward(self, action, price, soc_next, power_kw, is_terminal):
        """
        Reward réaliste avec 5 composants.
        """
        dt = 0.25  # 15 min
        efficiency = 0.95
        
        # ═══════════════════════════════════════════════════════════════════
        # 5️⃣ REWARD MARCHÉ (objectif principal)
        # ═══════════════════════════════════════════════════════════════════
        # Convention: power > 0 = charge, power < 0 = décharge
        # Reward = - (coût électricité)
        
        if power_kw > 0:  # Charge
            # Coût = prix × énergie / efficacité
            electricity_cost = (price * power_kw * dt / 1000) / efficiency
            market_reward = -electricity_cost  # Négatif (coût)
        else:  # Décharge
            # Revenue = prix × énergie × efficacité  
            electricity_revenue = -(price * power_kw * dt / 1000) * efficiency
            market_reward = electricity_revenue  # Positif (revenue)
        
        reward = market_reward
        
        # ═══════════════════════════════════════════════════════════════════
        # 3️⃣ COÛT DE CYCLAGE
        # ═══════════════════════════════════════════════════════════════════
        # Pénalise mouvements inutiles, représente usure
        reward -= 0.01 * abs(power_kw)
        
        # ═══════════════════════════════════════════════════════════════════
        # 2️⃣ PÉNALITÉ SOC BAS
        # ═══════════════════════════════════════════════════════════════════
        # Empêche stratégie "rester à 20%"
        if soc_next < 0.25:
            reward -= 50.0
        
        # ═══════════════════════════════════════════════════════════════════
        # PÉNALITÉ VIOLATIONS SOC
        # ═══════════════════════════════════════════════════════════════════
        if soc_next < 0.20:
            reward -= 1000.0 * (0.20 - soc_next) * 100
        
        if soc_next > 0.80:
            reward -= 1000.0 * (soc_next - 0.80) * 100
        
        # ═══════════════════════════════════════════════════════════════════
        # 1️⃣ PÉNALITÉ TERMINALE (fermeture du cycle)
        # ═══════════════════════════════════════════════════════════════════
        # Force SOC final = SOC initial
        if is_terminal:
            soc_deviation = abs(soc_next - self.soc_initial)
            reward -= 1000.0 * soc_deviation
        
        return reward
    
    def step(self, action):
        # Clip action [-1, 1]
        action = np.clip(action, -1.0, 1.0)[0]
        
        # Convertir en power (kW)
        power_kw = action * 900  # MAX_POWER = 900 kW
        
        # ═══════════════════════════════════════════════════════════════════
        # 4️⃣ CONTRAINTE PHYSIQUE (AVANT calcul SOC)
        # ═══════════════════════════════════════════════════════════════════
        if self.soc <= 0.20 and power_kw < 0:  # SOC_MIN = 20%
            power_kw = 0.0  # Empêche décharge
        
        if self.soc >= 0.80 and power_kw > 0:  # SOC_MAX = 80%
            power_kw = 0.0  # Empêche charge
        
        # Calculer nouveau SOC
        dt = 0.25  # 15 min = 0.25h
        capacity = 900  # kWh
        efficiency = 0.95
        
        if power_kw > 0:  # Charge
            energy_change = (power_kw * dt / capacity) * efficiency
        else:  # Décharge
            energy_change = (power_kw * dt / capacity) / efficiency
        
        soc_next = self.soc + energy_change
        soc_next = np.clip(soc_next, 0.20, 0.80)  # Sécurité
        
        # Récupérer prix
        price = self.episodes[self.current_episode_idx].iloc[self.current_timestep]['price']
        
        # Avancer timestep
        self.current_timestep += 1
        
        # Épisode terminé?
        terminated = (self.current_timestep >= 96)
        
        # ═══════════════════════════════════════════════════════════════════
        # Calculer reward
        # ═══════════════════════════════════════════════════════════════════
        reward = self._calculate_reward(action, price, soc_next, power_kw, terminated)
        
        # Mettre à jour état
        self.soc = soc_next
        self.cumulative_reward += reward
        
        # Nouvelle observation
        obs = self._get_observation() if not terminated else np.zeros(12, dtype=np.float32)
        
        info = {
            'soc': self.soc,
            'power_kw': power_kw,
            'cumulative_reward': self.cumulative_reward,
            'timestep': self.current_timestep - 1
        }
        
        return obs, reward, terminated, False, info
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Sélectionner épisode
        if options and 'episode_idx' in options:
            self.current_episode_idx = options['episode_idx']
        else:
            self.current_episode_idx = np.random.randint(0, len(self.episodes))
        
        # Reset état
        self.current_timestep = 0
        self.soc = 0.5  # SOC_INIT = 50%
        self.soc_initial = self.soc  # ← STOCKER POUR PÉNALITÉ TERMINALE
        self.cumulative_reward = 0.0
        self.episode_history = []
        
        obs = self._get_observation()
        info = {'episode_idx': self.current_episode_idx}
        
        return obs, info
        
    def render(self, mode='human'):
        """Affiche l'état actuel (optionnel)."""
        if mode == 'human':
            print(f"Timestep: {self.current_timestep}/{self.episode_length}, "
                  f"SOC: {self.soc:.2%}, "
                  f"Cumulative Reward: {self.cumulative_reward:.2f}")
    
    def get_episode_summary(self) -> Dict:
        """Retourne un résumé de l'épisode terminé."""
        if not self.episode_history:
            return {}
        
        history_df = pd.DataFrame(self.episode_history)
        
        return {
            'total_revenue': self.cumulative_reward,
            'total_energy_charged': history_df[history_df['power_kw'] > 0]['power_kw'].sum() * DT,
            'total_energy_discharged': abs(history_df[history_df['power_kw'] < 0]['power_kw'].sum()) * DT,
            'num_charges': (history_df['power_kw'] > 10).sum(),
            'num_discharges': (history_df['power_kw'] < -10).sum(),
            'avg_soc': history_df['soc'].mean(),
            'min_soc': history_df['soc'].min(),
            'max_soc': history_df['soc'].max(),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# FONCTION HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def create_bess_env(csv_path: str) -> BESSEnvironment:
    """
    Créée l'environnement BESS depuis un fichier CSV.
    
    Args:
        csv_path: Chemin vers prices_with_forecasts_ML.csv
    
    Returns:
        BESSEnvironment
    """
    print(f"[ENV] Chargement des données: {csv_path}")
    
    df = pd.read_csv(csv_path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    
    print(f"[ENV] {len(df):,} enregistrements chargés")
    print(f"[ENV] Période: {df['datetime'].min()} à {df['datetime'].max()}")
    
    # Créer environnement
    env = BESSEnvironment(df)
    
    print(f"[ENV] Environnement créé:")
    print(f"   Observation space: {env.observation_space}")
    print(f"   Action space: {env.action_space}")
    print(f"   Nombre d'épisodes: {len(env.episodes)}")
    
    return env


# ═══════════════════════════════════════════════════════════════════════════════
# TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    
    # Exemple d'utilisation
    CSV_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_with_forecasts_ML.csv"
    
    print("="*80)
    print("TEST ENVIRONNEMENT BESS")
    print("="*80)
    
    # Créer environnement
    env = create_bess_env(CSV_PATH)
    
    # Test: épisode aléatoire
    print("\n" + "="*80)
    print("TEST: ÉPISODE ALÉATOIRE")
    print("="*80)
    
    obs, info = env.reset()
    print(f"\nÉpisode: {info['episode_idx']}, Date: {info['date']}")
    print(f"Observation initiale shape: {obs.shape}")
    print(f"Observation: {obs}")
    
    # Faire quelques steps avec actions aléatoires
    print("\n10 premiers timesteps avec actions aléatoires:")
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        print(f"  Step {i+1}: action={action[0]:+.2f}, "
              f"power={info['power_kw']:+7.1f} kW, "
              f"SOC={info['soc']:.1%}, "
              f"reward={reward:+8.2f}")
        
        if terminated:
            break
    
    # Terminer l'épisode
    print("\nTerminer l'épisode...")
    while not terminated:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
    
    # Résumé
    summary = env.get_episode_summary()
    print("\n" + "="*80)
    print("RÉSUMÉ ÉPISODE")
    print("="*80)
    for key, value in summary.items():
        print(f"  {key}: {value:.2f}")
    
    print("\n✅ Test terminé!")