# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: common/mpc_controllers_advanced.py
# DESCRIPTION: Contrôleurs MPC Avancés - Horizon adaptatif, Hybride, Robuste
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
from typing import Dict, Optional, List
from datetime import datetime
from common.optimizer_advanced import AdvancedMPCOptimizer, RobustMPCOptimizer

class BaseMPCController:
    """Classe de base pour les contrôleurs MPC."""
    
    def __init__(self, name: str = "BaseMPC"):
        self.name = name
        self.previous_power = 0.0
        self.history = []
    
    def decide(self, state: Dict) -> float:
        """Retourne la décision de puissance."""
        raise NotImplementedError
    
    def reset(self):
        """Reset le contrôleur."""
        self.previous_power = 0.0
        self.history = []


class AdaptiveHorizonMPC(BaseMPCController):
    """
    MPC avec horizon adaptatif.
    
    L'horizon s'adapte en fonction de:
    - L'heure (nuit → h=24, journée → h=12)
    - La volatilité des prix (haute → h=6)
    - Le SOC (extrêmes → h plus court)
    
    Règles:
    - Nuit (22h-6h): h = 24 (anticiper le lendemain)
    - Journée (6h-22h): h = 12 (réactivité)
    - Volatilité > threshold: h = 6 (prudence)
    """
    
    def __init__(self,
                 h_night: int = 24,
                 h_day: int = 12,
                 h_volatile: int = 6,
                 volatility_threshold: float = 0.15,
                 **optimizer_kwargs):
        
        super().__init__(name="AdaptiveHorizonMPC")
        
        self.h_night = h_night
        self.h_day = h_day
        self.h_volatile = h_volatile
        self.volatility_threshold = volatility_threshold
        
        self.optimizer = AdvancedMPCOptimizer(**optimizer_kwargs)
    
    def _get_adaptive_horizon(self, state: Dict) -> int:
        """Détermine l'horizon optimal."""
        
        # Heure actuelle
        t = state.get('t', 0)
        hour = (t * 0.25) % 24  # Convertir en heures
        
        # Prix restants
        prices = state.get('prices_DA_remaining', [])
        if len(prices) < 4:
            return min(self.h_volatile, len(prices))
        
        # Calculer la volatilité
        price_std = np.std(prices[:24]) if len(prices) >= 24 else np.std(prices)
        price_mean = np.mean(prices[:24]) if len(prices) >= 24 else np.mean(prices)
        volatility = price_std / max(price_mean, 1)
        
        # SOC actuel
        soc = state.get('soc', 0.5)
        
        # Décision horizon
        if volatility > self.volatility_threshold:
            # Haute volatilité → prudent
            h = self.h_volatile
        elif 22 <= hour or hour < 6:
            # Nuit → anticiper
            h = self.h_night
        else:
            # Journée → réactif
            h = self.h_day
        
        # Ajuster si SOC extrême
        if soc < 0.15 or soc > 0.85:
            h = min(h, self.h_day)
        
        # Ne pas dépasser les prix disponibles
        h = min(h, len(prices))
        
        return max(h, 4)  # Minimum 4 pas (1h)
    
    def decide(self, state: Dict) -> float:
        """Décision avec horizon adaptatif."""
        
        if state is None:
            return 0.0
        
        # Déterminer l'horizon
        horizon = self._get_adaptive_horizon(state)
        
        # Prix et SOC
        prices = state.get('prices_DA_remaining', [])[:horizon]
        soc = state.get('soc', 0.5)
        
        if len(prices) < 2:
            return 0.0
        
        # Stats prix pour filtrage
        price_stats = {
            'p20': np.percentile(prices, 20),
            'p80': np.percentile(prices, 80),
            'mean': np.mean(prices),
            'std': max(np.std(prices), 1.0)
        }
        
        # Optimiser
        try:
            result = self.optimizer.optimize(
                prices,
                soc_init=soc,
                previous_power=self.previous_power,
                price_stats=price_stats
            )
            
            action = float(result['power'][0])
            
        except Exception as e:
            action = 0.0
        
        self.previous_power = action
        self.history.append({'horizon': horizon, 'action': action})
        
        return action


class HybridRulesMPC(BaseMPCController):
    """
    MPC Hybride: MPC + Règles d'arbitrage.
    
    Le MPC décide QUAND trader.
    Les règles décident SI ça vaut le coup.
    
    Règles de filtrage:
    - Ne charger que si prix < percentile_20(jour)
    - Ne décharger que si prix > percentile_80(jour)
    - Spread minimum requis
    - SOC safe band respecté
    """
    
    def __init__(self,
                 horizon: int = 24,
                 charge_percentile: float = 20,
                 discharge_percentile: float = 80,
                 min_spread: float = 5.0,
                 soc_safe_low: float = 0.15,
                 soc_safe_high: float = 0.85,
                 **optimizer_kwargs):
        
        super().__init__(name="HybridRulesMPC")
        
        self.horizon = horizon
        self.charge_pct = charge_percentile
        self.discharge_pct = discharge_percentile
        self.min_spread = min_spread
        self.soc_safe_low = soc_safe_low
        self.soc_safe_high = soc_safe_high
        
        self.optimizer = AdvancedMPCOptimizer(
            min_spread=min_spread,
            soc_min=soc_safe_low,
            soc_max=soc_safe_high,
            **optimizer_kwargs
        )
        
        # Cache pour stats journalières
        self.daily_stats = None
        self.last_day = -1
    
    def _update_daily_stats(self, prices_day: np.ndarray):
        """Met à jour les stats du jour."""
        
        self.daily_stats = {
            'p_charge': np.percentile(prices_day, self.charge_pct),
            'p_discharge': np.percentile(prices_day, self.discharge_pct),
            'mean': np.mean(prices_day),
            'std': np.std(prices_day),
            'min': np.min(prices_day),
            'max': np.max(prices_day)
        }
    
    def _apply_rules(self, action: float, state: Dict) -> float:
        """
        Applique les règles de filtrage sur l'action MPC.
        """
        
        price_da = state.get('price_DA', 100)
        price_id = state.get('price_ID', {}).get('mid', price_da)
        soc = state.get('soc', 0.5)
        
        if self.daily_stats is None:
            return action
        
        # Règle 1: SOC safe band
        if soc < self.soc_safe_low and action > 0:
            # SOC trop bas, ne pas décharger
            return min(action, 0)
        
        if soc > self.soc_safe_high and action < 0:
            # SOC trop haut, ne pas charger
            return max(action, 0)
        
        # Règle 2: Filtrage par percentiles
        if action < 0:  # Charge
            if price_da > self.daily_stats['p_charge']:
                # Prix trop élevé pour charger
                return action * 0.3  # Réduire
        
        if action > 0:  # Décharge
            if price_da < self.daily_stats['p_discharge']:
                # Prix trop bas pour décharger
                return action * 0.3  # Réduire
        
        # Règle 3: Spread minimum
        spread = abs(price_da - self.daily_stats['mean'])
        if spread < self.min_spread:
            return action * 0.5
        
        # Règle 4: Bonus si opportunité exceptionnelle
        if price_da < self.daily_stats['min'] * 1.05 and soc < 0.7:
            # Prix très bas → charger plus
            action = min(action - 10, -state.get('max_charge_kw', 50))
        
        if price_da > self.daily_stats['max'] * 0.95 and soc > 0.3:
            # Prix très haut → décharger plus
            action = max(action + 10, state.get('max_discharge_kw', 50))
        
        return action
    
    def decide(self, state: Dict) -> float:
        """Décision hybride MPC + Règles."""
        
        if state is None:
            return 0.0
        
        prices = state.get('prices_DA_remaining', [])
        soc = state.get('soc', 0.5)
        t = state.get('t', 0)
        
        # Mettre à jour les stats journalières si nouveau jour
        day = t // 96
        if day != self.last_day:
            all_prices = state.get('prices_DA_day', prices[:96])
            if len(all_prices) > 0:
                self._update_daily_stats(all_prices)
            self.last_day = day
        
        if len(prices) < 2:
            return 0.0
        
        horizon = min(self.horizon, len(prices))
        
        # Stats pour optimiseur
        price_stats = {
            'p20': np.percentile(prices[:horizon], 20),
            'p80': np.percentile(prices[:horizon], 80),
            'mean': np.mean(prices[:horizon]),
            'std': max(np.std(prices[:horizon]), 1.0)
        }
        
        # Étape 1: MPC décide QUAND
        try:
            result = self.optimizer.optimize(
                prices[:horizon],
                soc_init=soc,
                previous_power=self.previous_power,
                price_stats=price_stats
            )
            
            action_mpc = float(result['power'][0])
            
        except:
            action_mpc = 0.0
        
        # Étape 2: Règles décident SI
        action_final = self._apply_rules(action_mpc, state)
        
        self.previous_power = action_final
        
        return action_final


class RobustMPCController(BaseMPCController):
    """
    MPC Robuste avec scénarios multiples.
    
    Optimise: max E[J] - β * Var(J)
    
    Réduit les gros drawdowns en étant conservateur
    face à l'incertitude des prix.
    """
    
    def __init__(self,
                 horizon: int = 24,
                 n_scenarios: int = 10,
                 beta_risk: float = 0.5,
                 use_worst_case: bool = False,
                 **optimizer_kwargs):
        
        super().__init__(name="RobustMPC")
        
        self.horizon = horizon
        
        self.optimizer = RobustMPCOptimizer(
            n_scenarios=n_scenarios,
            beta_risk=beta_risk,
            use_worst_case=use_worst_case,
            **optimizer_kwargs
        )
    
    def decide(self, state: Dict) -> float:
        """Décision robuste."""
        
        if state is None:
            return 0.0
        
        prices = state.get('prices_DA_remaining', [])
        soc = state.get('soc', 0.5)
        
        if len(prices) < 2:
            return 0.0
        
        horizon = min(self.horizon, len(prices))
        
        # Estimer la volatilité à partir des prix
        volatility = np.std(prices[:horizon]) / max(np.mean(prices[:horizon]), 1)
        
        try:
            result = self.optimizer.optimize_robust(
                prices[:horizon],
                soc_init=soc,
                volatility=volatility
            )
            
            action = float(result['power'][0])
            
        except:
            action = 0.0
        
        self.previous_power = action
        
        return action


class UltimateMPCController(BaseMPCController):
    """
    Contrôleur MPC Ultimate combinant:
    
    1. Horizon adaptatif
    2. Règles d'arbitrage
    3. Optimisation robuste (optionnelle)
    4. Pénalités avancées
    5. Contraintes réalistes
    
    C'est le contrôleur le plus sophistiqué.
    """
    
    def __init__(self,
                 # Horizon adaptatif
                 h_night: int = 24,
                 h_day: int = 12,
                 h_volatile: int = 6,
                 volatility_threshold: float = 0.15,
                 # Règles
                 charge_percentile: float = 25,
                 discharge_percentile: float = 75,
                 min_spread: float = 5.0,
                 # Pénalités
                 lambda_cycling: float = 0.5,
                 lambda_soc_var: float = 1.0,
                 alpha_terminal: float = 50.0,
                 soc_target: float = 0.5,
                 # Contraintes
                 soc_min: float = 0.10,
                 soc_max: float = 0.90,
                 ramp_rate: float = None,
                 # Options
                 use_robust: bool = False,
                 n_scenarios: int = 5,
                 beta_risk: float = 0.3,
                 # Batterie
                 battery_capacity: float = 100,
                 battery_power: float = 50):
        
        super().__init__(name="UltimateMPC")
        
        # Paramètres horizon
        self.h_night = h_night
        self.h_day = h_day
        self.h_volatile = h_volatile
        self.volatility_threshold = volatility_threshold
        
        # Paramètres règles
        self.charge_pct = charge_percentile
        self.discharge_pct = discharge_percentile
        self.min_spread = min_spread
        
        # Contraintes SOC
        self.soc_min = soc_min
        self.soc_max = soc_max
        
        # Options
        self.use_robust = use_robust
        
        # Créer l'optimiseur
        optimizer_kwargs = {
            'battery_capacity': battery_capacity,
            'battery_power': battery_power,
            'lambda_cycling': lambda_cycling,
            'lambda_soc_var': lambda_soc_var,
            'alpha_terminal': alpha_terminal,
            'soc_target': soc_target,
            'soc_min': soc_min,
            'soc_max': soc_max,
            'ramp_rate': ramp_rate,
            'min_spread': min_spread
        }
        
        if use_robust:
            self.optimizer = RobustMPCOptimizer(
                n_scenarios=n_scenarios,
                beta_risk=beta_risk,
                **optimizer_kwargs
            )
        else:
            self.optimizer = AdvancedMPCOptimizer(**optimizer_kwargs)
        
        self.battery_power = battery_power
        
        # Cache
        self.daily_stats = None
        self.last_day = -1
    
    def _get_horizon(self, state: Dict) -> int:
        """Horizon adaptatif."""
        
        t = state.get('t', 0)
        hour = (t * 0.25) % 24
        prices = state.get('prices_DA_remaining', [])
        
        if len(prices) < 4:
            return max(len(prices), 1)
        
        # Volatilité
        price_std = np.std(prices[:24]) if len(prices) >= 24 else np.std(prices)
        price_mean = np.mean(prices[:24]) if len(prices) >= 24 else np.mean(prices)
        volatility = price_std / max(price_mean, 1)
        
        # SOC
        soc = state.get('soc', 0.5)
        
        # Décision
        if volatility > self.volatility_threshold:
            h = self.h_volatile
        elif 22 <= hour or hour < 6:
            h = self.h_night
        else:
            h = self.h_day
        
        if soc < 0.15 or soc > 0.85:
            h = min(h, self.h_day)
        
        return min(max(h, 4), len(prices))
    
    def _update_daily_stats(self, prices: np.ndarray):
        """Met à jour stats journalières."""
        
        self.daily_stats = {
            'p_charge': np.percentile(prices, self.charge_pct),
            'p_discharge': np.percentile(prices, self.discharge_pct),
            'mean': np.mean(prices),
            'std': np.std(prices),
            'min': np.min(prices),
            'max': np.max(prices)
        }
    
    def _apply_rules(self, action: float, state: Dict) -> float:
        """Applique les règles."""
        
        price_da = state.get('price_DA', 100)
        soc = state.get('soc', 0.5)
        
        if self.daily_stats is None:
            return action
        
        # SOC safe band
        if soc < self.soc_min and action > 0:
            return min(action, 0)
        if soc > self.soc_max and action < 0:
            return max(action, 0)
        
        # Filtrage percentiles
        if action < 0 and price_da > self.daily_stats['p_charge']:
            action *= 0.4
        if action > 0 and price_da < self.daily_stats['p_discharge']:
            action *= 0.4
        
        # Spread minimum
        spread = abs(price_da - self.daily_stats['mean'])
        if spread < self.min_spread:
            action *= 0.5
        
        # Bonus opportunités
        if price_da < self.daily_stats['min'] * 1.02 and soc < 0.7:
            action = min(action - 15, -self.battery_power)
        if price_da > self.daily_stats['max'] * 0.98 and soc > 0.3:
            action = max(action + 15, self.battery_power)
        
        return action
    
    def decide(self, state: Dict) -> float:
        """Décision Ultimate."""
        
        if state is None:
            return 0.0
        
        prices = state.get('prices_DA_remaining', [])
        soc = state.get('soc', 0.5)
        t = state.get('t', 0)
        
        # Stats journalières
        day = t // 96
        if day != self.last_day:
            all_prices = state.get('prices_DA_day', prices[:96])
            if len(all_prices) > 0:
                self._update_daily_stats(np.array(all_prices))
            self.last_day = day
        
        if len(prices) < 2:
            return 0.0
        
        # Horizon adaptatif
        horizon = self._get_horizon(state)
        prices_h = prices[:horizon]
        
        # Stats pour optimiseur
        price_stats = {
            'p20': np.percentile(prices_h, 20),
            'p80': np.percentile(prices_h, 80),
            'mean': np.mean(prices_h),
            'std': max(np.std(prices_h), 1.0)
        }
        
        # Optimisation
        try:
            if self.use_robust:
                volatility = price_stats['std'] / price_stats['mean']
                result = self.optimizer.optimize_robust(
                    prices_h, soc_init=soc, volatility=volatility
                )
            else:
                result = self.optimizer.optimize(
                    prices_h, soc_init=soc,
                    previous_power=self.previous_power,
                    price_stats=price_stats
                )
            
            action = float(result['power'][0])
            
        except:
            action = 0.0
        
        # Appliquer les règles
        action = self._apply_rules(action, state)
        
        # Ramp rate (lissage)
        max_change = self.battery_power * 0.5  # 50% par pas max
        action = np.clip(action, 
                        self.previous_power - max_change,
                        self.previous_power + max_change)
        
        self.previous_power = action
        
        return action


# ═══════════════════════════════════════════════════════════════════════════════
#                        FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def create_controller(controller_type: str, **kwargs) -> BaseMPCController:
    """
    Factory pour créer les contrôleurs.
    
    Types:
    - 'adaptive': AdaptiveHorizonMPC
    - 'hybrid': HybridRulesMPC
    - 'robust': RobustMPCController
    - 'ultimate': UltimateMPCController
    """
    
    controllers = {
        'adaptive': AdaptiveHorizonMPC,
        'hybrid': HybridRulesMPC,
        'robust': RobustMPCController,
        'ultimate': UltimateMPCController
    }
    
    if controller_type not in controllers:
        raise ValueError(f"Unknown controller: {controller_type}")
    
    return controllers[controller_type](**kwargs)


# ═══════════════════════════════════════════════════════════════════════════════
#                        TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    
    print("="*70)
    print("TEST CONTRÔLEURS MPC AVANCÉS")
    print("="*70)
    
    # État simulé
    np.random.seed(42)
    T = 96
    hours = np.arange(T) / 4
    
    prices = 100 + 40 * np.sin(2 * np.pi * (hours - 6) / 24)
    prices += 20 * np.exp(-((hours - 8) ** 2) / 4)
    prices += 30 * np.exp(-((hours - 19) ** 2) / 6)
    prices += np.random.normal(0, 8, T)
    
    state = {
        'soc': 0.5,
        't': 32,  # 8h du matin
        'price_DA': prices[32],
        'price_ID': {'mid': prices[32] * 1.02},
        'prices_DA_remaining': prices[32:].tolist(),
        'prices_DA_day': prices.tolist(),
        'max_charge_kw': 50,
        'max_discharge_kw': 50
    }
    
    # Test chaque contrôleur
    controllers = [
        ('adaptive', AdaptiveHorizonMPC()),
        ('hybrid', HybridRulesMPC()),
        ('robust', RobustMPCController()),
        ('ultimate', UltimateMPCController())
    ]
    
    for name, ctrl in controllers:
        print(f"\n{'-'*50}")
        print(f"Test: {name}")
        print(f"{'-'*50}")
        
        action = ctrl.decide(state)
        print(f"Action: {action:+.2f} kW")
        
        if action > 0:
            print("→ Décharge (vente)")
        elif action < 0:
            print("→ Charge (achat)")
        else:
            print("→ Inactif")
    
    print("\n" + "="*70)
    print("TEST TERMINÉ")
    print("="*70)