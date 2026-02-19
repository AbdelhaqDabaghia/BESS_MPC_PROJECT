# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: da_id_reoptimization_controller.py
# DESCRIPTION: Contrôleur Day-Ahead + Intraday Re-optimization
# STRATÉGIE: Planifier sur DA, puis ajuster sur ID pour capturer spreads
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
from typing import Dict

try:
    from common.optimizer_dayahead import DayAheadOptimizer
except ImportError:
    print("[WARNING] DayAheadOptimizer not found")
    DayAheadOptimizer = None


class DA_ID_ReoptController:
    """
    Contrôleur avec stratégie Day-Ahead + Intraday Re-optimization.
    
    PRINCIPE:
    1. J-1 12h: Planifier schedule optimal sur prix Day-Ahead
    2. J temps réel: À chaque 15min, vérifier prix Intraday
    3. Si spread DA/ID > seuil → RE-OPTIMISER sur prix ID
    4. Exécuter action re-optimisée → PROFIT SUPPLÉMENTAIRE
    
    GAIN ATTENDU: +30 à +80% vs Day-Ahead seul
    """
    
    def __init__(self, 
                 battery_capacity: float = 1000,
                 battery_power: float = 500,
                 spread_threshold: float = 5.0,
                 reopt_horizon: int = 24):
        """
        Args:
            battery_capacity: Capacité batterie (kWh)
            battery_power: Puissance max (kW)
            spread_threshold: Seuil spread DA/ID pour re-optimiser (€/MWh)
            reopt_horizon: Horizon re-optimization (périodes)
        """
        
        self.capacity = battery_capacity
        self.power_max = battery_power
        self.spread_threshold = spread_threshold
        self.reopt_horizon = reopt_horizon
        
        self.name = "DA_ID_Reopt"
        
        # Optimizer
        if DayAheadOptimizer is not None:
            self.optimizer = DayAheadOptimizer()
        else:
            self.optimizer = None
        
        # State
        self.da_schedule = None
        self.current_step = 0
        
        # Stats
        self.n_reoptimizations = 0
        self.total_spread_captured = 0
    
    def plan_day_ahead(self, prices_DA: np.ndarray, soc_init: float = 0.5):
        """
        Planifier schedule Day-Ahead initial.
        
        Appelé une fois par jour (J-1, 12h).
        """
        
        if self.optimizer is None:
            # Fallback simple
            self.da_schedule = np.zeros(len(prices_DA))
            return
        
        try:
            result = self.optimizer.optimize(
                price_forecast=prices_DA,
                pv_forecast=np.zeros(len(prices_DA)),
                demand_forecast=np.zeros(len(prices_DA)),
                soc_init=soc_init,
                soc_final=soc_init
            )
            self.da_schedule = result['power']
            print(f"[DA PLAN] Revenue prévu: {result.get('revenue', 0):.2f}€")
        except Exception as e:
            print(f"[ERROR] DA planning failed: {e}")
            self.da_schedule = np.zeros(len(prices_DA))
        
        self.current_step = 0
    
    def decide(self, state: Dict) -> float:
        """
        Décider action en temps réel (Intraday).
        
        Args:
            state: État actuel contenant:
                - soc: État de charge (0-1)
                - price_DA: Prix Day-Ahead pour cette période
                - price_ID: Prix Intraday actuel (dict avec 'mid', 'bid', 'ask')
                - prices_DA_remaining: Prix DA futurs
                - t: Temps actuel
        
        Returns:
            Action: puissance (kW) - positif=décharge, négatif=charge
        """
        
        if state is None or self.da_schedule is None:
            return 0
        
        # Prix
        price_DA = state.get('price_DA', 0)
        price_ID_dict = state.get('price_ID', {})
        
        # Gérer si price_ID est dict ou float
        if isinstance(price_ID_dict, dict):
            price_ID = price_ID_dict.get('mid', price_DA)
        else:
            price_ID = price_ID_dict
        
        # SOC
        soc = state.get('soc', 0.5)
        
        # Action Day-Ahead prévue
        if self.current_step < len(self.da_schedule):
            action_DA = self.da_schedule[self.current_step]
        else:
            action_DA = 0
        
        # Calculer spread DA/ID
        spread = price_ID - price_DA
        
        # DÉCISION: Re-optimiser si spread significatif
        if abs(spread) > self.spread_threshold:
            
            # Re-optimiser sur prix Intraday
            action_ID = self._reoptimize_intraday(
                price_ID=price_ID,
                prices_remaining=state.get('prices_DA_remaining', []),
                soc=soc,
                spread=spread
            )
            
            # Stats
            self.n_reoptimizations += 1
            self.total_spread_captured += abs(spread)
            
            print(f"[REOPT] t={self.current_step} | Spread={spread:+.1f}€/MWh | " +
                  f"DA={action_DA:.0f}kW → ID={action_ID:.0f}kW")
            
            self.current_step += 1
            return action_ID
        
        else:
            # Spread faible → Suivre plan Day-Ahead
            self.current_step += 1
            return action_DA
    
    def _reoptimize_intraday(self, 
                            price_ID: float,
                            prices_remaining: list,
                            soc: float,
                            spread: float) -> float:
        """
        Re-optimiser basé sur prix Intraday.
        
        LOGIQUE SIMPLE:
        - Si spread > 0 (ID > DA) → Prix élevé → DÉCHARGER plus
        - Si spread < 0 (ID < DA) → Prix bas → CHARGER plus
        """
        
        # Ajuster prix futurs avec bias du spread
        if len(prices_remaining) > 0:
            prices_adjusted = np.array(prices_remaining[:self.reopt_horizon])
            # Ajouter 50% du spread actuel aux prix futurs (estimation)
            prices_adjusted = prices_adjusted + spread * 0.5
        else:
            prices_adjusted = np.array([price_ID])
        
        # Re-optimiser
        if self.optimizer is not None:
            try:
                result = self.optimizer.optimize(
                    price_forecast=prices_adjusted,
                    pv_forecast=np.zeros(len(prices_adjusted)),
                    demand_forecast=np.zeros(len(prices_adjusted)),
                    soc_init=soc,
                    soc_final=soc
                )
                return float(result['power'][0])
            except:
                pass
        
        # Fallback: stratégie simple basée sur spread
        if spread > 0:
            # Prix ID élevé → Décharger
            if soc > 0.2:
                return self.power_max * min(1.0, spread / 20.0)
        else:
            # Prix ID bas → Charger
            if soc < 0.8:
                return -self.power_max * min(1.0, abs(spread) / 20.0)
        
        return 0
    
    def get_stats(self) -> Dict:
        """Statistiques de performance."""
        return {
            'n_reoptimizations': self.n_reoptimizations,
            'avg_spread_captured': (self.total_spread_captured / max(1, self.n_reoptimizations)),
            'reopt_rate': (self.n_reoptimizations / max(1, self.current_step) * 100)
        }


# ═══════════════════════════════════════════════════════════════════════════════
#                     INTÉGRATION DANS BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════

def create_da_id_strategy(battery_capacity=1000, battery_power=500):
    """
    Créer une instance du contrôleur DA+ID.
    
    Usage dans backtest:
        controller = create_da_id_strategy(1000, 500)
        backtester.add_strategy('DA_ID_Reopt', controller)
    """
    
    return DA_ID_ReoptController(
        battery_capacity=battery_capacity,
        battery_power=battery_power,
        spread_threshold=5.0,  # €/MWh - ajustable
        reopt_horizon=24       # Périodes - ajustable
    )


# ═══════════════════════════════════════════════════════════════════════════════
#                     EXEMPLE D'UTILISATION
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    
    print("\n" + "="*80)
    print("TEST: Contrôleur DA+ID Re-optimization")
    print("="*80)
    
    # Créer contrôleur
    controller = DA_ID_ReoptController(
        battery_capacity=1000,
        battery_power=500,
        spread_threshold=5.0
    )
    
    # Simuler Day-Ahead planning
    prices_DA = np.array([50, 45, 40, 60, 70, 80, 75, 65] * 12)  # 96 périodes
    controller.plan_day_ahead(prices_DA, soc_init=0.5)
    
    print(f"\n[OK] DA schedule planned: {len(controller.da_schedule)} actions")
    
    # Simuler quelques périodes Intraday
    soc = 0.5
    
    for t in range(10):
        
        # Prix Intraday avec spread variable
        price_ID = prices_DA[t] + np.random.uniform(-10, 10)
        
        state = {
            'soc': soc,
            'price_DA': prices_DA[t],
            'price_ID': {'mid': price_ID, 'bid': price_ID+0.5, 'ask': price_ID-0.5},
            'prices_DA_remaining': prices_DA[t:].tolist(),
            't': t
        }
        
        # Décider
        action = controller.decide(state)
        
        # Simuler exécution
        if action < 0:
            soc += abs(action) * 0.25 * 0.95 / 1000
        else:
            soc -= action * 0.25 / 0.95 / 1000
        
        soc = np.clip(soc, 0, 1)
    
    # Stats
    print("\n" + "="*80)
    print("STATISTIQUES:")
    print("="*80)
    stats = controller.get_stats()
    for key, val in stats.items():
        print(f"  {key}: {val:.2f}")
    
    print("\n[OK] Test terminé!")