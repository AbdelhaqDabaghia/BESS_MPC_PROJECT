import numpy as np
from .optimizer_dayahead import DayAheadOptimizer
import logging

logger = logging.getLogger(__name__)


class MPCController:
    """
    Contrôleur MPC avec horizon glissant
    
    Principe:
    ─────────────────────────────────────────────────────────
    1. À chaque instant t:
       - Récupérer prévisions pour les N prochains pas
       - Optimiser sur cet horizon
       - Appliquer SEULEMENT la première action
       - JETER le reste
    
    2. Au prochain instant t+1:
       - Recommencer avec nouvelles prévisions
    
    Paramètres:
    ─────────────────────────────────────────────────────────
    horizon: Nombre de pas à optimiser (ex: 24 = 6 heures)
    dt: Durée d'un pas de temps (0.25h = 15 min)
    """
    
    def __init__(self, horizon=24):
        """
        Args:
            horizon: Longueur de l'horizon de prévision
                    24 steps = 6 heures
                    48 steps = 12 heures
                    96 steps = 24 heures (= Day-Ahead)
        """
        self.horizon = horizon
        self.optimizer = DayAheadOptimizer()
        
        # Historique
        self.history = {
            'actions_planned': [],  # Plans complets (jetés)
            'actions_applied': [],   # Actions réellement appliquées
            'soc': [],
            'revenue': []
        }
        
        logger.info(f"[OK] MPC Controller initialized (horizon={horizon} steps = {horizon*0.25:.1f}h)")
    
    def step(self, t, state, forecasts):
        """
        Exécuter UN pas de MPC
        
        Args:
            t: Instant actuel (0-95)
            state: État actuel {'soc': 0.5, 't': 0}
            forecasts: Prévisions {
                'prices': [96 valeurs],
                'pv': [96 valeurs],
                'demand': [96 valeurs]
            }
        
        Returns:
            action: Puissance à appliquer MAINTENANT (kW)
        
        ═══════════════════════════════════════════════════════
        CŒUR DU MPC
        ═══════════════════════════════════════════════════════
        """
        
        # ───────────────────────────────────────────────────
        # 1️⃣ DÉFINIR HORIZON GLISSANT
        # ───────────────────────────────────────────────────
        
        t_start = t
        t_end = min(t + self.horizon, 96)
        horizon_length = t_end - t_start
        
        logger.debug(f"MPC step t={t}: optimizing horizon [{t_start}:{t_end}] ({horizon_length} steps)")
        
        # ───────────────────────────────────────────────────
        # 2️⃣ EXTRAIRE PRÉVISIONS POUR CET HORIZON
        # ───────────────────────────────────────────────────
        
        # Extraire seulement la fenêtre qui nous intéresse
        price_window = forecasts['prices'][t_start:t_end]
        pv_window = forecasts['pv'][t_start:t_end]
        demand_window = forecasts['demand'][t_start:t_end]
        
        # ───────────────────────────────────────────────────
        # 3️⃣ OPTIMISER SUR CET HORIZON
        # ───────────────────────────────────────────────────
        
        # Appeler l'optimizer existant!
        try:
            result = self.optimizer.optimize(
                price_forecast=price_window,
                pv_forecast=pv_window,
                demand_forecast=demand_window,
                soc_init=state['soc'],
                soc_final=state['soc']  # Contrainte assouplie
            )
            
            # Extraire plan optimal
            power_plan = result['power']
            
            logger.debug(f"  → Optimization OK, objective={result.get('objective_value', 0):.2f}")
            
        except Exception as e:
            logger.warning(f"  → Optimization failed: {e}")
            power_plan = np.zeros(horizon_length)
        
        # ───────────────────────────────────────────────────
        # 4️⃣ APPLIQUER SEULEMENT LA PREMIÈRE ACTION
        # ───────────────────────────────────────────────────
        
        if len(power_plan) > 0:
            action = power_plan[0]  # ← LA CLÉ DU MPC!
        else:
            action = 0
        
        # Tout le reste du plan est JETÉ
        # (sera recalculé au prochain step avec nouvelles infos)
        
        logger.debug(f"  → Applied action: {action:.2f} kW")
        
        # ───────────────────────────────────────────────────
        # 5️⃣ SAUVEGARDER HISTORIQUE
        # ───────────────────────────────────────────────────
        
        self.history['actions_planned'].append(power_plan.tolist() if hasattr(power_plan, 'tolist') else [])
        self.history['actions_applied'].append(float(action))
        
        return action
    
    def simulate_day(self, prices_forecast, pv_forecast, demand_forecast,
                     prices_real=None, soc_init=0.5):
        """
        Simuler une journée complète avec MPC
        
        Args:
            prices_forecast: Prix prévus (96)
            pv_forecast: PV prévu (96)
            demand_forecast: Demande prévue (96)
            prices_real: Prix RÉELS (96) - peut différer des prévisions!
            soc_init: SoC initial
        
        Returns:
            dict avec résultats
        
        ═══════════════════════════════════════════════════════
        SIMULATION COMPLÈTE
        ═══════════════════════════════════════════════════════
        """
        
        print(f"\n{'='*70}")
        print(f"MPC SIMULATION - Horizon: {self.horizon} steps ({self.horizon*0.25:.1f}h)")
        print(f"{'='*70}\n")
        
        # Si pas de prix réels fournis, on suppose prévisions parfaites
        if prices_real is None:
            prices_real = prices_forecast.copy()
        
        # État initial
        soc = soc_init
        total_revenue = 0
        
        # Historique détaillé
        history = {
            'soc': [],
            'power': [],
            'revenue': [],
            'prices_forecast': [],
            'prices_real': []
        }
        
        # ═══════════════════════════════════════════════════
        # BOUCLE PRINCIPALE: 96 PAS DE TEMPS
        # ═══════════════════════════════════════════════════
        
        for t in range(96):
            
            # Affichage toutes les 3h
            if t % 12 == 0:
                print(f"⏰ t={t:2d} ({t*15:3d}min) | SoC={soc*100:5.1f}% | Revenue={total_revenue:+7.2f}€")
            
            # ───────────────────────────────────────────────
            # 1. PRÉPARER ÉTAT ET PRÉVISIONS
            # ───────────────────────────────────────────────
            
            state = {'soc': soc, 't': t}
            
            forecasts = {
                'prices': prices_forecast,
                'pv': pv_forecast,
                'demand': demand_forecast
            }
            
            # ───────────────────────────────────────────────
            # 2. MPC DÉCIDE ACTION (ré-optimise!)
            # ───────────────────────────────────────────────
            
            action = self.step(t, state, forecasts)
            
            # ───────────────────────────────────────────────
            # 3. APPLIQUER ACTION AVEC PRIX RÉEL
            # ───────────────────────────────────────────────
            
            soc_new, revenue = self._apply_action(
                soc=soc,
                action=action,
                price_real=prices_real[t]
            )
            
            # ───────────────────────────────────────────────
            # 4. METTRE À JOUR ÉTAT
            # ───────────────────────────────────────────────
            
            soc = soc_new
            total_revenue += revenue
            
            # ───────────────────────────────────────────────
            # 5. SAUVEGARDER
            # ───────────────────────────────────────────────
            
            history['soc'].append(float(soc))
            history['power'].append(float(action))
            history['revenue'].append(float(revenue))
            history['prices_forecast'].append(float(prices_forecast[t]))
            history['prices_real'].append(float(prices_real[t]))
        
        # ═══════════════════════════════════════════════════
        # RÉSULTATS
        # ═══════════════════════════════════════════════════
        
        print(f"\n{'='*70}")
        print(f"SIMULATION TERMINÉE")
        print(f"{'='*70}")
        print(f"Total Revenue: {total_revenue:.2f} EUR")
        print(f"Final SoC: {soc*100:.1f}%")
        print(f"{'='*70}\n")
        
        return {
            'total_revenue': total_revenue,
            'soc_final': soc,
            'history': history
        }
    
    def _apply_action(self, soc, action, price_real):
        """
        Simuler application d'une action
        
        Args:
            soc: État de charge actuel (0-1)
            action: Puissance batterie (kW)
            price_real: Prix RÉEL du marché (EUR/MWh)
        
        Returns:
            (soc_new, revenue)
        """
        
        capacity = 100  # kWh
        dt = 0.25  # 15 min
        efficiency = 0.95
        
        # Calcul nouveau SoC
        if action > 0:  # Décharge
            delta_soc = -action * dt / capacity
        else:  # Charge
            delta_soc = -action * dt / (capacity * efficiency)
        
        soc_new = soc + delta_soc
        soc_new = np.clip(soc_new, 0.2, 0.8)
        
        # Calcul revenue avec prix RÉEL
        revenue = price_real * action * dt / 1000  # EUR
        
        return soc_new, revenue


# ═══════════════════════════════════════════════════════════
# MODULE CHARGÉ
# ═══════════════════════════════════════════════════════════

logger.info("[OK] MPC Controller module loaded")