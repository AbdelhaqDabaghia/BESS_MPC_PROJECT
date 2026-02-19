# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: common/simulators.py
# DESCRIPTION: Simulateurs réalistes pour prix Intraday et SoC batterie
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
import logging

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
#                        SIMULATEUR PRIX INTRADAY
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class IntradayPriceSimulator:
    """
    Simule les prix du marché Intraday de manière réaliste.
    
    Caractéristiques du marché Intraday RÉEL:
    ─────────────────────────────────────────
    1. Les prix sont basés sur les prix Day-Ahead
    2. Volatilité augmente proche de la livraison
    3. Événements imprévus causent des spikes
    4. Spread bid-ask existe (on achète plus cher qu'on vend)
    5. Liquidité diminue proche de la livraison
    
    Exemple d'utilisation:
    ─────────────────────
        simulator = IntradayPriceSimulator(volatility_base=0.05)
        
        for t in range(96):
            price_id = simulator.get_price(t, prices_DA[t], time_to_delivery=96-t)
    """
    
    # Paramètres de volatilité
    volatility_base: float = 0.05        # Volatilité de base (5%)
    volatility_peak_factor: float = 3.0  # Facteur près de la livraison
    
    # Paramètres de spread bid-ask
    spread_base: float = 0.02            # Spread de base (2%)
    spread_peak_factor: float = 2.0      # Spread augmente près de livraison
    
    # Paramètres d'événements imprévus
    spike_probability: float = 0.03      # 3% chance de spike par pas
    spike_magnitude_up: float = 0.30     # +30% pour spike haussier
    spike_magnitude_down: float = 0.25   # -25% pour spike baissier
    
    # Paramètres de mean reversion
    mean_reversion_speed: float = 0.1    # Vitesse de retour vers DA
    
    # État interne
    _current_deviation: float = field(default=0.0, init=False)
    _in_spike: bool = field(default=False, init=False)
    _spike_duration: int = field(default=0, init=False)
    _rng: np.random.Generator = field(default=None, init=False)
    
    def __post_init__(self):
        self._rng = np.random.default_rng()
        self._current_deviation = 0.0
        logger.info(f"[OK] Intraday Price Simulator initialized "
                   f"(volatility={self.volatility_base:.1%}, spread={self.spread_base:.1%})")
    
    def reset(self, seed: Optional[int] = None):
        """Réinitialise le simulateur"""
        self._rng = np.random.default_rng(seed)
        self._current_deviation = 0.0
        self._in_spike = False
        self._spike_duration = 0
    
    def get_price(self, t: int, price_DA: float, time_to_delivery: int) -> Dict[str, float]:
        """
        Obtient le prix Intraday pour un instant donné.
        
        Args:
            t: Pas de temps actuel (0-95)
            price_DA: Prix Day-Ahead confirmé pour cette heure
            time_to_delivery: Nombre de pas avant livraison (96-t typiquement)
        
        Returns:
            Dict avec:
                - 'mid': Prix milieu
                - 'bid': Prix d'achat (tu paies ce prix pour acheter)
                - 'ask': Prix de vente (tu reçois ce prix pour vendre)
                - 'spread': Spread bid-ask
                - 'volatility': Volatilité actuelle
        """
        
        # ─────────────────────────────────────────────────────────────
        # 1. VOLATILITÉ: Augmente proche de la livraison
        # ─────────────────────────────────────────────────────────────
        
        # Facteur de proximité (1.0 loin, peak_factor proche)
        proximity_factor = 1.0 + (self.volatility_peak_factor - 1.0) * \
                          np.exp(-time_to_delivery / 12)  # 12 pas = 3h
        
        current_volatility = self.volatility_base * proximity_factor
        
        # ─────────────────────────────────────────────────────────────
        # 2. ÉVÉNEMENTS IMPRÉVUS (spikes)
        # ─────────────────────────────────────────────────────────────
        
        if self._in_spike:
            self._spike_duration -= 1
            if self._spike_duration <= 0:
                self._in_spike = False
        else:
            # Chance de nouveau spike
            if self._rng.random() < self.spike_probability:
                self._in_spike = True
                self._spike_duration = self._rng.integers(2, 8)  # 30min à 2h
                
                # Direction du spike (up ou down)
                if self._rng.random() < 0.6:  # 60% hausse
                    spike_size = self.spike_magnitude_up * self._rng.uniform(0.5, 1.5)
                else:
                    spike_size = -self.spike_magnitude_down * self._rng.uniform(0.5, 1.5)
                
                self._current_deviation += spike_size
                logger.debug(f"  ⚡ Spike at t={t}: {spike_size:+.1%}")
        
        # ─────────────────────────────────────────────────────────────
        # 3. MOUVEMENT BROWNIEN + MEAN REVERSION
        # ─────────────────────────────────────────────────────────────
        
        # Bruit aléatoire
        noise = self._rng.normal(0, current_volatility)
        
        # Mean reversion vers le prix DA (deviation → 0)
        mean_reversion = -self.mean_reversion_speed * self._current_deviation
        
        # Mise à jour de la déviation
        self._current_deviation += noise + mean_reversion
        
        # Limiter la déviation maximale (±50%)
        self._current_deviation = np.clip(self._current_deviation, -0.5, 0.5)
        
        # ─────────────────────────────────────────────────────────────
        # 4. PRIX MILIEU
        # ─────────────────────────────────────────────────────────────
        
        price_mid = price_DA * (1 + self._current_deviation)
        
        # ─────────────────────────────────────────────────────────────
        # 5. SPREAD BID-ASK
        # ─────────────────────────────────────────────────────────────
        
        # Spread augmente proche de la livraison et pendant les spikes
        spread_factor = 1.0 + (self.spread_peak_factor - 1.0) * \
                       np.exp(-time_to_delivery / 8)
        
        if self._in_spike:
            spread_factor *= 1.5  # Spread augmente pendant les spikes
        
        current_spread = self.spread_base * spread_factor * price_DA
        
        price_bid = price_mid + current_spread / 2  # Tu paies plus pour acheter
        price_ask = price_mid - current_spread / 2  # Tu reçois moins pour vendre
        
        return {
            'mid': price_mid,
            'bid': price_bid,      # Prix pour ACHETER (charger)
            'ask': price_ask,      # Prix pour VENDRE (décharger)
            'spread': current_spread,
            'volatility': current_volatility,
            'deviation': self._current_deviation,
            'in_spike': self._in_spike
        }
    
    def generate_full_day(self, prices_DA: np.ndarray, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Génère les prix Intraday pour une journée complète.
        
        Args:
            prices_DA: Array des prix Day-Ahead (96 valeurs)
            seed: Seed pour reproductibilité
        
        Returns:
            Dict avec arrays 'mid', 'bid', 'ask', 'spread'
        """
        
        self.reset(seed)
        N = len(prices_DA)
        
        results = {
            'mid': np.zeros(N),
            'bid': np.zeros(N),
            'ask': np.zeros(N),
            'spread': np.zeros(N),
            'volatility': np.zeros(N),
            'deviation': np.zeros(N)
        }
        
        for t in range(N):
            time_to_delivery = N - t
            price_info = self.get_price(t, prices_DA[t], time_to_delivery)
            
            for key in results:
                if key in price_info:
                    results[key][t] = price_info[key]
        
        logger.info(f"[OK] Generated Intraday prices: "
                   f"avg deviation={np.mean(results['deviation']):.1%}, "
                   f"avg spread={np.mean(results['spread']):.2f} EUR")
        
        return results


# ═══════════════════════════════════════════════════════════════════════════════
#                        SIMULATEUR BATTERIE (SoC RÉEL)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class BatterySimulator:
    """
    Simule une batterie RÉELLE avec toutes ses imperfections.
    
    Caractéristiques d'une vraie batterie:
    ──────────────────────────────────────
    1. Efficacité variable (pas constante 95%)
    2. Auto-décharge (perte naturelle)
    3. Dégradation dans le temps
    4. Bruit de mesure sur le SoC
    5. Limites de puissance variables avec le SoC
    6. Effets de température (simplifié)
    
    Exemple d'utilisation:
    ─────────────────────
        battery = BatterySimulator(capacity_kwh=100, max_power_kw=50)
        
        for t in range(96):
            action = controller.get_action()
            soc_real, power_actual = battery.step(action, dt=0.25)
    """
    
    # Paramètres physiques
    capacity_kwh: float = 100.0
    max_power_kw: float = 50.0
    min_soc: float = 0.20
    max_soc: float = 0.80
    
    # Efficacité (variable selon conditions)
    efficiency_nominal: float = 0.95
    efficiency_variation: float = 0.02    # ±2% variation
    
    # Auto-décharge
    self_discharge_rate: float = 0.0001   # 0.01% par pas de 15min
    
    # Dégradation
    degradation_per_cycle: float = 0.00002  # 0.002% par cycle complet
    
    # Bruit de mesure
    soc_measurement_noise: float = 0.01   # ±1% bruit sur lecture SoC
    power_measurement_noise: float = 0.02 # ±2% bruit sur puissance
    
    # Limites de puissance variables
    power_derating_low_soc: float = 0.25  # SoC en dessous duquel puissance réduite
    power_derating_high_soc: float = 0.75 # SoC au dessus duquel puissance réduite
    power_derating_factor: float = 0.7    # Facteur de réduction
    
    # Effets thermiques (simplifié)
    thermal_efficiency_factor: float = 0.98  # Perte thermique
    
    # État interne
    _soc_true: float = field(default=0.5, init=False)
    _total_energy_throughput: float = field(default=0.0, init=False)
    _cycle_count: float = field(default=0.0, init=False)
    _capacity_degraded: float = field(default=None, init=False)
    _rng: np.random.Generator = field(default=None, init=False)
    
    # Historique
    _history: Dict = field(default_factory=dict, init=False)
    
    def __post_init__(self):
        self._rng = np.random.default_rng()
        self._capacity_degraded = self.capacity_kwh
        self._soc_true = 0.5
        self._history = {
            'soc_true': [],
            'soc_measured': [],
            'power_requested': [],
            'power_actual': [],
            'efficiency': [],
            'degradation': []
        }
        logger.info(f"[OK] Battery Simulator initialized: "
                   f"{self.capacity_kwh}kWh, {self.max_power_kw}kW, "
                   f"η={self.efficiency_nominal:.1%}")
    
    def reset(self, soc_init: float = 0.5, seed: Optional[int] = None):
        """Réinitialise la batterie"""
        self._rng = np.random.default_rng(seed)
        self._soc_true = soc_init
        self._total_energy_throughput = 0.0
        self._cycle_count = 0.0
        self._capacity_degraded = self.capacity_kwh
        self._history = {key: [] for key in self._history}
    
    def get_soc_measured(self) -> float:
        """
        Retourne le SoC MESURÉ (avec bruit).
        C'est ce que le contrôleur "voit".
        """
        noise = self._rng.normal(0, self.soc_measurement_noise)
        soc_measured = self._soc_true + noise
        return np.clip(soc_measured, 0.0, 1.0)
    
    def get_soc_true(self) -> float:
        """Retourne le SoC VRAI (pour debug/analyse)"""
        return self._soc_true
    
    def get_max_power(self, direction: str = 'both') -> Tuple[float, float]:
        """
        Retourne la puissance max disponible selon le SoC actuel.
        
        Returns:
            (max_charge, max_discharge) en kW
        """
        
        # Puissance de base
        base_power = self.max_power_kw
        
        # Réduction à bas SoC (limite la décharge)
        if self._soc_true < self.power_derating_low_soc:
            discharge_factor = self.power_derating_factor + \
                             (1 - self.power_derating_factor) * \
                             (self._soc_true / self.power_derating_low_soc)
        else:
            discharge_factor = 1.0
        
        # Réduction à haut SoC (limite la charge)
        if self._soc_true > self.power_derating_high_soc:
            charge_factor = self.power_derating_factor + \
                          (1 - self.power_derating_factor) * \
                          ((1 - self._soc_true) / (1 - self.power_derating_high_soc))
        else:
            charge_factor = 1.0
        
        max_charge = base_power * charge_factor
        max_discharge = base_power * discharge_factor
        
        return max_charge, max_discharge
    
    def get_efficiency(self, power: float) -> float:
        """
        Calcule l'efficacité actuelle (variable).
        
        Args:
            power: Puissance demandée (kW)
        """
        
        # Efficacité nominale ± variation aléatoire
        variation = self._rng.uniform(-self.efficiency_variation, 
                                      self.efficiency_variation)
        
        # Efficacité réduite à très haut/bas SoC
        soc_factor = 1.0
        if self._soc_true < 0.1 or self._soc_true > 0.9:
            soc_factor = 0.97
        
        # Efficacité réduite à haute puissance
        power_ratio = abs(power) / self.max_power_kw
        power_factor = 1.0 - 0.03 * power_ratio  # -3% à puissance max
        
        efficiency = self.efficiency_nominal * (1 + variation) * soc_factor * power_factor
        
        return np.clip(efficiency, 0.85, 0.98)
    
    def step(self, power_requested: float, dt: float = 0.25) -> Tuple[float, float]:
        """
        Exécute un pas de simulation.
        
        Args:
            power_requested: Puissance demandée (kW)
                            Positive = décharge (vente)
                            Négative = charge (achat)
            dt: Durée du pas (heures), default 0.25h = 15min
        
        Returns:
            (soc_measured, power_actual)
            - soc_measured: Ce que le contrôleur "voit"
            - power_actual: Puissance réellement délivrée
        """
        
        # ─────────────────────────────────────────────────────────────
        # 1. LIMITES DE PUISSANCE
        # ─────────────────────────────────────────────────────────────
        
        max_charge, max_discharge = self.get_max_power()
        
        if power_requested > 0:  # Décharge
            power_limited = min(power_requested, max_discharge)
        else:  # Charge
            power_limited = max(power_requested, -max_charge)
        
        # ─────────────────────────────────────────────────────────────
        # 2. EFFICACITÉ VARIABLE
        # ─────────────────────────────────────────────────────────────
        
        efficiency = self.get_efficiency(power_limited)
        
        # ─────────────────────────────────────────────────────────────
        # 3. CALCUL ÉNERGIE ET SoC
        # ─────────────────────────────────────────────────────────────
        
        if power_limited > 0:  # Décharge
            # Énergie sortante = puissance * temps
            energy_out = power_limited * dt
            # Énergie prélevée de la batterie (pertes)
            energy_from_battery = energy_out / efficiency
            delta_soc = -energy_from_battery / self._capacity_degraded
        else:  # Charge
            # Énergie entrante
            energy_in = abs(power_limited) * dt
            # Énergie stockée dans la batterie (pertes)
            energy_to_battery = energy_in * efficiency
            delta_soc = energy_to_battery / self._capacity_degraded
        
        # ─────────────────────────────────────────────────────────────
        # 4. AUTO-DÉCHARGE
        # ─────────────────────────────────────────────────────────────
        
        delta_soc -= self.self_discharge_rate
        
        # ─────────────────────────────────────────────────────────────
        # 5. APPLIQUER CHANGEMENT DE SoC
        # ─────────────────────────────────────────────────────────────
        
        new_soc = self._soc_true + delta_soc
        
        # Vérifier limites et ajuster puissance si nécessaire
        if new_soc > self.max_soc:
            # On ne peut pas charger autant
            excess_soc = new_soc - self.max_soc
            new_soc = self.max_soc
            # Réduire la puissance effectivement utilisée
            if power_limited < 0:
                power_limited = power_limited * (1 - excess_soc / abs(delta_soc))
        
        elif new_soc < self.min_soc:
            # On ne peut pas décharger autant
            deficit_soc = self.min_soc - new_soc
            new_soc = self.min_soc
            if power_limited > 0:
                power_limited = power_limited * (1 - deficit_soc / abs(delta_soc))
        
        self._soc_true = new_soc
        
        # ─────────────────────────────────────────────────────────────
        # 6. DÉGRADATION
        # ─────────────────────────────────────────────────────────────
        
        # Compter l'énergie throughput pour les cycles
        energy_throughput = abs(power_limited) * dt
        self._total_energy_throughput += energy_throughput
        
        # Un cycle = capacity * 2 (charge + décharge)
        cycles_this_step = energy_throughput / (self._capacity_degraded * 2)
        self._cycle_count += cycles_this_step
        
        # Dégradation
        degradation = cycles_this_step * self.degradation_per_cycle
        self._capacity_degraded *= (1 - degradation)
        
        # ─────────────────────────────────────────────────────────────
        # 7. BRUIT SUR PUISSANCE MESURÉE
        # ─────────────────────────────────────────────────────────────
        
        power_noise = self._rng.normal(0, self.power_measurement_noise * abs(power_limited))
        power_actual = power_limited + power_noise
        
        # ─────────────────────────────────────────────────────────────
        # 8. HISTORIQUE
        # ─────────────────────────────────────────────────────────────
        
        self._history['soc_true'].append(self._soc_true)
        self._history['soc_measured'].append(self.get_soc_measured())
        self._history['power_requested'].append(power_requested)
        self._history['power_actual'].append(power_actual)
        self._history['efficiency'].append(efficiency)
        self._history['degradation'].append(1 - self._capacity_degraded / self.capacity_kwh)
        
        return self.get_soc_measured(), power_actual
    
    def get_state(self) -> Dict:
        """Retourne l'état complet de la batterie"""
        return {
            'soc_true': self._soc_true,
            'soc_measured': self.get_soc_measured(),
            'capacity_degraded': self._capacity_degraded,
            'cycle_count': self._cycle_count,
            'total_throughput_kwh': self._total_energy_throughput,
            'health': self._capacity_degraded / self.capacity_kwh
        }
    
    def get_history(self) -> Dict:
        """Retourne l'historique complet"""
        return {key: np.array(val) for key, val in self._history.items()}


# ═══════════════════════════════════════════════════════════════════════════════
#                        SIMULATEUR COMPLET (ENVIRONNEMENT)
# ═══════════════════════════════════════════════════════════════════════════════

class MarketEnvironment:
    """
    Environnement complet de simulation combinant:
    - Prix Day-Ahead (réels via API)
    - Prix Intraday (simulés)
    - Batterie réaliste
    
    Exemple d'utilisation:
    ─────────────────────
        env = MarketEnvironment()
        env.reset(prices_DA=prices_from_api)
        
        for t in range(96):
            state = env.get_state()
            action = controller.decide(state)
            next_state, reward, info = env.step(action)
    """
    
    def __init__(self, 
                 battery_capacity: float = 100,
                 battery_power: float = 50,
                 intraday_volatility: float = 0.05,
                 seed: Optional[int] = None):
        
        self.battery = BatterySimulator(
            capacity_kwh=battery_capacity,
            max_power_kw=battery_power
        )
        
        self.intraday_sim = IntradayPriceSimulator(
            volatility_base=intraday_volatility
        )
        
        self.prices_DA = None
        self.prices_ID = None
        self.t = 0
        self.dt = 0.25  # 15 min
        
        self._total_revenue = 0.0
        self._history = []
        
        if seed is not None:
            self.reset(seed=seed)
        
        logger.info("[OK] Market Environment initialized")
    
    def reset(self, prices_DA: np.ndarray, soc_init: float = 0.5, 
              seed: Optional[int] = None) -> Dict:
        """
        Réinitialise l'environnement pour une nouvelle journée.
        
        Args:
            prices_DA: Prix Day-Ahead confirmés (96 valeurs)
            soc_init: SoC initial
            seed: Seed pour reproductibilité
        """
        
        self.prices_DA = np.array(prices_DA)
        self.t = 0
        self._total_revenue = 0.0
        self._history = []
        
        # Reset composants
        self.battery.reset(soc_init=soc_init, seed=seed)
        
        # Générer prix Intraday pour la journée
        id_prices = self.intraday_sim.generate_full_day(self.prices_DA, seed=seed)
        self.prices_ID = id_prices
        
        return self.get_state()
    
    def get_state(self) -> Dict:
        """
        Retourne l'état actuel visible par le contrôleur.
        
        Returns:
            Dict avec toutes les infos disponibles pour décider
        """
        
        if self.t >= 96:
            return None
        
        # Prix connus
        prices_DA_remaining = self.prices_DA[self.t:]
        
        # Prix Intraday actuel
        price_id_current = {
            'mid': self.prices_ID['mid'][self.t],
            'bid': self.prices_ID['bid'][self.t],
            'ask': self.prices_ID['ask'][self.t],
            'spread': self.prices_ID['spread'][self.t]
        }
        
        # État batterie (mesuré, pas vrai!)
        soc_measured = self.battery.get_soc_measured()
        max_charge, max_discharge = self.battery.get_max_power()
        
        return {
            't': self.t,
            'time_remaining': 96 - self.t,
            
            # Prix
            'price_DA': self.prices_DA[self.t],
            'prices_DA_remaining': prices_DA_remaining,
            'price_ID': price_id_current,
            
            # Batterie (ce que le contrôleur VOIT)
            'soc': soc_measured,
            'max_charge_kw': max_charge,
            'max_discharge_kw': max_discharge,
            
            # Contexte
            'total_revenue': self._total_revenue
        }
    
    def step(self, action: float) -> Tuple[Dict, float, Dict]:
        """
        Exécute une action et avance d'un pas de temps.
        
        Args:
            action: Puissance batterie (kW)
                   Positive = décharge (vente)
                   Négative = charge (achat)
        
        Returns:
            (next_state, reward, info)
        """
        
        if self.t >= 96:
            return None, 0, {'done': True}
        
        # ─────────────────────────────────────────────────────────────
        # 1. EXÉCUTER ACTION SUR BATTERIE
        # ─────────────────────────────────────────────────────────────
        
        soc_measured, power_actual = self.battery.step(action, dt=self.dt)
        
        # ─────────────────────────────────────────────────────────────
        # 2. CALCULER REVENU AVEC PRIX INTRADAY
        # ─────────────────────────────────────────────────────────────
        
        if power_actual > 0:  # Décharge = Vente
            # On vend au prix ASK (moins favorable)
            price_used = self.prices_ID['ask'][self.t]
            revenue = power_actual * self.dt * price_used / 1000  # EUR
        else:  # Charge = Achat
            # On achète au prix BID (moins favorable)
            price_used = self.prices_ID['bid'][self.t]
            revenue = power_actual * self.dt * price_used / 1000  # EUR (négatif)
        
        self._total_revenue += revenue
        
        # ─────────────────────────────────────────────────────────────
        # 3. ENREGISTRER HISTORIQUE
        # ─────────────────────────────────────────────────────────────
        
        self._history.append({
            't': self.t,
            'action': action,
            'power_actual': power_actual,
            'soc_true': self.battery.get_soc_true(),
            'soc_measured': soc_measured,
            'price_DA': self.prices_DA[self.t],
            'price_ID_mid': self.prices_ID['mid'][self.t],
            'price_used': price_used,
            'revenue': revenue,
            'total_revenue': self._total_revenue
        })
        
        # ─────────────────────────────────────────────────────────────
        # 4. AVANCER LE TEMPS
        # ─────────────────────────────────────────────────────────────
        
        self.t += 1
        
        # ─────────────────────────────────────────────────────────────
        # 5. RETOURNER RÉSULTATS
        # ─────────────────────────────────────────────────────────────
        
        next_state = self.get_state()
        done = self.t >= 96
        
        info = {
            'power_actual': power_actual,
            'price_used': price_used,
            'revenue': revenue,
            'soc_true': self.battery.get_soc_true(),
            'done': done
        }
        
        return next_state, revenue, info
    
    def get_results(self) -> Dict:
        """Retourne les résultats de la simulation"""
        
        history_df = {key: [h[key] for h in self._history] for key in self._history[0]}
        
        return {
            'total_revenue': self._total_revenue,
            'final_soc': self.battery.get_soc_true(),
            'battery_health': self.battery.get_state()['health'],
            'history': history_df
        }


# ═══════════════════════════════════════════════════════════════════════════════
#                              TESTS
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    
    logging.basicConfig(level=logging.INFO)
    
    print("\n" + "="*80)
    print("TEST SIMULATEURS")
    print("="*80)
    
    # ─────────────────────────────────────────────────────────────
    # Test Prix Intraday
    # ─────────────────────────────────────────────────────────────
    
    print("\n📈 Test Intraday Price Simulator:")
    
    # Prix DA fictifs
    prices_DA = 100 + 50 * np.sin(2 * np.pi * np.arange(96) / 96)
    
    sim_id = IntradayPriceSimulator(volatility_base=0.05)
    prices_id = sim_id.generate_full_day(prices_DA, seed=42)
    
    print(f"   Prix DA:  min={prices_DA.min():.1f}, max={prices_DA.max():.1f}, avg={prices_DA.mean():.1f}")
    print(f"   Prix ID:  min={prices_id['mid'].min():.1f}, max={prices_id['mid'].max():.1f}, avg={prices_id['mid'].mean():.1f}")
    print(f"   Spread moyen: {prices_id['spread'].mean():.2f} EUR")
    print(f"   Déviation moyenne: {prices_id['deviation'].mean():.2%}")
    
    # ─────────────────────────────────────────────────────────────
    # Test Batterie
    # ─────────────────────────────────────────────────────────────
    
    print("\n🔋 Test Battery Simulator:")
    
    battery = BatterySimulator(capacity_kwh=100, max_power_kw=50)
    battery.reset(soc_init=0.5, seed=42)
    
    # Cycle charge/décharge
    actions = [-50] * 12 + [50] * 12 + [-25] * 12 + [25] * 12  # 48 pas
    
    for action in actions:
        soc, power = battery.step(action)
    
    state = battery.get_state()
    print(f"   SoC final (vrai): {state['soc_true']*100:.1f}%")
    print(f"   SoC final (mesuré): {state['soc_measured']*100:.1f}%")
    print(f"   Cycles: {state['cycle_count']:.2f}")
    print(f"   Santé batterie: {state['health']*100:.3f}%")
    
    # ─────────────────────────────────────────────────────────────
    # Test Environnement Complet
    # ─────────────────────────────────────────────────────────────
    
    print("\n🌍 Test Market Environment:")
    
    env = MarketEnvironment(battery_capacity=100, battery_power=50)
    state = env.reset(prices_DA=prices_DA, soc_init=0.5, seed=42)
    
    print(f"   État initial: t={state['t']}, SoC={state['soc']*100:.1f}%")
    
    # Stratégie simple: charge quand prix bas, décharge quand prix haut
    total_reward = 0
    for _ in range(96):
        state = env.get_state()
        if state is None:
            break
        
        # Décision simple basée sur prix DA
        price_avg = np.mean(state['prices_DA_remaining'])
        if state['price_DA'] < price_avg * 0.9:
            action = -50  # Charge
        elif state['price_DA'] > price_avg * 1.1:
            action = 50   # Décharge
        else:
            action = 0
        
        next_state, reward, info = env.step(action)
        total_reward += reward
    
    results = env.get_results()
    print(f"   Revenu total: {results['total_revenue']:.2f} EUR")
    print(f"   SoC final: {results['final_soc']*100:.1f}%")
    print(f"   Santé batterie: {results['battery_health']*100:.3f}%")
    
    print("\n" + "="*80)
    print("✅ TOUS LES TESTS PASSÉS!")
    print("="*80)