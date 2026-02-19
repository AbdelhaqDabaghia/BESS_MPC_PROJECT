import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd
from datetime import datetime

class BESSSimulator:
    def __init__(self, E_max_kwh=100, eta_ch=0.94, eta_dis=0.94,
                 soc_min=0.10, soc_max=0.95):  # ← AJOUTER ces params
        self.E_max = E_max_kwh / 1000
        self.eta_ch = eta_ch
        self.eta_dis = eta_dis
        self.soc_min = soc_min  # ← STOCKER
        self.soc_max = soc_max  # ← STOCKER
        self.dt = 0.25
        self.history = []
    
    def step(self, soc_prev, P_batt_mw, price_eur_mwh, pv_mw, demand_mw):
        """
        Simuler 1 timestep (15 min)
        
        Args:
            soc_prev: SoC précédent (0-1)
            P_batt_mw: Puissance batterie (MW, >0=charge, <0=décharge)
            price_eur_mwh: Prix (EUR/MWh)
            pv_mw: Production PV (MW)
            demand_mw: Demande (MW)
        """
        
        # Conversion SoC → Energy
        E_prev = soc_prev * self.E_max
        
        # Appliquer charge/décharge avec rendement
        if P_batt_mw >= 0:  # ← CORRECT!
            dE = self.eta_ch * P_batt_mw * self.dt
        else:
            dE = P_batt_mw * self.dt / self.eta_dis
        
        E_new = E_prev + dE
        
        # Limites SoC (10% - 95%)
        E_new = np.clip(E_new, self.soc_min * self.E_max, self.soc_max * self.E_max)       
        soc_new = E_new / self.E_max
        
        # Calcul P_grid (power balance)
        # pv - demand - p_batt = p_grid
        # Si négatif = import, si positif = export
        P_grid = pv_mw - demand_mw - P_batt_mw
        
        # Revenue: on gagne si on exporte (P_grid < 0), on perd si on importe (P_grid > 0)
        # Formule: -P_grid * price * dt (en heures, donc *0.25 pour 15 min)
        revenue = -P_grid * price_eur_mwh * self.dt
        
        step_data = {
            'soc': soc_new,
            'energy_mwh': E_new,
            'P_batt_mw': P_batt_mw,
            'P_grid_mw': P_grid,
            'price': price_eur_mwh,
            'revenue': revenue,
            'pv': pv_mw,
            'demand': demand_mw
        }
        
        self.history.append(step_data)
        
        return step_data


def simulate_execution():
    """Simuler exécution 24h"""
    
    print("\n" + "="*80)
    print("TEST 3: SIMULATION EXECUTION 24h")
    print("="*80)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. CHARGER SCHEDULE OPTIMISÉ
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n[STEP 1] Loading optimized schedule...")
    
    try:
        with open('tests/output_test_2.json') as f:
            opt_data = json.load(f)
    except FileNotFoundError:
        print("ERROR: tests/output_test_2.json not found!")
        print("Please run: python tests/test_2_corrected.py")
        return False
    
    # Extraire données
    # Extraire données
    price_forecast = np.array(opt_data['inputs']['price_forecast'], dtype=float)
    pv_forecast = np.array(opt_data['inputs']['pv_forecast'], dtype=float)
    demand_forecast = np.array(opt_data['inputs']['demand_forecast'], dtype=float)
    soc_init = opt_data['inputs']['soc_init']
    results = opt_data['results']
    
    import re
    if 'power' in results:
        power_data = results['power']
        # Si c'est une string, extraire les nombres avec regex CORRIGÉE
        if isinstance(power_data, str):
            # Regex meilleure : capture les nombres en notation scientifique
            numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
            P_batt_schedule = np.array([float(x) for x in numbers], dtype=float)
        else:
            P_batt_schedule = np.array(power_data, dtype=float)
    else:
        print("ERROR: No 'power' in results!")
        return False
    
    if 'soc' in results:
        soc_data = results['soc']
        if isinstance(soc_data, str):
            numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', soc_data)
            soc_schedule = np.array([float(x) for x in numbers], dtype=float)
        else:
            soc_schedule = np.array(soc_data, dtype=float)
    else:
        soc_schedule = None
    
    print(f"✅ Loaded schedule (96 timesteps)")
    print(f"   - P_batt range: {np.min(P_batt_schedule):.3f} to {np.max(P_batt_schedule):.3f} MW")
    print(f"   - Initial SoC: {soc_init:.1%}")
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. INITIALISER SIMULATOR
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n[STEP 2] Initializing simulator...")
    
    sim = BESSSimulator(
        E_max_kwh=100, 
        eta_ch=0.94, 
        eta_dis=0.94,
        soc_min=0.20,  # Start discharging
        soc_max=0.80   # Stop charging
    )
    soc_current = soc_init
    total_revenue = 0
    
    print(f"✅ Simulator ready (E_max=100 kWh, eta={0.94})")
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. BOUCLE SIMULATION 24h
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n[STEP 3] Running 24h simulation...\n")
    print("Time | SoC   | P_batt | Price  | Revenue | Cumul")
    print("─" * 60)
    
    for t in range(96):
        # Récupérer données du schedule
        P_batt = P_batt_schedule[t]
        price = price_forecast[t]
        pv = pv_forecast[t]
        demand = demand_forecast[t]
        
        # Simuler step
        step = sim.step(
            soc_prev=soc_current,
            P_batt_mw=P_batt,
            price_eur_mwh=price,
            pv_mw=pv,
            demand_mw=demand
        )
        
        soc_current = step['soc']
        total_revenue += step['revenue']
        
        # Log toutes les 4 steps (1h)
        if (t+1) % 4 == 0:
            hour = (t+1) // 4
            print(f"{hour:2d}h  | {step['soc']:5.1%} | {P_batt:+6.3f} | {price:6.2f} | "
                  f"{step['revenue']:+7.2f} | {total_revenue:+7.2f}")
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 4. RÉSULTATS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n" + "="*80)
    print("SIMULATION RESULTS")
    print("="*80)
    
    # Statistiques
    history_df = pd.DataFrame(sim.history)
    
    print(f"\nRevenue:")
    print(f"  Total: EUR {total_revenue:+.2f}")
    print(f"  Avg per 15min: EUR {total_revenue/96:.2f}")
    print(f"  Avg per hour: EUR {total_revenue/24:.2f}")
    
    print(f"\nSoC:")
    print(f"  Initial: {soc_init:.1%}")
    print(f"  Final: {soc_current:.1%}")
    print(f"  Min: {history_df['soc'].min():.1%}")
    print(f"  Max: {history_df['soc'].max():.1%}")
    print(f"  Violations (<10% or >95%): {len(history_df[(history_df['soc'] < 0.10) | (history_df['soc'] > 0.95)])}")
    
    print(f"\nPower:")
    print(f"  P_batt range: {history_df['P_batt_mw'].min():.3f} to {history_df['P_batt_mw'].max():.3f} MW")
    print(f"  P_grid avg: {history_df['P_grid_mw'].mean():.3f} MW")
    
    print(f"\nEnergy:")
    total_energy_charged = history_df[history_df['P_batt_mw'] > 0]['energy_mwh'].sum() * 0.25
    total_energy_discharged = -history_df[history_df['P_batt_mw'] < 0]['energy_mwh'].sum() * 0.25
    print(f"  Total charged: {total_energy_charged:.3f} MWh")
    print(f"  Total discharged: {total_energy_discharged:.3f} MWh")
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 5. SAUVEGARDER RÉSULTATS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    
    # 1. CSV
    history_df.to_csv('tests/simulation_trace_24h.csv', index=False)
    print("\n✅ CSV saved: tests/simulation_trace_24h.csv")
    
    # 2. JSON détaillé
    output_json = {
        "meta": {
            "timestamp": datetime.now().isoformat(),
            "test": "test_3_simulate_execution",
            "duration_hours": 24,
            "timesteps": 96,
            "dt_minutes": 15
        },
        "inputs": {
            "price_forecast": price_forecast.tolist(),
            "pv_forecast": pv_forecast.tolist(),
            "demand_forecast": demand_forecast.tolist(),
            "P_batt_schedule": P_batt_schedule.tolist(),
            "soc_init": float(soc_init)
        },
        "summary": {
            "total_revenue_eur": float(total_revenue),
            "avg_revenue_per_hour": float(total_revenue / 24),
            "final_soc": float(soc_current),
            "initial_soc": float(soc_init),
            "soc_min": float(history_df['soc'].min()),
            "soc_max": float(history_df['soc'].max()),
            "p_batt_min_mw": float(history_df['P_batt_mw'].min()),
            "p_batt_max_mw": float(history_df['P_batt_mw'].max()),
            "optimizer_objective": float(opt_data['results'].get('objective_value', 0))  # ✅ AJOUT
        },
        "trace": json.loads(history_df.to_json(orient='records'))
    }
    

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 6. CRÉER RAPPORT
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    total_energy_charged = history_df[history_df['P_batt_mw'] > 0]['P_batt_mw'].sum() * 0.25
    total_energy_discharged = -history_df[history_df['P_batt_mw'] < 0]['P_batt_mw'].sum() * 0.25
    
    report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    24h EXECUTION SIMULATION REPORT                           ║
╚══════════════════════════════════════════════════════════════════════════════╝

📊 REVENUE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total Revenue:           EUR {total_revenue:+.2f}
Average per 15min:       EUR {total_revenue/96:.2f}
Average per hour:        EUR {total_revenue/24:.2f}
Optimizer Objective:     EUR {opt_data['results'].get('objective_value', 'N/A')}

🔋 STATE OF CHARGE (SoC)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Initial:                 {soc_init:.1%}
Final:                   {soc_current:.1%}
Min:                     {history_df['soc'].min():.1%}
Max:                     {history_df['soc'].max():.1%}
Violations (<10%):       {len(history_df[history_df['soc'] < 0.10])}
Violations (>95%):       {len(history_df[history_df['soc'] > 0.95])}
✅ Status: {"PASS" if len(history_df[(history_df['soc'] < 0.10) | (history_df['soc'] > 0.95)]) == 0 else "FAIL"}

⚡ POWER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
P_batt Min:              {history_df['P_batt_mw'].min():.3f} MW (discharge)
P_batt Max:              {history_df['P_batt_mw'].max():.3f} MW (charge)
P_grid Avg:              {history_df['P_grid_mw'].mean():.3f} MW

📈 ENERGY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total Charged:           {total_energy_charged:.3f} MWh
Total Discharged:        {total_energy_discharged:.3f} MWh
Net:                     {total_energy_discharged - total_energy_charged:.3f} MWh

💰 PRICE STATISTICS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Min Price:               EUR {price_forecast.min():.2f} /MWh
Max Price:               EUR {price_forecast.max():.2f} /MWh
Avg Price:               EUR {price_forecast.mean():.2f} /MWh

📁 OUTPUT FILES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ tests/simulation_trace_24h.csv
✅ tests/simulation_results_24h.json
✅ tests/SIMULATION_REPORT_24h.txt

Generated: {datetime.now().isoformat()}
"""










    with open('tests/simulation_results_24h.json', 'w') as f:
        json.dump(output_json, f, indent=2)
    
    print("✅ JSON saved: tests/simulation_results_24h.json")
      




    with open('tests/SIMULATION_REPORT_24h.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print("✅ Report saved: tests/SIMULATION_REPORT_24h.txt")
    
    print("\n" + report)
    
    return True


if __name__ == '__main__':
    success = simulate_execution()
    exit(0 if success else 1)
    