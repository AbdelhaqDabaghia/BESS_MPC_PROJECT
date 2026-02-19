#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
ANALYSE STATISTIQUE DU MODÈLE LSTM
Vérifie si la corrélation forecast/réel est systématiquement > 0.7
═══════════════════════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

CSV_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_with_forecasts_ML.csv"
RESULTS_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\results"
CORRELATION_THRESHOLD = 0.7  # Seuil minimum acceptable

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODEL AND DATA
# ═══════════════════════════════════════════════════════════════════════════════

print("="*80)
print("ANALYSE STATISTIQUE - CORRÉLATION LSTM vs RÉEL")
print("="*80)

# Load data
print("\n[1/4] Chargement des données...")
df = pd.read_csv(CSV_PATH)
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime')
print(f"✓ {len(df):,} enregistrements chargés")
print(f"  Période: {df['datetime'].min()} → {df['datetime'].max()}")

# Load forecaster
print("\n[2/4] Chargement du modèle LSTM...")
import sys
sys.path.insert(0, r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT")

from common.price_forecaster_lstm import load_price_forecaster
forecaster = load_price_forecaster()
print("✓ Modèle LSTM chargé")

# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSE SUR TOUS LES JOURS DISPONIBLES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[3/4] Analyse de tous les jours disponibles...")

# Get unique dates with enough data
date_counts = df.groupby(df['datetime'].dt.date).size()
valid_dates = date_counts[date_counts >= 96].index.tolist()

# Need 96 points before for context, so skip first day
valid_dates = [d for d in valid_dates if df[df['datetime'].dt.date == d].index[0] >= 96]

print(f"  Jours analysables: {len(valid_dates)}")

# Store results
results = []
errors = []

for i, target_date in enumerate(valid_dates):
    try:
        # Get day data
        date_mask = df['datetime'].dt.date == target_date
        day_data = df[date_mask].copy()
        
        if len(day_data) < 96:
            continue
        
        # Get context (96 points before)
        target_idx = df[date_mask].index[0]
        context_data = df.iloc[target_idx-96:target_idx].copy()
        
        # Prepare input
        df_input = context_data[['datetime', 'price', 'hour']].copy()
        df_input = df_input.rename(columns={'datetime': 'timestamp'})
        
        # Run prediction
        forecast = forecaster.get_forecast_da_24h(df_input)
        real_prices = day_data['price'].values[:96]
        
        # Calculate metrics
        correlation = np.corrcoef(forecast, real_prices)[0, 1]
        mae = np.mean(np.abs(forecast - real_prices))
        rmse = np.sqrt(np.mean((forecast - real_prices)**2))
        
        # Rank correlation (Spearman) - mesure les tendances
        rank_corr, _ = stats.spearmanr(forecast, real_prices)
        
        # Direction accuracy (% de fois où forecast et réel vont dans la même direction)
        forecast_diff = np.diff(forecast)
        real_diff = np.diff(real_prices)
        direction_match = np.mean(np.sign(forecast_diff) == np.sign(real_diff)) * 100
        
        results.append({
            'date': target_date,
            'correlation': correlation,
            'rank_correlation': rank_corr,
            'direction_accuracy': direction_match,
            'mae': mae,
            'rmse': rmse,
            'price_volatility': np.std(real_prices),
            'price_mean': np.mean(real_prices)
        })
        
        # Progress
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(valid_dates)} days...")
            
    except Exception as e:
        errors.append({'date': target_date, 'error': str(e)})

print(f"\n✓ Analyse terminée: {len(results)} jours analysés, {len(errors)} erreurs")

# Convert to DataFrame
results_df = pd.DataFrame(results)
results_df['date'] = pd.to_datetime(results_df['date'])

# ═══════════════════════════════════════════════════════════════════════════════
# STATISTIQUES
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[4/4] Calcul des statistiques...")

print("\n" + "="*80)
print("📊 RÉSULTATS STATISTIQUES")
print("="*80)

# Correlation stats
corr_mean = results_df['correlation'].mean()
corr_std = results_df['correlation'].std()
corr_median = results_df['correlation'].median()
corr_min = results_df['correlation'].min()
corr_max = results_df['correlation'].max()

# Threshold analysis
n_above_07 = (results_df['correlation'] > 0.7).sum()
n_above_05 = (results_df['correlation'] > 0.5).sum()
n_above_03 = (results_df['correlation'] > 0.3).sum()
n_negative = (results_df['correlation'] < 0).sum()
n_total = len(results_df)

pct_above_07 = n_above_07 / n_total * 100
pct_above_05 = n_above_05 / n_total * 100
pct_above_03 = n_above_03 / n_total * 100
pct_negative = n_negative / n_total * 100

print(f"""
╔══════════════════════════════════════════════════════════════════╗
║                    CORRÉLATION (Pearson)                         ║
╠══════════════════════════════════════════════════════════════════╣
║  Moyenne:     {corr_mean:>8.4f}                                        ║
║  Médiane:     {corr_median:>8.4f}                                        ║
║  Écart-type:  {corr_std:>8.4f}                                        ║
║  Min:         {corr_min:>8.4f}                                        ║
║  Max:         {corr_max:>8.4f}                                        ║
╠══════════════════════════════════════════════════════════════════╣
║                    DISTRIBUTION                                  ║
╠══════════════════════════════════════════════════════════════════╣
║  Corr > 0.7:  {n_above_07:>5} / {n_total} jours  ({pct_above_07:>5.1f}%)  {'✅ BON' if pct_above_07 > 50 else '⚠️ INSUFFISANT'}       ║
║  Corr > 0.5:  {n_above_05:>5} / {n_total} jours  ({pct_above_05:>5.1f}%)                  ║
║  Corr > 0.3:  {n_above_03:>5} / {n_total} jours  ({pct_above_03:>5.1f}%)                  ║
║  Corr < 0:    {n_negative:>5} / {n_total} jours  ({pct_negative:>5.1f}%)  {'❌ DANGER' if pct_negative > 10 else '✅ OK'}         ║
╚══════════════════════════════════════════════════════════════════╝
""")

# Rank correlation (Spearman) - meilleure mesure des tendances
rank_corr_mean = results_df['rank_correlation'].mean()
pct_rank_above_07 = (results_df['rank_correlation'] > 0.7).sum() / n_total * 100

# Direction accuracy
dir_acc_mean = results_df['direction_accuracy'].mean()
pct_dir_above_60 = (results_df['direction_accuracy'] > 60).sum() / n_total * 100

print(f"""
╔══════════════════════════════════════════════════════════════════╗
║              MÉTRIQUES DE TENDANCE (PLUS IMPORTANTES)            ║
╠══════════════════════════════════════════════════════════════════╣
║  Corrélation de rang (Spearman):                                 ║
║    Moyenne:           {rank_corr_mean:>6.4f}                               ║
║    % jours > 0.7:     {pct_rank_above_07:>5.1f}%                                ║
╠══════════════════════════════════════════════════════════════════╣
║  Précision de direction (même sens forecast/réel):               ║
║    Moyenne:           {dir_acc_mean:>5.1f}%                                 ║
║    % jours > 60%:     {pct_dir_above_60:>5.1f}%                                ║
╚══════════════════════════════════════════════════════════════════╝
""")

# MAE stats
mae_mean = results_df['mae'].mean()
mae_median = results_df['mae'].median()

print(f"""
╔══════════════════════════════════════════════════════════════════╗
║                    ERREUR ABSOLUE (MAE)                          ║
╠══════════════════════════════════════════════════════════════════╣
║  Moyenne:     {mae_mean:>8.2f} EUR/MWh                                 ║
║  Médiane:     {mae_median:>8.2f} EUR/MWh                                 ║
╚══════════════════════════════════════════════════════════════════╝
""")

# ═══════════════════════════════════════════════════════════════════════════════
# VERDICT FINAL
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*80)
print("🎯 VERDICT FINAL")
print("="*80)

# Scoring
score = 0
max_score = 5

# Criterion 1: Mean correlation > 0.5
if corr_mean > 0.5:
    score += 1
    print(f"✅ Corrélation moyenne ({corr_mean:.3f}) > 0.5")
else:
    print(f"❌ Corrélation moyenne ({corr_mean:.3f}) < 0.5")

# Criterion 2: >50% days with correlation > 0.7
if pct_above_07 > 50:
    score += 1
    print(f"✅ {pct_above_07:.1f}% des jours ont corrélation > 0.7")
else:
    print(f"❌ Seulement {pct_above_07:.1f}% des jours ont corrélation > 0.7")

# Criterion 3: <10% negative correlations
if pct_negative < 10:
    score += 1
    print(f"✅ Seulement {pct_negative:.1f}% de corrélations négatives")
else:
    print(f"❌ {pct_negative:.1f}% de corrélations négatives (trop!)")

# Criterion 4: Direction accuracy > 55%
if dir_acc_mean > 55:
    score += 1
    print(f"✅ Précision de direction ({dir_acc_mean:.1f}%) > 55%")
else:
    print(f"❌ Précision de direction ({dir_acc_mean:.1f}%) < 55%")

# Criterion 5: MAE < 30
if mae_mean < 30:
    score += 1
    print(f"✅ MAE moyen ({mae_mean:.2f}) < 30 EUR/MWh")
else:
    print(f"❌ MAE moyen ({mae_mean:.2f}) > 30 EUR/MWh")

print(f"\n{'='*80}")
print(f"SCORE FINAL: {score}/{max_score}")

if score >= 4:
    print("🟢 EXCELLENT - Le modèle capture bien les tendances pour l'arbitrage")
    print("   → Peut être utilisé en production avec confiance")
elif score >= 3:
    print("🟡 ACCEPTABLE - Le modèle est utilisable mais avec prudence")
    print("   → Recommandé d'améliorer encore le modèle")
elif score >= 2:
    print("🟠 INSUFFISANT - Le modèle a besoin d'amélioration")
    print("   → Ne pas utiliser en production sans amélioration")
else:
    print("🔴 ÉCHEC - Le modèle ne capture pas les tendances")
    print("   → Revoir l'architecture ou les features")

# ═══════════════════════════════════════════════════════════════════════════════
# ANALYSE PAR PÉRIODE
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*80)
print("📅 ANALYSE PAR PÉRIODE")
print("="*80)

results_df['month'] = results_df['date'].dt.to_period('M')
monthly_stats = results_df.groupby('month').agg({
    'correlation': ['mean', 'std', lambda x: (x > 0.7).mean() * 100],
    'direction_accuracy': 'mean',
    'mae': 'mean'
}).round(3)

monthly_stats.columns = ['Corr_Mean', 'Corr_Std', 'Pct_Above_0.7', 'Dir_Acc', 'MAE']
print("\nPerformance mensuelle:")
print(monthly_stats.to_string())

# Identify best/worst periods
best_month = monthly_stats['Corr_Mean'].idxmax()
worst_month = monthly_stats['Corr_Mean'].idxmin()

print(f"\n✅ Meilleur mois: {best_month} (corr={monthly_stats.loc[best_month, 'Corr_Mean']:.3f})")
print(f"❌ Pire mois:    {worst_month} (corr={monthly_stats.loc[worst_month, 'Corr_Mean']:.3f})")

# ═══════════════════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*80)
print("📊 Génération des graphiques...")
print("="*80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Analyse Statistique du Modèle LSTM - Corrélation Forecast vs Réel', fontsize=14, fontweight='bold')

# 1. Distribution des corrélations
ax1 = axes[0, 0]
ax1.hist(results_df['correlation'], bins=50, color='steelblue', edgecolor='white', alpha=0.7)
ax1.axvline(x=0.7, color='green', linestyle='--', linewidth=2, label='Seuil 0.7')
ax1.axvline(x=corr_mean, color='red', linestyle='-', linewidth=2, label=f'Moyenne ({corr_mean:.3f})')
ax1.axvline(x=0, color='black', linestyle='-', linewidth=1)
ax1.set_xlabel('Corrélation')
ax1.set_ylabel('Nombre de jours')
ax1.set_title('Distribution des Corrélations')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Corrélation dans le temps
ax2 = axes[0, 1]
ax2.plot(results_df['date'], results_df['correlation'], alpha=0.5, linewidth=0.5)
ax2.axhline(y=0.7, color='green', linestyle='--', label='Seuil 0.7')
ax2.axhline(y=0, color='red', linestyle='-', linewidth=1)
# Rolling mean
rolling_corr = results_df['correlation'].rolling(30).mean()
ax2.plot(results_df['date'], rolling_corr, color='orange', linewidth=2, label='Moyenne mobile 30j')
ax2.set_xlabel('Date')
ax2.set_ylabel('Corrélation')
ax2.set_title('Corrélation au cours du temps')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Corrélation vs Volatilité des prix
ax3 = axes[0, 2]
scatter = ax3.scatter(results_df['price_volatility'], results_df['correlation'], 
                       c=results_df['mae'], cmap='RdYlGn_r', alpha=0.5, s=20)
ax3.axhline(y=0.7, color='green', linestyle='--')
ax3.set_xlabel('Volatilité des prix (EUR/MWh)')
ax3.set_ylabel('Corrélation')
ax3.set_title('Corrélation vs Volatilité')
plt.colorbar(scatter, ax=ax3, label='MAE')
ax3.grid(True, alpha=0.3)

# 4. Direction accuracy distribution
ax4 = axes[1, 0]
ax4.hist(results_df['direction_accuracy'], bins=50, color='coral', edgecolor='white', alpha=0.7)
ax4.axvline(x=50, color='red', linestyle='--', linewidth=2, label='Random (50%)')
ax4.axvline(x=dir_acc_mean, color='blue', linestyle='-', linewidth=2, label=f'Moyenne ({dir_acc_mean:.1f}%)')
ax4.set_xlabel('Précision de direction (%)')
ax4.set_ylabel('Nombre de jours')
ax4.set_title('Distribution de la Précision de Direction')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Pearson vs Spearman correlation
ax5 = axes[1, 1]
ax5.scatter(results_df['correlation'], results_df['rank_correlation'], alpha=0.5, s=20)
ax5.plot([0, 1], [0, 1], 'r--', label='y=x')
ax5.axvline(x=0.7, color='green', linestyle='--', alpha=0.5)
ax5.axhline(y=0.7, color='green', linestyle='--', alpha=0.5)
ax5.set_xlabel('Corrélation Pearson')
ax5.set_ylabel('Corrélation Spearman (rang)')
ax5.set_title('Pearson vs Spearman')
ax5.legend()
ax5.grid(True, alpha=0.3)

# 6. Monthly performance
ax6 = axes[1, 2]
monthly_corr = results_df.groupby(results_df['date'].dt.to_period('M'))['correlation'].mean()
colors = ['green' if c > 0.7 else 'orange' if c > 0.5 else 'red' for c in monthly_corr.values]
bars = ax6.bar(range(len(monthly_corr)), monthly_corr.values, color=colors, alpha=0.7)
ax6.axhline(y=0.7, color='green', linestyle='--', label='Seuil 0.7')
ax6.axhline(y=0.5, color='orange', linestyle='--', label='Seuil 0.5')
ax6.set_xlabel('Mois')
ax6.set_ylabel('Corrélation moyenne')
ax6.set_title('Performance mensuelle')
ax6.set_xticks(range(0, len(monthly_corr), max(1, len(monthly_corr)//12)))
ax6.set_xticklabels([str(monthly_corr.index[i]) for i in range(0, len(monthly_corr), max(1, len(monthly_corr)//12))], rotation=45)
ax6.legend()
ax6.grid(True, alpha=0.3)

plt.tight_layout()

# Save
import os
os.makedirs(RESULTS_DIR, exist_ok=True)
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
save_path = os.path.join(RESULTS_DIR, f'lstm_correlation_analysis_{timestamp}.png')
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"✓ Graphique sauvegardé: {save_path}")

# Save detailed results to CSV
csv_path = os.path.join(RESULTS_DIR, f'lstm_daily_analysis_{timestamp}.csv')
results_df.to_csv(csv_path, index=False)
print(f"✓ Résultats CSV: {csv_path}")

plt.show()

# ═══════════════════════════════════════════════════════════════════════════════
# RECOMMANDATIONS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "="*80)
print("💡 RECOMMANDATIONS")
print("="*80)

if pct_above_07 < 50:
    print("""
Pour améliorer la corrélation:

1. FEATURES SUPPLÉMENTAIRES:
   - Ajouter plus de lags (lag 96 = même heure hier)
   - Ajouter lag 672 (même heure semaine dernière)
   - Ajouter la volatilité rolling 24h et 168h

2. ARCHITECTURE:
   - Augmenter LSTM_HIDDEN_SIZE à 128
   - Ajouter une deuxième couche LSTM
   - Ajouter Attention mechanism

3. DONNÉES:
   - Vérifier s'il y a des outliers extrêmes
   - Normaliser les features de manière plus robuste
   - Augmenter la fenêtre de contexte (168 au lieu de 96)

4. ENTRAÎNEMENT:
   - Réduire learning rate à 0.0001
   - Augmenter les epochs
   - Utiliser une loss qui pénalise les erreurs de direction
""")

print("\n" + "="*80)
print("✅ ANALYSE TERMINÉE")
print("="*80)