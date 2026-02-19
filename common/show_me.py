# run_with_battery.py
import argparse
from pathlib import Path
import sys

# Ajouter le dossier courant au path
sys.path.insert(0, str(Path(__file__).parent))
import mpc_cvar_directional as mpc

def main():
    parser = argparse.ArgumentParser(description="Run MPC-CVaR with custom battery parameters")
    parser.add_argument('--da_data', required=True)
    parser.add_argument('--id_data', required=True)
    parser.add_argument('--id_model', required=True)
    parser.add_argument('--da_model', default='../models/lstm_studentt_20260202_163420.pt')
    parser.add_argument('--days', type=int, default=60)
    
    # Paramètres batterie
    parser.add_argument('--CAPACITY_KWH', type=float, default=2000)
    parser.add_argument('--MAX_POWER_KW', type=float, default=900)
    parser.add_argument('--SOC_MIN', type=float, default=0.20)
    parser.add_argument('--SOC_MAX', type=float, default=0.80)
    parser.add_argument('--SOC_INIT', type=float, default=0.50)
    parser.add_argument('--EFF_CHARGE', type=float, default=0.95)
    parser.add_argument('--EFF_DISCHARGE', type=float, default=0.95)
    parser.add_argument('--DT', type=float, default=0.25)

    # CasADi options
    parser.add_argument('--use_casadi', action='store_true', default=True)
    parser.add_argument('--no_casadi', action='store_true')

    args = parser.parse_args()

    # Injecter dans le module MPC
    mpc.CAPACITY_KWH = args.CAPACITY_KWH
    mpc.MAX_POWER_KW = args.MAX_POWER_KW
    mpc.SOC_MIN = args.SOC_MIN
    mpc.SOC_MAX = args.SOC_MAX
    mpc.SOC_INIT = args.SOC_INIT
    mpc.EFF_CHARGE = args.EFF_CHARGE
    mpc.EFF_DISCHARGE = args.EFF_DISCHARGE
    mpc.DT = args.DT

    # Variables dérivées
    mpc.CAPACITY_MWH = mpc.CAPACITY_KWH / 1000
    mpc.POWER_MW = mpc.MAX_POWER_KW / 1000
    mpc.STEP_MWH = mpc.POWER_MW * mpc.DT
    mpc.SOC_STEP = mpc.STEP_MWH / mpc.CAPACITY_MWH
    mpc.SOC_USABLE = mpc.SOC_MAX - mpc.SOC_MIN
    mpc.SOC_SAFETY_MARGIN = 0.02
    mpc.HALF_CYCLE_LOSS = 1.0 - mpc.EFF_CHARGE
    mpc.ROUND_TRIP_EFF = mpc.EFF_CHARGE * mpc.EFF_DISCHARGE

    # CasADi
    mpc.USE_CASADI = args.use_casadi and not args.no_casadi

    # Appeler le main original
    mpc.main()

if __name__ == '__main__':
    main()
