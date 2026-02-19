# Configuration file for BESS MPC project

# ========================================
# BATTERY PARAMETERS
# ========================================

BATTERY = {
    'capacity_kwh': 100,      # kWh
    'max_power_kw': 50,       # kW
    'min_soc': 0.20,          # ✅ 20% minimum (plus conservateur)
    'max_soc': 0.80,          # ✅ 80% maximum (prolonge durée de vie)
    'efficiency_charge': 0.95,
    'efficiency_discharge': 0.95,
    'degradation_rate': 0.0001,
}
# ========================================
# MPC PARAMETERS
# ========================================

MPC = {
    'horizon_steps': 16,              # 16 steps * 15min = 4 hours
    'resolution_minutes': 15,         # Timestep resolution
    'solver': 'ipopt',                # Optimization solver
    'max_iter': 100,                  # Max iterations
    'tolerance': 1e-6,                # Convergence tolerance
}

# ========================================
# MARKET PARAMETERS
# ========================================

MARKET = {
    'min_price_eur_mwh': 20,          # Minimum possible price
    'max_price_eur_mwh': 300,         # Maximum possible price
    'trading_fee_pct': 0.5,           # Trading fee %
    'balancing_charge_eur_mwh': 5,    # Grid balancing fee
}

# ========================================
# GRID PARAMETERS
# ========================================

GRID = {
    'nominal_voltage_v': 400,         # Nominal voltage (3-phase)
    'voltage_tolerance_v': 50,        # ±50V tolerance
    'nominal_frequency_hz': 50,       # Nominal frequency
    'frequency_tolerance_hz': 1.0,    # ±1 Hz tolerance
    'max_power_ramp_kw_per_min': 25,  # Power ramp limit
}

# ========================================
# SIMULATION PARAMETERS
# ========================================

SIMULATION = {
    'days_to_simulate': 7,            # Number of days
    'timesteps_per_day': 96,          # 24h / 15min
    'speed_factor': 1.0,              # 1 = real-time, >1 = faster
    'random_seed': 42,                # Reproducibility
}

# ========================================
# FORECAST PARAMETERS
# ========================================

FORECAST = {
    'pv_rmse_percent': 10,            # PV forecast error
    'demand_rmse_percent': 5,         # Demand forecast error
    'price_rmse_percent': 8,          # Price forecast error
    'forecast_hours_ahead': 24,       # How far ahead we forecast
}

# ========================================
# CONTROL PARAMETERS
# ========================================

CONTROL = {
    'enable_mpc': True,               # Enable MPC controller
    'enable_rl': False,               # Enable RL layer (future)
    'failsafe_mode': 'idle',          # idle, discharge, charge
    'emergency_shutdown_soc_low': 0.05,
    'emergency_shutdown_soc_high': 1.0,
}

# ========================================
# LOGGING & MONITORING
# ========================================

LOGGING = {
    'log_level': 'INFO',              # DEBUG, INFO, WARNING, ERROR
    'log_file': 'logs/bess_mpc.log',
    'save_results': True,
    'results_path': 'data/results',
    'plot_results': True,
}

# ========================================
# COMMUNICATION (Level 1 HIL)
# ========================================

COMMUNICATION = {
    'grid_server_host': 'localhost',
    'grid_server_port': 5000,
    'mpc_client_host': 'localhost',
    'mpc_client_port': 5001,
    'socket_timeout_s': 5,
    'buffer_size': 4096,
}

# ========================================
# BESS HARDWARE (Level 3 Pilot)
# ========================================

HARDWARE = {
    'bess_ip': '192.168.1.100',
    'bess_port': 8080,
    'bess_protocol': 'modbus',        # modbus, opcua, rest
    'update_interval_s': 900,         # 15 minutes
    'heartbeat_interval_s': 30,
    'emergency_stop_gpio': 17,        # GPIO pin for E-stop
}

# ========================================
# RL PARAMETERS (Future)
# ========================================

RL = {
    'algorithm': 'PPO',               # PPO, A3C, DQN
    'learning_rate': 1e-4,
    'gamma': 0.99,                    # Discount factor
    'gae_lambda': 0.95,               # GAE parameter
    'reward_scale': 1.0,
}

print("✅ Configuration loaded successfully")
