"""
LEVEL 1: HARDWARE-IN-LOOP
MPC Controller Client
Connects to grid simulator and sends control commands
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import socket
import json
import time
import numpy as np
import logging
from datetime import datetime
from collections import deque

from common.config import COMMUNICATION, BATTERY, MPC
from common.utils import setup_logging
from common.mpc_solver import MPCController

logger = setup_logging(__name__)


class MPCControllerClient:
    """
    MPC Controller running in real-time
    Connects to grid simulator via sockets
    """
    
    def __init__(self, host='localhost', port=5000):
        self.host = host
        self.port = port
        self.socket = None
        self.connected = False
        
        # MPC solver
        self.mpc = MPCController(
            horizon=16,
            capacity=BATTERY['capacity_kwh'],
            max_power=BATTERY['max_power_kw']
        )
        
        # State history for forecasting
        self.pv_history = deque(maxlen=96)
        self.demand_history = deque(maxlen=96)
        self.price_history = deque(maxlen=96)
        
        logger.info("MPC Controller initialized")
    
    def connect(self):
        """Connect to grid simulator"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.host, self.port))
            self.connected = True
            logger.info(f"✅ Connected to grid simulator at {self.host}:{self.port}")
            return True
        except Exception as e:
            logger.error(f"❌ Connection failed: {e}")
            return False
    
    def build_forecast(self, current_state, historical_data=None):
        """
        Build forecast for MPC
        
        Simple strategy: use recent patterns + current trends
        """
        
        hour_of_day = current_state['hour']
        
        # Simple seasonal forecast based on hour
        forecast_hours = 4  # 4 hours ahead
        horizon = MPC['horizon_steps']
        
        price_forecast = []
        pv_forecast = []
        demand_forecast = []
        
        for i in range(horizon):
            future_hour = (hour_of_day + i * 0.25) % 24
            
            # PV: sine wave peak at noon
            pv_base = 50 * max(np.sin((future_hour - 6) * np.pi / 12), 0)
            pv_forecast.append(pv_base + np.random.normal(0, 2))
            
            # Demand: elevated during day
            if 6 <= future_hour < 23:
                demand_base = 45 + 10 * np.sin((future_hour - 12) * np.pi / 12)
            else:
                demand_base = 35
            demand_forecast.append(demand_base + np.random.normal(0, 1))
            
            # Price: spiky at peaks
            price_base = 100 + 50 * np.sin((future_hour - 12) * np.pi / 12)
            if future_hour in [7, 18]:
                price_base += 40
            price_forecast.append(max(price_base + np.random.normal(0, 3), 20))
        
        return {
            'price': np.array(price_forecast),
            'pv': np.array(pv_forecast),
            'demand': np.array(demand_forecast),
        }
    
    def compute_action(self, state, forecast):
        """Compute MPC action"""
        
        try:
            mpc_state = {
                'soc': state['soc_pct'] / 100,  # Convert to 0-1
                'voltage': 400,
            }
            
            action = self.mpc.compute(mpc_state, forecast)
            
            logger.debug(f"MPC computed action: {action:.1f}kW")
            return action
        
        except Exception as e:
            logger.error(f"MPC computation failed: {e}")
            return 0.0
    
    def send_command(self, power_kw):
        """Send command to grid simulator"""
        
        try:
            command = {
                'type': 'command',
                'power_kw': float(power_kw),
                'timestamp': datetime.now().isoformat(),
            }
            
            self.socket.sendall(json.dumps(command).encode() + b'\n')
            logger.debug(f"Sent command: P={power_kw:.1f}kW")
            
            return True
        
        except Exception as e:
            logger.error(f"Failed to send command: {e}")
            return False
    
    def run(self, num_steps=None):
        """Main control loop"""
        
        if num_steps is None:
            num_steps = 96 * 7  # 7 days
        
        logger.info(f"Starting control loop: {num_steps} steps")
        
        step = 0
        total_revenue = 0
        
        try:
            while step < num_steps:
                # Receive state from simulator
                try:
                    data = self.socket.recv(1024).decode()
                    if not data:
                        break
                    
                    state = json.loads(data.strip())
                    
                    # Add to history
                    self.pv_history.append(state['pv'])
                    self.demand_history.append(state['demand'])
                    self.price_history.append(state['price'])
                    
                    # Build forecast
                    forecast = self.build_forecast(state)
                    
                    # Compute MPC action
                    action = self.compute_action(state, forecast)
                    
                    # Send command
                    self.send_command(action)
                    
                    # Log
                    logger.info(
                        f"Step {state['step']:4d}: "
                        f"SoC={state['soc_pct']:5.1f}% | "
                        f"P={action:+6.1f}kW | "
                        f"PV={state['pv']:5.1f}kW | "
                        f"Demand={state['demand']:5.1f}kW | "
                        f"Price=€{state['price']:6.1f}/MWh"
                    )
                    
                    step += 1
                
                except json.JSONDecodeError:
                    logger.error("JSON decode error")
                except Exception as e:
                    logger.error(f"Receive error: {e}")
                    break
        
        except KeyboardInterrupt:
            logger.info("Control loop interrupted")
        
        finally:
            logger.info(f"✅ Control loop complete: {step} steps executed")
    
    def close(self):
        """Close connection"""
        if self.socket:
            self.socket.close()
        self.connected = False


def main():
    """Main entry point"""
    
    logger.info("╔════════════════════════════════════════════╗")
    logger.info("║  LEVEL 1: HARDWARE-IN-LOOP                ║")
    logger.info("║  MPC Controller Client                    ║")
    logger.info("╚════════════════════════════════════════════╝\n")
    
    # Wait a bit for server to start
    logger.info("Waiting for grid simulator...")
    time.sleep(2)
    
    controller = MPCControllerClient(
        host=COMMUNICATION['grid_server_host'],
        port=COMMUNICATION['grid_server_port']
    )
    
    try:
        if controller.connect():
            controller.run(num_steps=96 * 3)  # 3 days
        else:
            logger.error("Failed to connect to grid simulator")
    
    except KeyboardInterrupt:
        logger.info("Shutdown...")
    
    finally:
        controller.close()


if __name__ == '__main__':
    main()
