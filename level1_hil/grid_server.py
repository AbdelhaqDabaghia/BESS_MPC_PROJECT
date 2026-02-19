"""
LEVEL 1: HARDWARE-IN-LOOP
Grid Simulator Server
Simulates grid and BESS, waits for MPC commands via socket
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import socket
import json
import time
import numpy as np
import logging
import threading
from datetime import datetime

from common.config import COMMUNICATION, BATTERY, SIMULATION
from common.utils import setup_logging

logger = setup_logging(__name__)


class GridSimulatorServer:
    """
    Simulates grid with realistic profiles
    Communicates with MPC controller via sockets
    """
    
    def __init__(self, host='localhost', port=5000, speed_factor=1.0):
        self.host = host
        self.port = port
        self.speed_factor = speed_factor
        self.socket = None
        self.running = False
        
        # State
        self.soc = 50  # kWh
        self.step_count = 0
        self.timestep_s = (15 * 60) / speed_factor  # Real timestep with speed factor
        
        # History for analysis
        self.history = []
        
        logger.info(f"Grid Simulator initialized: {host}:{port}")
    
    def generate_profiles(self, step):
        """Generate realistic grid profiles for timestep"""
        
        # Convert step to hour of day
        hour_of_day = (step * 15 / 60) % 24
        
        # PV profile (sine wave, peaks at noon)
        pv_base = 50 * np.maximum(np.sin((hour_of_day - 6) * np.pi / 12), 0)
        pv = pv_base + np.random.normal(0, 3)
        pv = max(pv, 0)
        
        # Demand profile
        if 6 <= hour_of_day < 23:  # Daytime demand
            demand_base = 45 + 10 * np.sin((hour_of_day - 12) * np.pi / 12)
        else:  # Night demand
            demand_base = 35
        
        demand = demand_base + np.random.normal(0, 2)
        demand = max(demand, 0)
        
        # Price profile (spiky, high at peaks)
        price_base = 100 + 50 * np.sin((hour_of_day - 12) * np.pi / 12)
        if hour_of_day in [7, 18]:  # Morning/evening peaks
            price_base += 40
        
        price = price_base + np.random.normal(0, 5)
        price = max(price, 20)
        
        return {
            'pv': float(pv),
            'demand': float(demand),
            'price': float(price),
            'hour': float(hour_of_day),
            'step': step,
        }
    
    def start(self):
        """Start server and listen for connections"""
        
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.host, self.port))
            self.socket.listen(1)
            
            logger.info(f"[GRID SERVER] Listening on {self.host}:{self.port}")
            logger.info(f"[GRID SERVER] Ready for MPC connection...")
            
            conn, addr = self.socket.accept()
            logger.info(f"[GRID SERVER] ✅ Connected to {addr}")
            
            self.running = True
            self.simulation_loop(conn)
        
        except Exception as e:
            logger.error(f"[GRID SERVER] ❌ Error: {e}")
        
        finally:
            if self.socket:
                self.socket.close()
            logger.info("[GRID SERVER] Shutdown")
    
    def simulation_loop(self, conn):
        """Main simulation loop"""
        
        try:
            while self.running:
                # Generate profiles
                profiles = self.generate_profiles(self.step_count)
                
                # Send state to MPC controller
                state_msg = {
                    'type': 'state',
                    'timestamp': datetime.now().isoformat(),
                    'step': self.step_count,
                    'soc': self.soc,
                    'soc_pct': 100 * self.soc / BATTERY['capacity_kwh'],
                    'pv': profiles['pv'],
                    'demand': profiles['demand'],
                    'price': profiles['price'],
                    'hour': profiles['hour'],
                }
                
                conn.sendall(json.dumps(state_msg).encode() + b'\n')
                logger.debug(f"[GRID] Sent state: SoC={self.soc:.1f}kWh, "
                           f"P_av={profiles['pv']:.1f}kW, Demand={profiles['demand']:.1f}kW")
                
                # Receive command from MPC
                try:
                    data = conn.recv(1024).decode()
                    if not data:
                        break
                    
                    command = json.loads(data.strip())
                    p_bess = float(command.get('power_kw', 0))
                    
                    logger.debug(f"[GRID] Received command: P={p_bess:.1f}kW")
                    
                    # Simulate timestep
                    self.step_simulation(p_bess, profiles)
                    
                    self.step_count += 1
                    
                    # Real-time delay
                    time.sleep(self.timestep_s)
                
                except json.JSONDecodeError:
                    logger.error("[GRID] JSON decode error")
                except Exception as e:
                    logger.error(f"[GRID] Receive error: {e}")
                    break
        
        except KeyboardInterrupt:
            logger.info("[GRID] Interrupted by user")
        
        finally:
            conn.close()
    
    def step_simulation(self, p_bess, profiles):
        """Simulate one timestep"""
        
        # Clip power
        p_bess = np.clip(p_bess, -BATTERY['max_power_kw'], BATTERY['max_power_kw'])
        
        # Update SoC (15 min = 0.25 h)
        energy_change = p_bess * 0.25 / 1000  # Convert kW to kWh
        self.soc += energy_change
        
        # Enforce SoC limits
        self.soc = np.clip(self.soc, 
                          BATTERY['min_soc'] * BATTERY['capacity_kwh'],
                          BATTERY['max_soc'] * BATTERY['capacity_kwh'])
        
        # Calculate revenue
        revenue = -p_bess * profiles['price'] * 0.25 / 1000  # €
        
        # Record
        self.history.append({
            'step': self.step_count,
            'soc': self.soc,
            'power': p_bess,
            'pv': profiles['pv'],
            'demand': profiles['demand'],
            'price': profiles['price'],
            'revenue': revenue,
        })
        
        logger.info(f"[GRID] Step {self.step_count}: "
                   f"SoC={self.soc:.1f}kWh ({100*self.soc/BATTERY['capacity_kwh']:.1f}%), "
                   f"P={p_bess:+.1f}kW, "
                   f"Revenue=€{revenue:.2f}")


def main():
    """Main entry point"""
    
    logger.info("╔════════════════════════════════════════════╗")
    logger.info("║  LEVEL 1: HARDWARE-IN-LOOP                ║")
    logger.info("║  Grid Simulator Server                    ║")
    logger.info("╚════════════════════════════════════════════╝\n")
    
    server = GridSimulatorServer(
        host=COMMUNICATION['grid_server_host'],
        port=COMMUNICATION['grid_server_port'],
        speed_factor=SIMULATION['speed_factor']
    )
    
    try:
        server.start()
    except KeyboardInterrupt:
        logger.info("Shutdown...")


if __name__ == '__main__':
    main()
