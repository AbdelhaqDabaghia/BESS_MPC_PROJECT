"""
LEVEL 3: REAL PILOT DEPLOYMENT
Framework for deploying MPC on real BESS hardware
Includes safety systems, monitoring, and OPC-UA integration
"""

import logging
import threading
import time
from datetime import datetime
from enum import Enum

from common.utils import setup_logging
from common.config import HARDWARE, BATTERY, CONTROL
from common.mpc_solver import MPCController

logger = setup_logging(__name__)


class OperatingMode(Enum):
    """Operating modes"""
    IDLE = 0
    CHARGING = 1
    DISCHARGING = 2
    EMERGENCY_STOP = 3


class BESSHardwareInterface:
    """
    Interface to real BESS hardware
    Supports: Modbus, OPC-UA, REST API, etc.
    """
    
    def __init__(self, protocol='modbus', bess_ip='192.168.1.100', bess_port=502):
        self.protocol = protocol
        self.ip = bess_ip
        self.port = bess_port
        self.connected = False
        
        logger.info(f"BESS Hardware Interface: {protocol} @ {bess_ip}:{bess_port}")
    
    def connect(self):
        """Connect to BESS"""
        logger.warning(f"STUB: Connect via {self.protocol} not implemented")
        logger.info("To implement:")
        logger.info("  - Modbus: pip install pymodbus")
        logger.info("  - OPC-UA: pip install opcua")
        logger.info("  - REST: pip install requests")
        return False
    
    def read_soc(self):
        """Read State of Charge"""
        logger.warning("STUB: Read SoC not implemented")
        return 0.5
    
    def read_voltage(self):
        """Read DC voltage"""
        logger.warning("STUB: Read voltage not implemented")
        return 400.0
    
    def read_current(self):
        """Read DC current"""
        logger.warning("STUB: Read current not implemented")
        return 0.0
    
    def read_temperature(self):
        """Read battery temperature"""
        logger.warning("STUB: Read temperature not implemented")
        return 25.0
    
    def write_setpoint(self, power_kw):
        """Write power setpoint"""
        logger.warning(f"STUB: Write setpoint {power_kw}kW not implemented")
        return True


class SafetySystem:
    """
    Safety monitoring and emergency shutdown
    Critical for real deployment
    """
    
    def __init__(self):
        self.emergency_stop = False
        self.fault_flags = {}
        self.voltage_exceeded = False
        self.temperature_exceeded = False
        
        logger.info("Safety system initialized")
    
    def check_state(self, voltage, current, temperature, soc):
        """Check for fault conditions"""
        
        faults = []
        
        # Voltage check
        if voltage < 350 or voltage > 450:
            self.voltage_exceeded = True
            faults.append(f"Voltage out of range: {voltage:.1f}V")
        else:
            self.voltage_exceeded = False
        
        # Temperature check
        if temperature > 60:  # Max 60°C
            self.temperature_exceeded = True
            faults.append(f"Temperature too high: {temperature:.1f}°C")
        else:
            self.temperature_exceeded = False
        
        # SoC check
        if soc < 0.05 or soc > 1.0:
            faults.append(f"SoC out of range: {soc*100:.1f}%")
        
        # Current check
        if abs(current) > BATTERY['max_power_kw'] * 1.1:  # 10% margin
            faults.append(f"Current exceeding limit: {current:.1f}A")
        
        if faults:
            for fault in faults:
                logger.error(f"⚠️ FAULT: {fault}")
            self.emergency_stop = True
        
        return len(faults) == 0
    
    def get_status(self):
        """Get safety status"""
        return {
            'emergency_stop': self.emergency_stop,
            'voltage_ok': not self.voltage_exceeded,
            'temperature_ok': not self.temperature_exceeded,
        }


class RealBESSController:
    """
    Production-ready MPC controller for real BESS
    """
    
    def __init__(self, bess_interface, safety_system):
        self.bess = bess_interface
        self.safety = safety_system
        self.mpc = MPCController()
        
        self.running = False
        self.mode = OperatingMode.IDLE
        self.last_command_time = None
        self.command_history = []
        
        logger.info("Real BESS Controller initialized")
    
    def initialize(self):
        """Initialize system"""
        logger.info("Initializing real BESS controller...")
        
        # Connect to hardware
        if not self.bess.connect():
            logger.error("❌ Failed to connect to BESS hardware")
            return False
        
        logger.info("✅ BESS hardware connected")
        
        # Check initial state
        soc = self.bess.read_soc()
        voltage = self.bess.read_voltage()
        temp = self.bess.read_temperature()
        
        logger.info(f"Initial state: SoC={soc*100:.1f}%, U={voltage:.1f}V, T={temp:.1f}°C")
        
        # Safety check
        if not self.safety.check_state(voltage, 0, temp, soc):
            logger.error("❌ Initial state failed safety check")
            return False
        
        logger.info("✅ System ready")
        return True
    
    def run_forever(self, forecast_provider=None):
        """
        Main control loop
        
        Args:
            forecast_provider: callable that returns forecast dict
        """
        
        logger.info("Starting control loop...")
        self.running = True
        
        try:
            while self.running:
                cycle_start = time.time()
                
                # ─────────────────────────────────
                # 1. Read state
                # ─────────────────────────────────
                
                soc = self.bess.read_soc()
                voltage = self.bess.read_voltage()
                current = self.bess.read_current()
                temp = self.bess.read_temperature()
                
                # ─────────────────────────────────
                # 2. Safety check
                # ─────────────────────────────────
                
                if not self.safety.check_state(voltage, current, temp, soc):
                    logger.error("❌ SAFETY FAULT - EMERGENCY STOP")
                    self.emergency_shutdown()
                    break
                
                # ─────────────────────────────────
                # 3. Get forecast
                # ─────────────────────────────────
                
                if forecast_provider:
                    forecast = forecast_provider()
                else:
                    forecast = self.get_default_forecast()
                
                # ─────────────────────────────────
                # 4. Compute MPC
                # ─────────────────────────────────
                
                state = {'soc': soc, 'voltage': voltage}
                
                try:
                    p_setpoint = self.mpc.compute(state, forecast)
                except Exception as e:
                    logger.error(f"MPC computation failed: {e}")
                    p_setpoint = 0
                
                # ─────────────────────────────────
                # 5. Apply command
                # ─────────────────────────────────
                
                if self.safety.emergency_stop:
                    p_setpoint = 0
                    logger.warning("Emergency stop active")
                
                self.bess.write_setpoint(p_setpoint)
                
                # Record
                self.command_history.append({
                    'timestamp': datetime.now(),
                    'soc': soc,
                    'power': p_setpoint,
                    'voltage': voltage,
                    'temperature': temp,
                })
                
                logger.info(
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    f"SoC={soc*100:5.1f}% | "
                    f"P={p_setpoint:+6.1f}kW | "
                    f"U={voltage:6.1f}V | "
                    f"T={temp:5.1f}°C"
                )
                
                # ─────────────────────────────────
                # 6. Wait for next cycle (15 min)
                # ─────────────────────────────────
                
                cycle_time = time.time() - cycle_start
                sleep_time = max(0, 900 - cycle_time)  # 15 min = 900s
                
                time.sleep(min(sleep_time, 1))  # Sleep max 1s at a time
        
        except KeyboardInterrupt:
            logger.info("Control loop interrupted by user")
        
        except Exception as e:
            logger.error(f"Control loop error: {e}")
        
        finally:
            self.emergency_shutdown()
    
    def emergency_shutdown(self):
        """Emergency shutdown"""
        logger.error("🛑 EMERGENCY SHUTDOWN")
        self.running = False
        
        # Set power to zero
        self.bess.write_setpoint(0)
        
        logger.info("System halted safely")
    
    def get_default_forecast(self):
        """Default forecast (should be replaced with real forecast)"""
        
        # Placeholder forecast
        import numpy as np
        
        return {
            'price': np.random.uniform(50, 150, 16),
            'pv': np.random.uniform(10, 50, 16),
            'demand': np.random.uniform(30, 50, 16),
        }
    
    def get_statistics(self):
        """Get controller statistics"""
        
        import pandas as pd
        
        df = pd.DataFrame(self.command_history)
        
        if len(df) > 0:
            return {
                'avg_power': df['power'].mean(),
                'max_power': df['power'].max(),
                'min_power': df['power'].min(),
                'avg_soc': df['soc'].mean(),
                'num_cycles': len(df),
                'total_energy_traded': abs(df['power']).sum() * 0.25 / 1000,
            }
        else:
            return {}


def main():
    """Example usage"""
    
    logger.info("╔════════════════════════════════════════════╗")
    logger.info("║  LEVEL 3: REAL BESS PILOT DEPLOYMENT      ║")
    logger.info("║  Production-Ready Framework               ║")
    logger.info("╚════════════════════════════════════════════╝\n")
    
    # Initialize components
    bess_interface = BESSHardwareInterface(
        protocol=HARDWARE['bess_protocol'],
        bess_ip=HARDWARE['bess_ip']
    )
    
    safety_system = SafetySystem()
    
    controller = RealBESSController(bess_interface, safety_system)
    
    # Initialize
    if controller.initialize():
        try:
            controller.run_forever()
        except KeyboardInterrupt:
            logger.info("Shutdown...")
    
    # Print statistics
    stats = controller.get_statistics()
    if stats:
        logger.info("\nController Statistics:")
        for key, value in stats.items():
            logger.info(f"  {key}: {value:.2f}")


if __name__ == '__main__':
    main()
