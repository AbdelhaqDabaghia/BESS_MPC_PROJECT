# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: tests/__init__.py
# DESCRIPTION: Package initializer pour le dossier tests
# ═══════════════════════════════════════════════════════════════════════════════
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .backtest_advanced import SimpleBacktester

__all__ = [
    'SimpleBacktester',
]