import sys
from pathlib import Path

# Asegura que la raíz del proyecto esté en sys.path para `from solution import ...`
sys.path.insert(0, str(Path(__file__).parent))
