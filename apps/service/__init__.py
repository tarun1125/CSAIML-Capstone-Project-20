import sys
from pathlib import Path

# So the service also runs from a plain checkout, without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
