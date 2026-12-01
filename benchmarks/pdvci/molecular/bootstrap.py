"""Use monorepo sources for cache-only molecular benchmark preparation."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
for path in (ROOT/'packages').glob('*/src'):
    sys.path.insert(0,str(path))
