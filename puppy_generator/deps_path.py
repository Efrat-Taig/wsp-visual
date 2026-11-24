"""Import first: makes ./deps (Pillow, installed by setup_deps.sh) importable inside Blender's Python."""
import os
import sys

_d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deps")
if _d not in sys.path:
    sys.path.insert(0, _d)
