#!/usr/bin/env python3
"""Run the Linux tray from a checkout on the system Python, which has the GTK bindings.

The tray itself is inferencedeck/tray_gtk.py; its menu is shared with the
Windows and macOS tray (inferencedeck/tray_menu.py).
"""

import os
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, ROOT)
# Services the tray starts (python -m inferencedeck...) need to find the package too.
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [ROOT, os.environ.get("PYTHONPATH")]))

from inferencedeck.tray_gtk import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
