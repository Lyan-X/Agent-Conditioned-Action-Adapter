"""Run the CPU-only paired evidence audit from the checkout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acaa_goal03.native_pair_audit import main

if __name__ == "__main__":
    raise SystemExit(main())
