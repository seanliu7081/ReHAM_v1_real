"""Run the local checkout without requiring an editable installation."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from reham.cli import main

    raise SystemExit(main())
