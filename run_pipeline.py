import sys

from src.dosimetry import run

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    result = run(verbose=True)
    print("\nWrote outputs to ./outputs")
