"""Run this model on one audio directory."""
import sys
from pathlib import Path


if __name__ == "__main__":
    model_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(model_dir.parent))
    from infer_folder import main

    main(model_dir.name)
