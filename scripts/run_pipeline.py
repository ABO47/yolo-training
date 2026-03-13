import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from safety_pipeline.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset and train YOLO model.")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("configs/default.json"),
        help="Path to JSON config file.",
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache",
        choices=["ram", "disk"],
        help="Enable Ultralytics dataloader cache (ram|disk). Overrides config.",
    )
    cache_group.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable Ultralytics dataloader cache (sets cache=False).",
    )
    args = parser.parse_args()
    cache_override = False if args.no_cache else args.cache
    run_pipeline(args.config, cache_override=cache_override)


if __name__ == "__main__":
    main()
