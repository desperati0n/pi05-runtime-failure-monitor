"""Load published pi0.5 FailureLogitHead checkpoint from Hugging Face or local dir."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters import FailureLogitHead


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a published pi0.5 FailureLogitHead checkpoint.")
    parser.add_argument("--repo-id", type=str, default=None, help="HF repo ID (e.g. user/pi05-metaworld-runtime-monitor)")
    parser.add_argument("--subfolder", type=str, default="failure_logit_head_h10")
    parser.add_argument("--local-dir", type=str, default=None, help="Local directory with config.json and model.safetensors")
    args = parser.parse_args()

    if args.local_dir:
        head = FailureLogitHead.from_local_dir(args.local_dir)
    elif args.repo_id:
        head = FailureLogitHead.from_pretrained(args.repo_id, subfolder=args.subfolder)
    else:
        raise SystemExit("Provide either --local-dir or --repo-id.")

    print(
        f"Loaded FailureLogitHead (dim={head.dim}, hidden={head.hidden}, "
        f"params={head.count_parameters():,}, tau_logit={head.tau_logit:.4f})"
    )


if __name__ == "__main__":
    main()
