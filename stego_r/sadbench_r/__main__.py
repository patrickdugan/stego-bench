"""SADBench-R local preparation, detector training, and sealed evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import alaska_inventory, div2k_cover_inventory, jsonl, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    alaska = commands.add_parser("index-alaska", help="index local competition Cover/variant pairs")
    alaska.add_argument("--root", type=Path, required=True)
    alaska.add_argument("--out", type=Path, required=True)
    alaska.add_argument("--count", type=int, default=7200)
    alaska.add_argument("--seed", type=int, default=20261203)
    alaska.add_argument("--methods", nargs="+", default=["JMiPOD"])
    div2k = commands.add_parser("index-div2k", help="index local official HR covers with original roles")
    div2k.add_argument("--root", type=Path, required=True)
    div2k.add_argument("--out", type=Path, required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--root", type=Path, required=True)
    prep.add_argument("--inventory", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=20261203)
    prep.add_argument("--explicit-calibration", action="store_true")
    residual = commands.add_parser("train-residual")
    residual.add_argument("--bundle", type=Path, required=True)
    residual.add_argument("--out", type=Path, required=True)
    sepnet = commands.add_parser("train-sepnet")
    sepnet.add_argument("--bundle", type=Path, required=True)
    sepnet.add_argument("--out", type=Path, required=True)
    sepnet.add_argument("--epochs", type=int, required=True)
    sepnet.add_argument("--learning-rate", type=float, default=0.001)
    sepnet.add_argument("--crop", type=int, default=256)
    sepnet.add_argument("--seed", type=int, default=20261203)
    capture = commands.add_parser("capture")
    capture.add_argument("--root", type=Path, required=True, help="prepared image root")
    capture.add_argument("--inputs", type=Path, required=True, help="blind input roster")
    capture.add_argument("--model", type=Path, required=True)
    capture.add_argument("--model-sha256", required=True)
    capture.add_argument("--backend", choices=["residual_ridge_v1", "zhunet_sepnet"], required=True)
    capture.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("score")
    score.add_argument("--bundle", type=Path, required=True)
    score.add_argument("--capture", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    policy = score.add_mutually_exclusive_group()
    policy.add_argument("--threshold", type=float)
    policy.add_argument("--target-fpr", type=float, default=0.01)
    score.add_argument("--synthetic", action="store_true")
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--out", type=Path, required=True)
    smoke.add_argument("--with-sepnet", action="store_true")
    args = parser.parse_args()
    if args.command.startswith("index-"):
        if args.out.exists():
            parser.error("inventory output already exists")
        if args.command == "index-alaska":
            rows = alaska_inventory(args.root, methods=args.methods, count=args.count, seed=args.seed)
        else:
            rows = div2k_cover_inventory(args.root)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(jsonl(rows))
        result = {"inventory": str(args.out), "rows": len(rows)}
    elif args.command == "prepare":
        result = prepare(args.root, args.inventory.read_bytes(), args.out, seed=args.seed,
                         split_validation=not args.explicit_calibration)
    elif args.command == "train-residual":
        from .baseline import fit
        model = fit(args.bundle, args.out)
        result = {"model": str(args.out), "backend": model["backend"], "alpha": model["alpha"]}
    elif args.command == "train-sepnet":
        from .capture import train_sepnet
        result = train_sepnet(args.bundle, args.out, epochs=args.epochs,
                              learning_rate=args.learning_rate, crop=args.crop, seed=args.seed)
    elif args.command == "capture":
        from .capture import capture as capture_run
        result = capture_run(args.root, args.inputs, args.out, backend=args.backend,
                             model_path=args.model, expected_model_sha=args.model_sha256)
    elif args.command == "score":
        from .smoke import score_capture
        result = score_capture(args.bundle, args.capture, args.out, target=args.target_fpr,
                               threshold=args.threshold, synthetic=args.synthetic)
    else:
        from .smoke import run
        result = run(args.out, with_sepnet=args.with_sepnet)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
