"""Offline trainer for the lightweight Action-Conditioned Latent Predictor (JEPA world model)."""

from __future__ import annotations

import argparse
from pathlib import Path

from skydive_agent.agent.latent_predictor import train_and_export_predictor
from skydive_agent.context.trajectory_store import TrajectoryStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Train mini JEPA Action-Conditioned Latent Predictor.")
    parser.add_argument(
        "--trajectories",
        default=str(Path.home() / ".yu-control" / "trajectories"),
        help="TrajectoryStore directory",
    )
    parser.add_argument(
        "--output",
        default=str(Path.home() / ".yu-control" / "models" / "latent_predictor.onnx"),
        help="Output ONNX file path",
    )
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    store = TrajectoryStore(args.trajectories)
    dataset = store.load_dataset()
    if len(dataset) < 8:
        raise SystemExit(
            f"Not enough trajectory samples ({len(dataset)} found in {args.trajectories}; need >= 8)."
        )

    report = train_and_export_predictor(dataset, args.output, epochs=args.epochs, lr=args.lr)
    print(f"Trained & exported predictor: {report}")


if __name__ == "__main__":
    main()
