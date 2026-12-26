"""Export facebook/dinov2-small to ONNX (CLS + Patch sequence) for LatentStateVerifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DINOv2-small to ONNX for 鱼control.")
    parser.add_argument("--model", default="facebook/dinov2-small", help="HuggingFace model ID")
    parser.add_argument(
        "--output",
        default=str(Path.home() / ".yu-control" / "models" / "dinov2_small.onnx"),
        help="Target ONNX path",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = parser.parse_args()

    from transformers import AutoModel

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...")
    model = AutoModel.from_pretrained(args.model)
    model.eval()

    class _DinoWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.inner(pixel_values=pixel_values).last_hidden_state

    wrapper = _DinoWrapper(model)
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    print(f"Exporting ONNX to {out_path} ...")
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_path),
        input_names=["pixel_values"],
        output_names=["last_hidden_state"],
        dynamic_axes={"pixel_values": {0: "batch"}, "last_hidden_state": {0: "batch"}},
        opset_version=args.opset,
    )
    print(f"Done: {out_path} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
