"""Export the open BEN3 generator (PramaLLC/BEN3) to ONNX.

The exported graph is the complete inference contract of the open model:
    image [B,3,H,W] float32 RGB in [0,1]
      -> ImageNet normalize
      -> DINOv3 ViT-B/16 encoder + DPT decoder (3 mask hypotheses + score head)
      -> sigmoid, pick argmax hypothesis
      -> mask [B,1,H,W] float32 alpha in [0,1]

Spatial size is baked into the graph (the DPT head and the RoPE grid depend on
it); batch stays dynamic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn as nn


class BEN3ONNX(nn.Module):
    """BEN3.forward (open model) with the normalization and selection baked in."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        masks, scores = self.core(x)
        masks = torch.sigmoid(masks)
        idx = scores.argmax(dim=1, keepdim=True).view(-1, 1, 1, 1)
        idx = idx.expand(-1, 1, *masks.shape[-2:])
        return torch.gather(masks, 1, idx)


def build_core(checkpoint: str, device: str = "cpu") -> nn.Module:
    from ben3.model import DPTSegmentation

    core = DPTSegmentation()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    core.load_state_dict(state, strict=True)
    return core.to(device).eval()


def freeze_rope(core: nn.Module, size: int) -> None:
    """Bake the RoPE cos/sin grid (shape-dependent, constant for a fixed size).

    The stock forward emits an If + Range over tensor shapes; with a fixed export
    size the grid is a constant, so this removes control flow and shrinks the graph.
    Values are computed by the original module, so output is unchanged.
    """
    from transformers.models.dinov3_vit.modeling_dinov3_vit import (
        DINOv3ViTRopePositionEmbedding,
    )

    dummy = torch.zeros(1, 3, size, size)
    for module in core.modules():
        if isinstance(module, DINOv3ViTRopePositionEmbedding):
            cos, sin = module(dummy)
            module.forward = lambda pv, _c=cos, _s=sin: (
                _c.to(device=pv.device, dtype=pv.dtype),
                _s.to(device=pv.device, dtype=pv.dtype),
            )


def finalize(path: str, size: int, checkpoint_sha: str) -> None:
    """Concrete output shape + provenance metadata (the trace leaves it symbolic)."""
    import onnx

    m = onnx.load(path)
    dims = m.graph.output[0].type.tensor_type.shape.dim
    dims[0].dim_param = "batch"
    for d, value in zip(dims[1:], (1, size, size)):
        d.ClearField("dim_param")
        d.dim_value = value
    for k, v in {
        "source": "PramaLLC/BEN3 (open generator, arXiv 2611.38399)",
        "checkpoint_sha256": checkpoint_sha,
        "input": "float32 RGB [B,3,H,W] in [0,1] (ImageNet normalization is in-graph)",
        "output": "float32 alpha mask [B,1,H,W] in [0,1]",
    }.items():
        entry = m.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, path)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="ben3.pth")
    ap.add_argument("--output", default="ben3.onnx")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    core = build_core(args.checkpoint)
    freeze_rope(core, args.size)
    model = BEN3ONNX(core).eval()
    dummy = torch.zeros(1, 3, args.size, args.size)

    torch.onnx.export(
        model,
        (dummy,),
        args.output,
        input_names=["image"],
        output_names=["mask"],
        dynamic_axes={"image": {0: "batch"}, "mask": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    checkpoint_sha = sha256(args.checkpoint)
    finalize(args.output, args.size, checkpoint_sha)

    summary = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "onnx": os.path.abspath(args.output),
        "onnx_sha256": sha256(args.output),
        "onnx_bytes": os.path.getsize(args.output),
        "input_size": args.size,
        "opset": args.opset,
        "torch": torch.__version__,
        "params": sum(p.numel() for p in model.parameters()),
    }
    with open(Path(args.output).with_suffix(".export.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
