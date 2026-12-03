"""Contract + host-pipeline checks for the BEN3 PhotoCraft plugin.

Run with the conversion venv:
    D:\\brn3_onnx\\.venv\\Scripts\\python.exe tests\\test_plugin_contract.py

Checks are plain asserts; exit code 1 on failure. Inference is skipped when the
model file is absent or --no-infer is passed, so the contract checks stay CI-fast.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

PLUGIN_DIR = Path(__file__).resolve().parent.parent / "plugin" / "ben3_remove_bg"
MODEL_PATH = Path(os.environ.get("BEN3_MODEL", PLUGIN_DIR / "models" / "ben3.onnx"))
MANIFEST_SHA256 = "96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897"


def check_manifest() -> dict:
    manifest = json.loads((PLUGIN_DIR / "plugin.json").read_text(encoding="utf-8"))

    assert manifest["id"] == "ai.photocraft.plugins.ben3_remove_bg"
    assert manifest["plugin_type"] == "native_ai"
    assert manifest["action_id"] == "plugin:ben3_remove_bg"

    ai = manifest["ai"]
    assert ai["task"] == "segmentation_mask", "host only routes known AiTask values"
    # BEN3 normalizes inside the graph; anything else would double-normalize.
    assert ai["normalize"] == "zero_to_one"
    assert ai["input_size"] == 1024
    assert ai["output_type"] == "alpha_cutout"

    models = manifest["models"]
    assert any(m["required"] for m in models)
    model = models[0]
    assert model["name"] == "ben3.onnx"
    assert model["sha256"] == MANIFEST_SHA256
    assert model["url"].startswith("https://")

    sub_ids = {s["id"] for s in manifest["sub_actions"]}
    assert sub_ids == {"cutout", "mask"}

    readme = (PLUGIN_DIR / "README.md").read_text(encoding="utf-8")
    for token in ("English", "Русский", "Model Weights", "веса", "ben3.onnx"):
        assert token in readme, f"README missing required token: {token}"

    for icon in (manifest["icon"], *(s["icon"] for s in manifest["sub_actions"])):
        svg = (PLUGIN_DIR / icon).read_text(encoding="utf-8")
        assert "<svg" in svg and "<image" not in svg and "base64" not in svg

    return manifest


def check_artifact() -> None:
    assert MODEL_PATH.exists(), f"missing model: {MODEL_PATH}"
    assert MODEL_PATH.stat().st_size == 477_779_410
    digest = hashlib.sha256()
    with MODEL_PATH.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == MANIFEST_SHA256, "model sha256 does not match manifest"

    import onnx

    graph = onnx.load(str(MODEL_PATH), load_external_data=False).graph
    inputs = {i.name: i for i in graph.input}
    assert list(inputs) == ["image"], f"unexpected inputs: {list(inputs)}"
    dims = [d.dim_value or d.dim_param for d in inputs["image"].type.tensor_type.shape.dim]
    assert dims == ["batch", 3, 1024, 1024], dims
    outputs = {o.name: o for o in graph.output}
    assert list(outputs) == ["mask"], f"unexpected outputs: {list(outputs)}"
    out_dims = [d.dim_value or d.dim_param for d in outputs["mask"].type.tensor_type.shape.dim]
    assert out_dims == ["batch", 1, 1024, 1024], out_dims
    assert not [n for n in graph.node if n.op_type in ("If", "Loop", "Scan")]
    assert not any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.initializer)


def synthetic_photo(w: int = 768, h: int = 768):
    from PIL import Image, ImageDraw

    y = np.mgrid[0:h, 0:w][0].astype(np.float32) / h
    rgb = np.stack(
        [90 + 120 * (1 - y), 130 + 90 * (1 - y), 200 - 60 * y], -1
    ).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, "RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse((0.72 * w, 0.08 * h, 0.9 * w, 0.26 * h), fill=(255, 225, 120))
    draw.rounded_rectangle(
        (0.28 * w, 0.34 * h, 0.72 * w, 0.98 * h), radius=int(0.04 * w), fill=(200, 60, 70)
    )
    draw.ellipse((0.4 * w, 0.18 * h, 0.6 * w, 0.42 * h), fill=(240, 200, 170))
    return img


def host_pipeline(session, img, down, up) -> np.ndarray:
    """Mirror of run_segmentation_inference: Triangle down, CatmullRom up."""
    rgb = cv2.resize(np.asarray(img.convert("RGB"), np.uint8), (1024, 1024), interpolation=down)
    x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    mask = session.run(None, {session.get_inputs()[0].name: x})[0]
    assert mask.shape == (1, 1, 1024, 1024) and mask.dtype == np.float32, mask.shape
    u8 = np.clip(mask[0, 0], 0.0, 1.0)
    u8 = (u8 * 255.0).round().astype(np.uint8)
    return cv2.resize(u8, (img.width, img.height), interpolation=up)


def check_host_pipeline() -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    for w, h in ((768, 768), (1600, 1200)):
        img = synthetic_photo(w, h)
        # host: Triangle (INTER_LINEAR) in, CatmullRom (INTER_CUBIC) out
        host = host_pipeline(session, img, cv2.INTER_LINEAR, cv2.INTER_CUBIC)
        # validated reference: LANCZOS4 in, bilinear out
        reference = host_pipeline(session, img, cv2.INTER_LANCZOS4, cv2.INTER_LINEAR)

        diff = np.abs(host.astype(np.int16) - reference.astype(np.int16))
        inter = np.logical_and(host >= 128, reference >= 128).sum()
        union = np.logical_or(host >= 128, reference >= 128).sum()
        iou = inter / max(1, union)
        print(f"{w}x{h}: mean={diff.mean():.3f} max={diff.max()} iou={iou:.5f}")
        assert diff.mean() < 1.0, "host preprocessing diverges from validated pipeline"
        assert iou >= 0.999, f"mask IoU too low: {iou}"


def main() -> int:
    check_manifest()
    print("contract: OK")
    have_model = MODEL_PATH.exists()
    if have_model and "--no-infer" not in sys.argv:
        check_artifact()
        print("artifact: OK")
        check_host_pipeline()
        print("host pipeline: OK")
    else:
        print("artifact/host pipeline: SKIPPED (model absent or --no-infer)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
