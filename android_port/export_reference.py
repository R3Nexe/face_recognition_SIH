"""Stage-1 golden vectors: aligned crop -> 512-d embedding.

The InsightFace dependency is injected as a CropEmbedder so the export logic
is testable without the model. Task 4 wires the real InsightFace-backed
implementation and the CLI.

    python android_port/export_reference.py <images_dir> [--out android_port/reference]
"""

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import cv2

MODEL = "w600k_mbf.onnx"
DIM = 512
TOLERANCE_COS = 0.999


class CropEmbedder(Protocol):
    def align_crop(self, bgr_image: np.ndarray) -> np.ndarray | None: ...
    def embed_crop(self, crop_bgr: np.ndarray) -> np.ndarray: ...


def export(embedder: CropEmbedder, images, out_dir: str) -> dict:
    """images: iterable of (label, bgr_image). Writes crops/<label>.png +
    embeddings.json under out_dir. Returns the JSON document."""
    out = Path(out_dir)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    items = []
    for label, img in images:
        crop = embedder.align_crop(img)
        if crop is None:
            continue
        rel = f"crops/{label}.png"
        cv2.imwrite(str(out / rel), crop)
        # embed the SAVED crop so the pair is self-consistent after round-trip
        saved = cv2.imread(str(out / rel))
        emb = embedder.embed_crop(saved)
        emb = np.asarray(emb, dtype=np.float32).flatten()
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        items.append({"crop": rel, "label": label,
                      "embedding": [round(float(x), 6) for x in emb]})
    doc = {"model": MODEL, "dim": DIM, "tolerance_cos": TOLERANCE_COS, "items": items}
    (out / "embeddings.json").write_text(json.dumps(doc, indent=2))
    return doc
