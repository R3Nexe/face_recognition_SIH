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


import argparse


def load_images(images_dir: str):
    paths = sorted(Path(images_dir).glob("*.jpg")) + sorted(Path(images_dir).glob("*.png"))
    out = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            out.append((p.stem, img))
    return out


class InsightFaceCropEmbedder:
    """Real CropEmbedder: SCRFD detect -> largest face -> ArcFace norm_crop ->
    w600k_mbf recognition model. Alignment matches the Python core exactly."""
    def __init__(self, model="buffalo_s", det_size=640):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name=model, providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        self.rec = self.app.models["recognition"]

    def align_crop(self, bgr_image):
        from insightface.utils import face_align
        faces = self.app.get(bgr_image)
        if not faces:
            return None
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return face_align.norm_crop(bgr_image, landmark=f.kps, image_size=112)

    def embed_crop(self, crop_bgr):
        feat = self.rec.get_feat(crop_bgr)
        return np.asarray(feat, dtype=np.float32).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images_dir", help="folder of face .jpg/.png (one face each)")
    ap.add_argument("--out", default="android_port/reference")
    args = ap.parse_args()
    embedder = InsightFaceCropEmbedder()
    imgs = load_images(args.images_dir)
    doc = export(embedder, imgs, args.out)
    print(f"wrote {len(doc['items'])}/{len(imgs)} crops+embeddings to {args.out}")


if __name__ == "__main__":
    main()
