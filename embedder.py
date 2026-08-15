"""Face detection + embedding.

Wraps InsightFace buffalo_s, which bundles SCRFD detection with a
MobileFaceNet recogniser (w600k_mbf.onnx) -- the same architecture family
you will deploy on Android, so scores here transfer reasonably.

Embeddings are L2-normalised, so cosine similarity is just a dot product.
"""

import numpy as np
from insightface.app import FaceAnalysis


class Embedder:
    def __init__(self, model="buffalo_s", det_size=640):
        self.app = FaceAnalysis(name=model, providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(det_size, det_size))

    def embed(self, bgr_image):
        """Return a list of (embedding, bbox, det_score) for every face found.

        Sorted largest-face-first: on a head-mounted camera the person being
        spoken to is almost always the biggest face in frame.
        """
        faces = self.app.get(bgr_image)
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                   reverse=True)
        out = []
        for f in faces:
            v = np.asarray(f.embedding, dtype=np.float32)
            v /= np.linalg.norm(v) + 1e-10
            out.append((v, f.bbox.astype(int), float(f.det_score)))
        return out

    def embed_one(self, bgr_image):
        """Largest face only, or None. Used during enrollment."""
        r = self.embed(bgr_image)
        return r[0][0] if r else None
