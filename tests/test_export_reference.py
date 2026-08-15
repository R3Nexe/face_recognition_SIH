import json
import hashlib
import numpy as np
import cv2

from android_port.export_reference import export


class FakeEmbedder:
    """Deterministic stand-in: crop is a fixed pattern, embedding hashes the label."""
    def align_crop(self, bgr_image):
        if bgr_image is None or bgr_image.size == 0:
            return None
        return (np.arange(112 * 112 * 3, dtype=np.uint8).reshape(112, 112, 3))

    def embed_crop(self, crop):
        h = int(hashlib.sha256(crop.tobytes()).hexdigest(), 16)
        rng = np.random.default_rng(h % (2**32))
        v = rng.standard_normal(512).astype(np.float32)
        return v / np.linalg.norm(v)


def _img():
    return np.full((200, 200, 3), 127, dtype=np.uint8)


def test_export_writes_crops_and_embeddings(tmp_path):
    doc = export(FakeEmbedder(), [("alice", _img()), ("bob", _img())], str(tmp_path))
    assert len(doc["items"]) == 2
    for item in doc["items"]:
        assert (tmp_path / item["crop"]).exists()
        assert len(item["embedding"]) == 512
        assert abs(np.linalg.norm(item["embedding"]) - 1.0) < 1e-5


def test_export_skips_images_with_no_face(tmp_path):
    class NoFace(FakeEmbedder):
        def align_crop(self, bgr_image):
            return None
    doc = export(NoFace(), [("ghost", _img())], str(tmp_path))
    assert doc["items"] == []


def test_saved_crop_reproduces_embedding(tmp_path):
    # The core promise: reload the PNG, embed again, get the same vector.
    emb = FakeEmbedder()
    doc = export(emb, [("alice", _img())], str(tmp_path))
    item = doc["items"][0]
    reloaded = cv2.imread(str(tmp_path / item["crop"]))
    again = emb.embed_crop(reloaded)
    assert np.allclose(again, item["embedding"], atol=1e-6)


def test_embeddings_json_schema(tmp_path):
    export(FakeEmbedder(), [("alice", _img())], str(tmp_path))
    doc = json.loads((tmp_path / "embeddings.json").read_text())
    assert set(doc) >= {"model", "dim", "tolerance_cos", "items"}
    assert doc["dim"] == 512
