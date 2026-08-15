import numpy as np
import cv2

from android_port import export_reference as er


def test_load_images_reads_jpg_and_png(tmp_path):
    cv2.imwrite(str(tmp_path / "a.jpg"), np.full((10, 10, 3), 5, np.uint8))
    cv2.imwrite(str(tmp_path / "b.png"), np.full((10, 10, 3), 9, np.uint8))
    (tmp_path / "notes.txt").write_text("ignore me")
    imgs = er.load_images(str(tmp_path))
    labels = sorted(label for label, _ in imgs)
    assert labels == ["a", "b"]
    assert all(isinstance(im, np.ndarray) for _, im in imgs)


def test_main_uses_export_with_a_real_looking_embedder(tmp_path, monkeypatch):
    # Prove main() wires load_images -> export without importing the model.
    cv2.imwrite(str(tmp_path / "x.jpg"), np.full((10, 10, 3), 5, np.uint8))
    captured = {}

    class FakeER:
        def align_crop(self, img):
            return np.zeros((112, 112, 3), np.uint8)
        def embed_crop(self, crop):
            return np.ones(512, np.float32)

    monkeypatch.setattr(er, "InsightFaceCropEmbedder", lambda: FakeER())
    monkeypatch.setattr("sys.argv", ["export_reference.py", str(tmp_path),
                                     "--out", str(tmp_path / "ref")])
    er.main()
    assert (tmp_path / "ref" / "embeddings.json").exists()
