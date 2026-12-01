"""src/embeddings.py. Needs torch and torchvision, which CI does not install, so
these tests are skipped there and run only in a full pipeline environment."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.embeddings import cache_path, extract_embeddings  # noqa: E402


class _FakeBackbone(torch.nn.Module):
    """Stands in for MobileNetV2: a constant (B, 1280, 2, 2) feature map."""

    def features(self, batch):
        return torch.ones(batch.shape[0], 1280, 2, 2)


def test_extract_embeddings_shape_and_progress():
    images = np.zeros((5, 32, 32, 3), dtype=np.uint8)
    seen = []
    out = extract_embeddings(images, _FakeBackbone(), batch_size=2, resize=32,
                             progress_cb=lambda done, total: seen.append((done, total)))
    assert out.shape == (5, 1280) and out.dtype == np.float32
    assert np.allclose(out, 1.0)
    assert seen == [(2, 5), (4, 5), (5, 5)]


def test_cache_path_creates_the_directory(tmp_path):
    path = cache_path(tmp_path / "a" / "b", "x.npy")
    assert path == tmp_path / "a" / "b" / "x.npy"
    assert path.parent.is_dir()
