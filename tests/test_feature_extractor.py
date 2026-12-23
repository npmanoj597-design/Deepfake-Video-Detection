"""Unit tests for src/feature_extractor.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.feature_extractor import (  # noqa: E402
    DEFAULT_EMBEDDING_DIM,
    FaceFeatureExtractor,
    FeatureExtractionError,
    FeatureExtractorConfig,
    build_cnn_feature_extractor,
    load_features,
    preprocess_face_crop,
    save_features,
)


def test_default_embedding_dim_is_512():
    cfg = FeatureExtractorConfig()
    assert DEFAULT_EMBEDDING_DIM == 512
    assert cfg.embedding_dim == 512
    assert cfg.backbone == "resnet18"


def test_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        FeatureExtractorConfig(backbone="unknown_net")
    with pytest.raises(ValueError):
        FeatureExtractorConfig(embedding_dim=0)
    with pytest.raises(ValueError):
        FeatureExtractorConfig(batch_size=-1)
    with pytest.raises(ValueError):
        FeatureExtractorConfig(input_size=(224, 0))
    with pytest.raises(ValueError):
        FeatureExtractorConfig(mean=(0.5, 0.5))  # type: ignore[arg-type]


def test_preprocess_face_crop_outputs_normalized_tensor():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")

    crop = np.full((180, 160, 3), fill_value=128, dtype=np.uint8)
    tensor = preprocess_face_crop(crop, input_size=(224, 224))
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_custom_cnn_outputs_consistent_512d_embeddings():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")

    cfg = FeatureExtractorConfig(
        backbone="custom_cnn",
        embedding_dim=512,
        input_size=(112, 112),
        batch_size=2,
        normalize_embeddings=True,
    )
    model = build_cnn_feature_extractor(cfg)
    extractor = FaceFeatureExtractor(config=cfg, device="cpu", model=model)

    crop_a = np.random.randint(0, 255, size=(120, 120, 3), dtype=np.uint8)
    crop_b = np.random.randint(0, 255, size=(96, 96, 3), dtype=np.uint8)

    seq, padding_mask = extractor.extract_sequence([crop_a, None, crop_b])
    assert seq.shape == (3, 512)
    assert padding_mask.tolist() == [False, True, False]
    assert torch.allclose(seq[1], torch.zeros(512))
    # L2-normalized valid rows should have unit norm
    assert torch.allclose(seq[0].norm(), torch.tensor(1.0), atol=1e-4)
    assert torch.allclose(seq[2].norm(), torch.tensor(1.0), atol=1e-4)


def test_extract_sequence_all_none_behavior():
    torch = pytest.importorskip("torch")
    cfg = FeatureExtractorConfig(backbone="custom_cnn", embedding_dim=512)
    extractor = FaceFeatureExtractor(config=cfg, device="cpu")

    with pytest.raises(FeatureExtractionError, match="No faces"):
        extractor.extract_sequence([None, None], require_at_least_one_face=True)

    zeros, mask = extractor.extract_sequence([None, None], require_at_least_one_face=False)
    assert zeros.shape == (2, 512)
    assert mask.tolist() == [True, True]
    assert torch.equal(zeros, torch.zeros((2, 512)))


def test_save_and_load_features_roundtrip(tmp_path: Path):
    torch = pytest.importorskip("torch")
    feats = torch.randn(4, 512)
    mask = torch.tensor([False, False, True, False], dtype=torch.bool)

    cache_file = save_features(feats, tmp_path / "sample.pt", padding_mask=mask)
    loaded = load_features(cache_file)
    assert torch.allclose(loaded["features"], feats)
    assert torch.equal(loaded["padding_mask"], mask)


def test_resnet18_backbone_shape_when_torchvision_available():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    cfg = FeatureExtractorConfig(
        backbone="resnet18",
        embedding_dim=512,
        pretrained=False,
        input_size=(224, 224),
    )
    model = build_cnn_feature_extractor(cfg)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 512)
