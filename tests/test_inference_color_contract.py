from types import SimpleNamespace

import numpy as np
import pytest


def test_model_engine_adapts_rgb_to_ultralytics_bgr_numpy_contract():
    """DECISION-005: adapt RGB once before Ultralytics reverses BGR to RGB."""
    from inference import ModelEngine

    class FakeUltralyticsModel:
        def __init__(self):
            self.captured = None

        def predict(self, image, **_kwargs):
            self.captured = image
            return ["ok"]

    engine = ModelEngine()
    engine._loaded = True
    engine._model = FakeUltralyticsModel()
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0] = [11, 22, 33]

    assert engine.predict(rgb) == ["ok"]
    assert engine._model.captured[0, 0].tolist() == [33, 22, 11]

    assert engine.predict([rgb]) == ["ok"]
    assert engine._model.captured[0][0, 0].tolist() == [33, 22, 11]


class _FakeEngine:
    def __init__(self):
        self.captured = []
        self.confidences = []

    def is_loaded(self):
        return True

    def predict(self, images, conf=None, iou=None):
        batch = images if isinstance(images, list) else [images]
        self.captured.extend(batch)
        self.confidences.append(conf)
        return [SimpleNamespace(masks=None) for _ in batch]


def test_tiled_inference_keeps_rgb_channel_order():
    """DECISION-005: tiled inference stays RGB until the ModelEngine boundary."""
    from inference import TiledInference

    engine = _FakeEngine()
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    image[0, 0] = [1, 2, 3]

    result = TiledInference(engine).run(image, capture_sz=640, overlap=0.0)

    assert result is not None
    assert engine.captured
    assert engine.captured[0][0, 0].tolist() == [1, 2, 3]


def test_source_tif_inference_keeps_rgb_channel_order(monkeypatch):
    """DECISION-004/005: source tiles stay RGB until the ModelEngine boundary."""
    import inference
    from state import AppState

    engine = _FakeEngine()
    runner = inference.InferenceRunner(AppState(), engine, geo=None)
    runner._update = lambda **_kwargs: True

    source_tile = np.zeros((640, 640, 3), dtype=np.uint8)
    source_tile[0, 0] = [11, 22, 33]

    monkeypatch.setattr(
        "raster_preprocessing.read_rgb_raster",
        lambda *args, **kwargs: (source_tile.copy(), {"fake": True}),
    )

    source = SimpleNamespace(
        colorinterp=(), dataset_mask=lambda **kw: np.full(kw["out_shape"], 255, dtype=np.uint8),
    )
    result, preprocessing = runner._run_source_tif_tiles(
        source,
        x0_src=0,
        y0_src=0,
        crop_w=640,
        crop_h=640,
        out_w=640,
        out_h=640,
    )

    assert result.shape == (640, 640)
    assert preprocessing["valid_tile_count"] == 1
    assert engine.captured
    assert engine.captured[0][0, 0].tolist() == [11, 22, 33]
    assert engine.confidences == [0.25]


def test_source_tile_blend_weight_prefers_tile_centres_and_keeps_edge_support():
    """DECISION-004/009: overlap fusion must downweight, not hard-paste, tile edges."""
    from inference import _gaussian_tile_weight

    weight = _gaussian_tile_weight(64, 64)

    assert weight.shape == (64, 64)
    assert weight[32, 32] > weight[0, 0]
    assert weight[0, 0] >= 0.05
    assert np.isclose(weight[0, 0], weight[-1, -1], atol=1e-6)
    assert np.isclose(weight[0, -1], weight[-1, 0], atol=1e-6)


def test_context_recovery_maps_unpadded_source_coordinates(monkeypatch):
    from rasterio.transform import from_origin

    import inference
    from state import AppState

    class ContextEngine(_FakeEngine):
        def predict(self, images, conf=None, iou=None):
            mask = np.zeros((1, 640, 640), dtype=np.float32)
            if conf == 0.25:
                mask[:, 96:128, 96:128] = 1
            else:
                # The context image was reduced from a padded 1280px square.
                # The second region lies entirely in the reflected padding.
                mask[:, 48:112, 48:112] = 1
                mask[:, 400:520, 400:520] = 1
            result = SimpleNamespace(masks=SimpleNamespace(data=SimpleNamespace(
                cpu=lambda: SimpleNamespace(numpy=lambda: mask),
            )))
            return [result for _ in images]

    runner = inference.InferenceRunner(AppState(), ContextEngine(), geo=None)
    runner._update = lambda **_kwargs: True
    monkeypatch.setattr(
        "raster_preprocessing.read_rgb_raster",
        lambda *args, **kwargs: (np.full((480, 640, 3), 100, dtype=np.uint8), {}),
    )
    source = SimpleNamespace(
        transform=from_origin(500000, 3400000, 0.001, 0.001),
        colorinterp=(),
        dataset_mask=lambda **kw: np.full(kw["out_shape"], 255, dtype=np.uint8),
    )
    result, _ = runner._run_source_tif_tiles(source, 0, 0, 640, 480, 640, 480)

    expected = np.zeros((480, 640), dtype=np.uint8)
    expected[96:224, 96:224] = 255
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("crop_limit", [1, 36_000_000])
def test_geotiff_inference_excludes_transparent_output_pixels(tmp_path, monkeypatch, crop_limit):
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.transform import from_origin

    from inference import InferenceRunner
    from state import AppState

    tif = tmp_path / "transparent.tif"
    with rasterio.open(
        tif, "w", driver="GTiff", width=96, height=64, count=4,
        dtype="uint8", nodata=0, transform=from_origin(500000, 3400000, 0.02, 0.02),
    ) as dst:
        dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)
        values = np.full((4, 64, 96), 110, dtype=np.uint8)
        values[3, :, :32] = 0  # RGB has data under the transparent margin.
        values[:3, 32:, 64:] = 0  # Black RGB is still valid under opaque alpha.
        dst.write(values)

    class AllForegroundEngine(_FakeEngine):
        def predict(self, images, conf=None, iou=None):
            tiles = images if isinstance(images, list) else [images]
            result = SimpleNamespace(masks=SimpleNamespace(data=SimpleNamespace(
                cpu=lambda: SimpleNamespace(numpy=lambda: np.ones((1, 64, 64), dtype=np.float32)),
            )))
            return [result for _ in tiles]

    boundary = [(0, 0), (47, 0), (47, 31), (0, 31)]
    state = AppState()
    state.tif_path = str(tif)
    state.field_boundary = boundary
    runner = InferenceRunner(state, AllForegroundEngine(), geo=None)
    defaults = runner.cfg.snapshot()
    monkeypatch.setattr(runner.cfg, "section", lambda name: {
        **defaults.get(name, {}),
        **({"max_source_crop_pixels": crop_limit} if name == "model" else {}),
    })
    runner._run_from_tif(str(tif), (32, 48), boundary)

    assert state.inference_done, state.status_message
    assert not state.mask_raw[:, :16].any()
    assert state.mask_raw[:, 16:].all()
    assert state.raster_preprocessing["output_validity_basis"] == "alpha"


def test_fused_probability_uses_explicit_threshold():
    """DECISION-009: fused masks use one auditable threshold across tiles."""
    from inference import _probability_to_mask

    probability = np.asarray([[0.49, 0.50, 0.51]], dtype=np.float32)

    assert _probability_to_mask(probability).tolist() == [[0, 255, 255]]


def test_context_separator_filter_keeps_long_parallel_components():
    """DECISION-009: ROI filtering preserves the separator acceptance rule."""
    from inference import _filter_context_separators

    reference = np.zeros((128, 128), dtype=np.uint8)
    reference[64:68, 8:120] = 255
    candidate = np.zeros((128, 128), dtype=np.uint8)
    candidate[70, 8:120] = 255
    candidate[10:20, 40] = 255

    filtered = _filter_context_separators(
        candidate,
        reference,
        meters_per_pixel=0.02,
        minimum_length_m=1.0,
        angle_tolerance_deg=10.0,
    )

    assert filtered[70, 20] == 255
    assert filtered[15, 40] == 0


def test_contact_boundary_keeps_only_evidence_between_two_instances():
    """DECISION-009: do not flatten touching instance evidence into a union."""
    from inference import _contact_boundary_from_instances

    masks = np.zeros((2, 64, 64), dtype=np.float32)
    masks[0, 6:58, 4:36] = 1.0
    masks[1, 6:58, 32:60] = 1.0

    boundary = _contact_boundary_from_instances(
        masks,
        np.asarray([0.95, 0.85], dtype=np.float32),
        minimum_confidence=0.25,
        border_guard_px=4,
    )

    assert np.count_nonzero(boundary[:, 30:38]) > 0
    assert np.count_nonzero(boundary[:, :4]) == 0
    assert np.count_nonzero(boundary[:, -4:]) == 0


def test_context_fusion_recovers_nearby_support_and_preserves_long_separator():
    """DECISION-004/009: context fills local misses but keeps instance borders."""
    from inference import _fuse_context_evidence

    primary = np.zeros((140, 100), dtype=np.uint8)
    primary[10:130, 10:45] = 255
    primary[10:130, 55:90] = 255
    coverage = np.full((140, 100), 2, dtype=np.uint16)
    support = np.zeros((140, 100), dtype=np.uint16)
    support[10:130, 10:90] = 2
    boundaries = np.zeros((140, 100), dtype=np.uint16)
    boundaries[10:130, 50] = 2

    fused, diagnostics = _fuse_context_evidence(
        primary,
        support,
        boundaries,
        coverage,
        meters_per_pixel=0.10,
        recovery_distance_m=0.75,
        separator_min_length_m=2.0,
    )

    assert diagnostics["context_recovered_pixels"] > 0
    assert diagnostics["context_separator_pixels"] > 0
    assert np.count_nonzero(fused[20:120, 49:52]) == 0
    assert np.count_nonzero(fused[20:120, 46:49]) > 0


def test_context_fusion_default_requires_repeated_support():
    """DECISION-004/009: weak single-context support is not mask recovery."""
    from inference import _fuse_context_evidence

    primary = np.zeros((60, 60), dtype=np.uint8)
    coverage = np.full((60, 60), 2, dtype=np.uint16)
    support = np.zeros((60, 60), dtype=np.uint16)
    support[20:40, 10:50] = 1
    boundaries = np.zeros((60, 60), dtype=np.uint16)

    fused, diagnostics = _fuse_context_evidence(
        primary,
        support,
        boundaries,
        coverage,
        meters_per_pixel=0.10,
        recovery_distance_m=0.75,
    )

    assert diagnostics["context_recovered_pixels"] == 0
    assert np.count_nonzero(fused) == 0


def test_context_recovery_preserves_primary_regions_with_diagonal_contact():
    """DECISION-004/009: recovery can extend one region but cannot join two."""
    from inference import _fuse_context_evidence

    primary = np.zeros((24, 32), dtype=np.uint8)
    primary[3:12, 3:10] = 255
    primary[12:21, 12:19] = 255
    coverage = np.full(primary.shape, 2, dtype=np.uint16)
    support = np.zeros_like(coverage)
    support[11, 10:12] = 2  # Reaches the second component diagonally.
    support[3:8, 10:12] = 2  # A separate, single-region edge extension.
    support[5, 0] = 2  # Within range, but detached from either primary region.

    fused, diagnostics = _fuse_context_evidence(
        primary, support, np.zeros_like(coverage), coverage,
        meters_per_pixel=0.1, recovery_distance_m=0.4,
    )

    assert np.all(fused[primary > 0] == 255)
    assert np.all(fused[11, 10:12] == 0)
    assert fused[5, 0] == 0
    assert np.all(fused[3:8, 10:12] == 255)
    assert diagnostics["context_recovered_pixels"] == 10
    assert diagnostics["context_recovery_rejected_pixels"] == 3
