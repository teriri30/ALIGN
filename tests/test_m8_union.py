"""DECISION-093: confidence rejection cannot erase another instance."""
import numpy as np
import pytest
from pathlib import Path

def test_union_order():
    from m8_union import merge
    masks = np.array([[[1, 1, 0]], [[0, 1, 1]]], bool)
    for order in (slice(None), slice(None, None, -1)):
        assert merge(masks[order], np.array([.8, .1])[order]).tolist() == [[True, True, False]]
    with pytest.raises(ValueError):
        merge(masks, np.array([np.nan, .3]))

def test_m8_source_grid():
    from m8_union import tiled
    from rasterio.io import MemoryFile
    rgb = np.full((4, 40, 80), 255, np.uint8)
    rgb[3, :, :8] = 0
    with MemoryFile() as mem, mem.open(driver='GTiff', width=80, height=40, count=4, dtype='uint8') as ds:
        ds.write(rgb)
        mask, meta = tiled(ds, (10, 20), (0, 0, 20, 10),
                           lambda a: np.ones((384, 384), bool), lambda p: True)
        assert not mask[:, :2].any() and mask[:, 2:].all()
        with pytest.raises(RuntimeError):
            tiled(ds, (10, 20), (0, 0, 20, 10), lambda a: None, lambda p: True)

def test_settings():
    from inference import build_inference_config
    from m8_union import SHA
    assert build_inference_config(model_sha=SHA)['capture_size'] == 5120

def test_resolution_and_runner(monkeypatch, tmp_path):
    import cache
    import inference
    import rasterio
    from m8_union import M8, SHA, tile_size
    from state import AppState
    path = str(tmp_path / "field.tif")
    with rasterio.open(path, "w", driver="GTiff", width=100, height=100,
                       count=3, dtype="uint8", crs="EPSG:32650",
                       transform=rasterio.transform.from_origin(447800, 3385700, .0086, .0086)) as ds:
        ds.write(np.full((3, 100, 100), 80, np.uint8))
        assert tile_size(ds) == 2024
    state = AppState()
    state.tif_path = path
    state.field_boundary = [(0, 0), (24, 0), (24, 24), (0, 24)]
    state.current_model_name = "M8"
    state.model_sha256 = SHA
    engine = inference.ModelEngine()
    engine._model = object.__new__(M8)
    engine._loaded = True
    monkeypatch.setattr(M8, '__call__', lambda self, x: np.ones((384, 384), bool))
    monkeypatch.setattr(cache, 'save_mask', lambda *args, **kwargs: True)
    monkeypatch.setattr(cache, 'save_project_state', lambda *args, **kwargs: True)
    runner = inference.InferenceRunner(state, engine, None,
                                       inference.make_task_token(state, 'inference'))
    runner._run_from_tif(path, (25, 25), state.field_boundary, 4)
    assert state.inference_done, state.status_message
    assert state.mask_raw.shape == (25, 25)
    assert state.inference_provenance['inputs']['inference_config']['backend'] == 'm8_union_v2'


def test_restore_m8_weight_joins_tracked_parts_and_checks_sha(tmp_path):
    """DECISION-093: 权重分片入库，构建前按登记哈希拼接；哈希不符不留残件。"""
    import hashlib
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from restore_m8_weight import NAME, restore

    payload = bytes(range(256)) * 4096
    parts = tmp_path / "parts"
    parts.mkdir()
    halfway = len(payload) // 2
    (parts / f"{NAME}.part-a").write_bytes(payload[:halfway])
    (parts / f"{NAME}.part-b").write_bytes(payload[halfway:])
    dest = tmp_path / "models" / NAME
    sha = hashlib.sha256(payload).hexdigest()
    assert restore(parts, dest, sha) == "restored"
    assert dest.read_bytes() == payload
    assert restore(parts, dest, sha) == "present"
    with pytest.raises(ValueError):
        restore(parts, tmp_path / "bad.pt", "0" * 64)
    assert not (tmp_path / "bad.pt").exists()
    assert not (tmp_path / "bad.pt.joining").exists()
