from __future__ import annotations

import numpy as np
import pytest

from skydive_agent.agent.latent_predictor import (
    ACTION_VEC_DIM,
    ActionLatentPredictor,
    encode_action_vector,
    train_and_export_predictor,
)


def test_encode_action_vector_captures_verb_and_coords() -> None:
    v_click = encode_action_vector("click 960 540")
    assert v_click.shape == (ACTION_VEC_DIM,)
    assert v_click[0] == 1.0
    assert np.isclose(v_click[10], 0.5, atol=1e-3)
    assert np.isclose(v_click[11], 0.5, atol=1e-3)

    v_hk = encode_action_vector("hotkey ctrl+s")
    assert v_hk[7] == 1.0
    assert v_hk[15] == 1.0


def test_train_export_and_infer_latent_predictor_end_to_end(tmp_path) -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    # Build synthetic deterministic transitions: clicking shifts embedding along a learned direction
    shift_click = rng.normal(size=384).astype(np.float32)
    shift_click /= np.linalg.norm(shift_click)

    dataset = []
    for _ in range(32):
        z0 = rng.normal(size=384).astype(np.float32)
        z0 /= np.linalg.norm(z0)
        z1 = z0 + 0.5 * shift_click
        z1 /= np.linalg.norm(z1)
        dataset.append({"z_pre": z0, "action": "click 1200 700", "z_post": z1})

    onnx_path = tmp_path / "latent_predictor.onnx"
    report = train_and_export_predictor(dataset, onnx_path, epochs=35, lr=3e-3, hidden_dim=128)
    assert onnx_path.is_file()
    assert report["final_loss"] < 0.15

    predictor = ActionLatentPredictor(onnx_path)
    assert predictor.is_available is True

    test_z0 = rng.normal(size=384).astype(np.float32)
    test_z0 /= np.linalg.norm(test_z0)
    expected_z1 = test_z0 + 0.5 * shift_click
    expected_z1 /= np.linalg.norm(expected_z1)
    anomalous_z1 = -expected_z1

    pred = predictor.predict_next(test_z0, "click 1200 700")
    assert pred is not None
    assert pred.z_pred.shape == (384,)
    assert pred.elapsed_ms < 50.0

    surprise_ok = predictor.compute_surprise(test_z0, "click 1200 700", expected_z1)
    surprise_bad = predictor.compute_surprise(test_z0, "click 1200 700", anomalous_z1)
    assert surprise_ok is not None and surprise_bad is not None
    assert surprise_ok < 0.25
    assert surprise_bad > 1.2
