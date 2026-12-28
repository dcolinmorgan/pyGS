"""ReguWeave GRN inference adapter: orientation, scores, NestBoot, optional deps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from analyze.Data import Data
from datastruct.Dataset import Dataset
from methods.nestboot import Nestboot
from methods.reguweave import ReguWeave

N_GENES = 4
N_SAMPLES = 8


class _RecordingBackend:
    """Deterministic stand-in for sparselink.avici_grn.

    Entry ``[i, j]`` is the directed score for regulator ``j`` -> target ``i``.
    The unique strongest off-diagonal score is ``A[1, 0]`` so a transposed
    matrix would fail the orientation check.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray | None]] = []
        logits = np.array(
            [
                [0.0, -2.0, -1.5, -1.0],
                [4.0, 0.0, -1.2, -0.8],
                [-0.5, 1.5, 0.0, -1.1],
                [-0.7, -0.4, 0.9, 0.0],
            ],
            dtype=float,
        )
        weights = np.array(
            [
                [0.0, -0.8, 0.3, -0.2],
                [1.4, 0.0, -0.6, 0.5],
                [0.2, 0.7, 0.0, -0.9],
                [-0.3, 0.4, 0.8, 0.0],
            ],
            dtype=float,
        )
        self.edge_logits = logits
        self.signed_weights = weights

    def predict(
        self, Y: np.ndarray, P: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        self.calls.append((np.asarray(Y), None if P is None else np.asarray(P)))
        return {
            "edge_logits": self.edge_logits.copy(),
            "signed_weights": self.signed_weights.copy(),
        }


def _dataset(*, with_p: bool = True) -> Dataset:
    rng = np.random.default_rng(0)
    dataset = Dataset()
    dataset._Y = rng.normal(size=(N_GENES, N_SAMPLES))
    if with_p:
        design = np.zeros((N_GENES, N_SAMPLES))
        for gene in range(N_GENES):
            design[gene, gene * 2 : gene * 2 + 2] = -1.0
        dataset._P = design
    else:
        dataset._P = None
    dataset._names = [f"G{i}" for i in range(N_GENES)]
    return dataset


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def test_reguweave_returns_directed_matrix_with_masked_self_loops():
    backend = _RecordingBackend()
    scores, _ = ReguWeave(_dataset(), backend=backend)

    assert scores.shape == (N_GENES, N_GENES)
    assert np.all(np.diag(scores) == 0.0)
    # A[target, regulator]: gene 0 regulates gene 1.
    assert scores[1, 0] == pytest.approx(
        float(_sigmoid(np.array([4.0]))[0] * np.sign(1.4))
    )
    assert abs(scores[1, 0]) > abs(scores[0, 1])
    assert backend.calls[0][0].shape == (N_GENES, N_SAMPLES)
    assert backend.calls[0][1] is not None
    assert backend.calls[0][1].shape == (N_GENES, N_SAMPLES)


def test_reguweave_expression_only_when_p_is_none():
    backend = _RecordingBackend()
    scores, _ = ReguWeave(_dataset(with_p=False), backend=backend)

    assert scores.shape == (N_GENES, N_GENES)
    assert backend.calls[0][1] is None


def test_reguweave_score_modes():
    backend = _RecordingBackend()
    dataset = _dataset()
    probs = _sigmoid(backend.edge_logits)
    np.fill_diagonal(probs, 0.0)

    signed, _ = ReguWeave(dataset, backend=backend, score="prob_signed")
    expected_signed = probs * np.sign(backend.signed_weights)
    np.fill_diagonal(expected_signed, 0.0)
    np.testing.assert_allclose(signed, expected_signed)

    unsigned, _ = ReguWeave(dataset, backend=backend, score="prob")
    np.testing.assert_allclose(unsigned, probs)

    weights, _ = ReguWeave(dataset, backend=backend, score="signed")
    expected_weights = backend.signed_weights.copy()
    np.fill_diagonal(expected_weights, 0.0)
    np.testing.assert_allclose(weights, expected_weights)

    ranked, _ = ReguWeave(dataset, backend=backend, score="signed_score")
    expected_ranked = probs * backend.signed_weights
    np.fill_diagonal(expected_ranked, 0.0)
    np.testing.assert_allclose(ranked, expected_ranked)


def test_reguweave_threshold_range_returns_stack():
    backend = _RecordingBackend()
    stack, cutoffs = ReguWeave(
        _dataset(), backend=backend, threshold_range=np.array([0.0, 0.5, 1.0])
    )
    assert stack.shape == (N_GENES, N_GENES, 3)
    assert len(cutoffs) == 3
    counts = [int(np.count_nonzero(stack[:, :, k])) for k in range(3)]
    assert counts == sorted(counts, reverse=True)


def test_reguweave_missing_optional_deps_raise_actionable_importerror(monkeypatch):
    import methods.reguweave as reguweave

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise ImportError(reguweave._IMPORT_ERROR)

    monkeypatch.setattr(reguweave, "_load_sparselink_backend", _boom)
    with pytest.raises(ImportError, match="sparselink") as exc:
        ReguWeave(_dataset(), checkpoint="unused")
    message = str(exc.value)
    assert "pip install" in message
    assert "mlx" in message.lower() or "Apple" in message


def test_reguweave_without_backend_raises_when_avici_grn_unavailable():
    with pytest.raises(ImportError, match="sparselink") as exc:
        ReguWeave(_dataset())
    message = str(exc.value).lower()
    assert "pip install" in message
    assert "mlx" in message or "apple" in message


def test_reguweave_nestboot_and_runner_api():
    backend = _RecordingBackend()
    dataset = _dataset()
    data = Data(dataset)

    def _infer(ds: Any, **kwargs: Any) -> tuple[np.ndarray, Any]:
        return ReguWeave(ds, backend=backend, **kwargs)

    from methods import run

    scores, _ = run(_infer, data)
    assert scores.shape == (N_GENES, N_GENES)
    assert np.all(np.diag(scores) == 0.0)

    nb = Nestboot({"fdr_threshold": 0.05})
    results = nb.run_nestboot(
        dataset=data,
        inference_method=_infer,
        nest_runs=2,
        boot_runs=2,
        seed=0,
    )
    assert results.xnet.shape == (N_GENES, N_GENES)
    assert np.all(np.diag(results.xnet) == 0.0)


def test_methods_run_resolves_reguweave_name():
    from methods import run

    backend = _RecordingBackend()
    scores, _ = run("reguweave", _dataset(), backend=backend)
    assert scores.shape == (N_GENES, N_GENES)
