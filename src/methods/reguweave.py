"""ReguWeave GRN inference — amortized 2D alternating-attention model.

ReguWeave is the ``sparselink.avici_grn`` transformer from
https://github.com/graffold/sparselink. Inference needs a trained checkpoint
and Apple MLX (``pip install 'sparselink[mlx]'``). ``mlx`` and the
``avici_grn`` modules stay optional so pyGS installs and tests on Linux/CPU.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import numpy as np

from datastruct.Dataset import Dataset

ScoreMode = Literal["prob_signed", "prob", "signed", "signed_score"]

_IMPORT_ERROR = (
    "ReguWeave requires sparselink.avici_grn and Apple MLX. "
    "Install with: pip install 'sparselink[mlx]' "
    "(or pip install 'pyGS[reguweave]' on Apple Silicon). "
    "Then pass checkpoint= to a v3 best_combo directory "
    "(config.json + weights.safetensors), a .safetensors file, or a .npz archive. "
    "Source: https://github.com/graffold/sparselink"
)

_SCORE_MODES = frozenset({"prob_signed", "prob", "signed", "signed_score"})


def _sigmoid(x: np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def score_edges(
    edge_logits: np.ndarray,
    signed_weights: np.ndarray,
    mode: str = "prob_signed",
) -> np.ndarray:
    """Convert ReguWeave heads to a directed ``(N, N)`` score matrix.

    ``A[i, j]`` is the score of regulator ``j`` on target ``i``. The diagonal
    is set to 0.
    """
    if mode not in _SCORE_MODES:
        raise ValueError(
            "score must be 'prob_signed', 'prob', 'signed', or 'signed_score'"
        )
    logits = np.asarray(edge_logits, dtype=np.float64)
    weights = np.asarray(signed_weights, dtype=np.float64)
    if (
        logits.shape != weights.shape
        or logits.ndim != 2
        or logits.shape[0] != logits.shape[1]
    ):
        raise ValueError(
            "edge_logits and signed_weights must be square and the same shape"
        )
    probs = _sigmoid(logits)
    if mode == "prob":
        scores = probs
    elif mode == "signed":
        scores = weights
    elif mode == "signed_score":
        scores = probs * weights
    else:
        scores = probs * np.sign(weights)
    scores = np.asarray(scores, dtype=np.float64)
    np.fill_diagonal(scores, 0.0)
    return scores


def _expression_and_design(
    dataset: Dataset | Any,
) -> tuple[np.ndarray, np.ndarray | None]:
    if hasattr(dataset, "Y"):
        expression, design = dataset.Y, getattr(dataset, "P", None)
    elif hasattr(dataset, "data") and dataset.data is not None:
        expression = dataset.data.Y
        design = getattr(dataset.data, "P", None)
    else:
        raise ValueError("Dataset must contain an expression matrix Y")
    if expression is None:
        raise ValueError("Dataset must contain an expression matrix Y")
    Y = np.asarray(expression, dtype=float)
    if Y.ndim != 2:
        raise ValueError(f"Y must be genes × samples, got shape {Y.shape}")
    if design is None:
        return Y, None
    P = np.asarray(design, dtype=float)
    if P.shape != Y.shape:
        raise ValueError("Y and P must have the same genes × samples shape")
    return Y, P


def _resolve_checkpoint(checkpoint: str | Path | None) -> str | Path | None:
    if checkpoint is not None:
        return checkpoint
    env = os.environ.get("REGUWEAVE_CHECKPOINT") or os.environ.get(
        "PYGS_REGUWEAVE_CHECKPOINT"
    )
    return env or None


def _load_sparselink_backend(
    checkpoint: str | Path | None = None,
) -> Any:
    """Import the optional MLX / sparselink.avici_grn backend."""
    try:
        from sparselink.avici_grn.model import HAS_MLX
    except ImportError as exc:
        raise ImportError(_IMPORT_ERROR) from exc
    if not HAS_MLX:
        raise ImportError(_IMPORT_ERROR)
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise ImportError(_IMPORT_ERROR) from exc

    resolved = _resolve_checkpoint(checkpoint)
    if resolved is None:
        raise ValueError(
            "ReguWeave needs a trained checkpoint. Pass checkpoint= or set "
            "REGUWEAVE_CHECKPOINT to a v3 best_combo directory, .safetensors, or .npz."
        )
    return _SparselinkBackend(resolved, mx)


class _SparselinkBackend:
    """Call sparselink.avici_grn, preferring the registered inference method."""

    def __init__(self, checkpoint: str | Path, mx: Any) -> None:
        self.checkpoint = Path(checkpoint)
        self._mx = mx
        self._method: Any | None = None
        self._model: Any | None = None

    def predict(
        self, Y: np.ndarray, P: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        method = self._registered_method()
        if method is not None:
            result = method.fit(Y.T, None if P is None else P.T)
            metadata = getattr(result, "metadata", None) or {}
            if "edge_logits" in metadata and "signed_weights" in metadata:
                return {
                    "edge_logits": np.asarray(
                        metadata["edge_logits"], dtype=np.float64
                    ),
                    "signed_weights": np.asarray(
                        metadata["signed_weights"], dtype=np.float64
                    ),
                }
            scores = np.asarray(result.adjacency_matrix, dtype=np.float64)
            return {"scores": scores}

        model = self._loaded_model()
        from sparselink.avici_grn.features import build_raw_matrix_features

        feats = build_raw_matrix_features(Y, P)
        logits, weights = model(self._mx.array(feats))
        self._mx.eval(logits, weights)
        return {
            "edge_logits": np.array(logits, dtype=np.float64),
            "signed_weights": np.array(weights, dtype=np.float64),
        }

    def _registered_method(self) -> Any | None:
        if self._method is not None:
            return self._method
        try:
            import sparselink.methods  # noqa: F401
            from sparselink import get_method

            method_cls = get_method("avici_grn")
        except (ImportError, KeyError, ValueError):
            return None
        self._method = method_cls(checkpoint=str(self.checkpoint), score="prob_signed")
        return self._method

    def _loaded_model(self) -> Any:
        if self._model is not None:
            return self._model
        path = self.checkpoint
        if path.suffix == ".npz":
            self._model = _load_npz_checkpoint(path)
            return self._model
        from sparselink.avici_grn.checkpoint import load_avici_grn_checkpoint

        model, _config = load_avici_grn_checkpoint(path)
        self._model = model
        return model


def _load_npz_checkpoint(path: Path) -> Any:
    """Load weights from a .npz next to config.json, or from arrays in the archive."""
    from sparselink.avici_grn.checkpoint import load_avici_grn_checkpoint
    from sparselink.avici_grn.config import AviciGRNConfig
    from sparselink.avici_grn.model import AviciGRNModel

    sibling = path.parent / "config.json"
    if sibling.exists() and (path.parent / "weights.safetensors").exists():
        model, _config = load_avici_grn_checkpoint(path.parent)
        return model
    archive = np.load(path, allow_pickle=False)
    config_path = path.with_suffix(".json")
    if not config_path.exists():
        config_path = sibling
    if not config_path.exists():
        raise FileNotFoundError(
            f"ReguWeave .npz checkpoint {path} needs a config.json beside it"
        )
    import json

    raw = json.loads(config_path.read_text())
    config = AviciGRNConfig.from_dict(raw)
    model = AviciGRNModel(config)
    weights = {key: archive[key] for key in archive.files}
    model.load_weights(list(weights.items()))
    model.eval()
    return model


def _as_heads(
    prediction: Any,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if isinstance(prediction, dict):
        scores = prediction.get("scores")
        logits = prediction.get("edge_logits")
        weights = prediction.get("signed_weights")
        return (
            None if scores is None else np.asarray(scores, dtype=np.float64),
            None if logits is None else np.asarray(logits, dtype=np.float64),
            None if weights is None else np.asarray(weights, dtype=np.float64),
        )
    if isinstance(prediction, np.ndarray):
        return np.asarray(prediction, dtype=np.float64), None, None
    metadata = getattr(prediction, "metadata", None) or {}
    adjacency = getattr(prediction, "adjacency_matrix", None)
    logits = metadata.get("edge_logits")
    weights = metadata.get("signed_weights")
    return (
        None if adjacency is None else np.asarray(adjacency, dtype=np.float64),
        None if logits is None else np.asarray(logits, dtype=np.float64),
        None if weights is None else np.asarray(weights, dtype=np.float64),
    )


def _threshold_stack(
    scores: np.ndarray, threshold_range: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    fractions = np.asarray(threshold_range, dtype=float)
    nonzero = np.abs(scores[scores != 0])
    n_genes = scores.shape[0]
    if nonzero.size == 0:
        return np.zeros((n_genes, n_genes, len(fractions))), np.zeros(len(fractions))
    zeta_min = float(np.min(nonzero) - np.finfo(float).eps)
    zeta_max = float(np.max(nonzero) + 10 * np.finfo(float).eps)
    cutoffs = fractions * (zeta_max - zeta_min) + zeta_min
    stack = np.zeros((n_genes, n_genes, len(cutoffs)))
    magnitude = np.abs(scores)
    for index, cutoff in enumerate(cutoffs):
        kept = scores.copy()
        kept[magnitude <= cutoff] = 0.0
        stack[:, :, index] = kept
    return stack, cutoffs


def ReguWeave(
    dataset: Dataset | Any,
    threshold_range: np.ndarray | list[float] | None = None,
    checkpoint: str | Path | None = None,
    score: ScoreMode | str = "prob_signed",
    use_perturbations: bool = True,
    backend: Any | None = None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray | float]:
    """Infer a directed GRN with ReguWeave.

    ``Y`` and optional ``P`` are genes × samples, matching other pyGS methods.
    ``P=None`` runs expression-only inference. The returned matrix uses the
    GeneSPIDER layout ``A[target, regulator]`` (``A[i, j]`` is ``j -> i``)
    with self-loops set to 0.

    Args:
        dataset: Dataset or Data object with ``Y`` and optional ``P``.
        threshold_range: Optional 0–1 cutoffs. When given, returns a 3D stack.
        checkpoint: v3 ``best_combo`` directory, ``.safetensors``, or ``.npz``.
        score: ``prob_signed`` (default), ``prob``, ``signed``, or ``signed_score``.
        use_perturbations: If False, ignore ``P`` and run expression-only.
        backend: Optional object with ``predict(Y, P)`` for tests or custom runtimes.
        **kwargs: Ignored extras so NestBoot can pass unused method arguments.

    Returns:
        ``(network, aux)``. ``network`` is ``(N, N)``, or ``(N, N, n_thresholds)``
        when ``threshold_range`` is set. ``aux`` is the mean squared score, or
        the cutoff values used for the stack.
    """
    del kwargs
    Y, P = _expression_and_design(dataset)
    if not use_perturbations:
        P = None
    if score not in _SCORE_MODES:
        raise ValueError(
            "score must be 'prob_signed', 'prob', 'signed', or 'signed_score'"
        )

    runner = backend if backend is not None else _load_sparselink_backend(checkpoint)
    prediction = runner.predict(Y, P) if hasattr(runner, "predict") else runner(Y, P)
    ready, logits, weights = _as_heads(prediction)
    if logits is not None and weights is not None:
        scores = score_edges(logits, weights, mode=str(score))
    elif ready is not None:
        scores = np.asarray(ready, dtype=np.float64)
        if scores.shape != (Y.shape[0], Y.shape[0]):
            raise ValueError(
                f"ReguWeave backend returned shape {scores.shape}, expected {(Y.shape[0], Y.shape[0])}"
            )
        np.fill_diagonal(scores, 0.0)
        if score == "prob":
            scores = np.abs(scores)
    else:
        raise ValueError(
            "ReguWeave backend must return scores or edge_logits/signed_weights"
        )

    if threshold_range is None:
        return scores, float(np.mean(scores**2))
    return _threshold_stack(scores, np.asarray(threshold_range, dtype=float))
