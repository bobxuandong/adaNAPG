"""Generate and load the synthetic low-rank matrix completion instance."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ..common import save_arrays
from .problem import _safe_svd


@dataclass
class MatrixCompletionDataset:
    dataset_id: str
    dataset_hash: str
    dataset_seed: int
    d1: int
    d2: int
    rank: int
    obs_prob: float
    empirical_obs_prob: float
    noise_sigma: float
    spectrum: str
    train_frac: float
    val_frac: float
    test_frac: float
    M_star: np.ndarray
    train_rows: np.ndarray
    train_cols: np.ndarray
    train_vals: np.ndarray
    val_rows: np.ndarray
    val_cols: np.ndarray
    val_vals: np.ndarray
    test_rows: np.ndarray
    test_cols: np.ndarray
    test_vals: np.ndarray
    observed_rows: np.ndarray
    observed_cols: np.ndarray
    observed_vals: np.ndarray
    singular_values: np.ndarray
    lambda_max: float


def stable_json(data: Dict[str, object]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def stable_hash(data: Dict[str, object], n: int = 10) -> str:
    return hashlib.sha1(stable_json(data).encode("utf-8")).hexdigest()[:n]


def format_float_for_id(value: float) -> str:
    return f"{float(value):.6g}".replace(".", "p").replace("-", "m")


def dataset_config(
    d1: int,
    d2: int,
    rank: int,
    obs_prob: float,
    noise_sigma: float,
    spectrum: str,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    dataset_seed: int,
) -> Dict[str, object]:
    return {
        "d1": int(d1),
        "d2": int(d2),
        "rank": int(rank),
        "obs_prob": float(obs_prob),
        "noise_sigma": float(noise_sigma),
        "spectrum": str(spectrum),
        "train_frac": float(train_frac),
        "val_frac": float(val_frac),
        "test_frac": float(test_frac),
        "dataset_seed": int(dataset_seed),
    }


def make_dataset_id(config: Dict[str, object]) -> Tuple[str, str]:
    dataset_hash = stable_hash(config)
    dataset_id = (
        f"mc_d{config['d1']}_d{config['d2']}_r{config['rank']}"
        f"_p{format_float_for_id(float(config['obs_prob']))}"
        f"_sig{format_float_for_id(float(config['noise_sigma']))}"
        f"_{config['spectrum']}_seed{config['dataset_seed']}_{dataset_hash}"
    )
    return dataset_id, dataset_hash


def split_sizes(total: int, train_frac: float, val_frac: float, test_frac: float) -> Tuple[int, int, int]:
    fractions = np.asarray([train_frac, val_frac, test_frac], dtype=float)
    if np.any(fractions < 0.0) or fractions.sum() <= 0.0:
        raise ValueError("split fractions must be nonnegative and not all zero")
    fractions = fractions / fractions.sum()
    raw = np.floor(total * fractions).astype(int)
    remainder = total - int(raw.sum())
    if remainder > 0:
        order = np.argsort(-(total * fractions - raw))
        raw[order[:remainder]] += 1
    active = np.flatnonzero(fractions > 0.0)
    for idx in active:
        if total >= len(active) and raw[idx] == 0:
            donor = int(np.argmax(raw))
            raw[donor] -= 1
            raw[idx] += 1
    return int(raw[0]), int(raw[1]), int(raw[2])


def observed_spectral_norm(d1: int, d2: int, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> float:
    observed = np.zeros((d1, d2), dtype=float)
    observed[rows, cols] = vals
    singular_values = _safe_svd(observed, compute_uv=False)
    return float(singular_values[0]) if len(singular_values) else 0.0


def generate_matrix_completion_instance(
    d1: int,
    d2: int,
    rank: int,
    obs_prob: float,
    noise_sigma: float,
    seed: int,
    spectrum: str = "decay",
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    G_U = rng.normal(0.0, 1.0, size=(d1, rank))
    G_V = rng.normal(0.0, 1.0, size=(d2, rank))
    U, _ = np.linalg.qr(G_U, mode="reduced")
    V, _ = np.linalg.qr(G_V, mode="reduced")

    if spectrum == "flat":
        singular_values = np.full(rank, 10.0)
    elif spectrum == "decay":
        singular_values = 10.0 * (0.9 ** np.arange(rank))
    else:
        raise ValueError("spectrum must be 'flat' or 'decay'")

    M_star = (U * singular_values) @ V.T

    # This is the only use of Gaussian observation noise.  Saved algorithms
    # later condition on the realized observed matrix A.
    total_entries = d1 * d2
    observed_count = int(rng.binomial(total_entries, obs_prob))
    observed_count = max(observed_count, sum(frac > 0.0 for frac in (train_frac, val_frac, test_frac)))
    observed_count = min(observed_count, total_entries)
    flat_indices = rng.choice(total_entries, size=observed_count, replace=False)
    observed_rows = (flat_indices // d2).astype(np.int64)
    observed_cols = (flat_indices % d2).astype(np.int64)
    observed_vals = M_star[observed_rows, observed_cols] + rng.normal(0.0, noise_sigma, size=observed_count)

    perm = rng.permutation(observed_count)
    observed_rows = observed_rows[perm]
    observed_cols = observed_cols[perm]
    observed_vals = observed_vals[perm].astype(float)

    n_train, n_val, n_test = split_sizes(observed_count, train_frac, val_frac, test_frac)
    train_end = n_train
    val_end = n_train + n_val
    train_rows = observed_rows[:train_end]
    train_cols = observed_cols[:train_end]
    train_vals = observed_vals[:train_end]
    val_rows = observed_rows[train_end:val_end]
    val_cols = observed_cols[train_end:val_end]
    val_vals = observed_vals[train_end:val_end]
    test_rows = observed_rows[val_end : val_end + n_test]
    test_cols = observed_cols[val_end : val_end + n_test]
    test_vals = observed_vals[val_end : val_end + n_test]
    lambda_max = observed_spectral_norm(d1, d2, train_rows, train_cols, train_vals)

    return {
        "M_star": M_star.astype(float),
        "train_rows": train_rows,
        "train_cols": train_cols,
        "train_vals": train_vals.astype(float),
        "val_rows": val_rows,
        "val_cols": val_cols,
        "val_vals": val_vals.astype(float),
        "test_rows": test_rows,
        "test_cols": test_cols,
        "test_vals": test_vals.astype(float),
        "observed_rows": observed_rows,
        "observed_cols": observed_cols,
        "observed_vals": observed_vals.astype(float),
        "singular_values": singular_values.astype(float),
        "lambda_max": np.array(lambda_max, dtype=float),
    }


def validate_dataset(dataset: MatrixCompletionDataset) -> None:
    if dataset.M_star.shape != (dataset.d1, dataset.d2):
        raise ValueError(f"Invalid M_star shape for {dataset.dataset_id}: {dataset.M_star.shape}")
    seen: set[Tuple[int, int]] = set()
    for name, rows, cols, vals in [
        ("train", dataset.train_rows, dataset.train_cols, dataset.train_vals),
        ("val", dataset.val_rows, dataset.val_cols, dataset.val_vals),
        ("test", dataset.test_rows, dataset.test_cols, dataset.test_vals),
    ]:
        if not (len(rows) == len(cols) == len(vals)):
            raise ValueError(f"Inconsistent {name} split lengths for {dataset.dataset_id}")
        if len(rows) and (rows.min() < 0 or rows.max() >= dataset.d1 or cols.min() < 0 or cols.max() >= dataset.d2):
            raise ValueError(f"Out-of-range {name} indices for {dataset.dataset_id}")
        pairs = set(zip(rows.tolist(), cols.tolist()))
        if seen.intersection(pairs):
            raise ValueError(f"Splits are not disjoint for {dataset.dataset_id}")
        seen.update(pairs)
    lambda_check = observed_spectral_norm(
        dataset.d1,
        dataset.d2,
        dataset.train_rows,
        dataset.train_cols,
        dataset.train_vals,
    )
    if not np.isclose(lambda_check, dataset.lambda_max, rtol=1e-10, atol=1e-10):
        raise ValueError(f"lambda_max mismatch for {dataset.dataset_id}")


DATA = dataset_config(150, 150, 5, 0.30, 0.05, "decay", 0.8, 0.1, 0.1, 0)
DATASET_ID, DATASET_HASH = make_dataset_id(DATA)


def prepare(directory, _raw_dir):
    path = directory / f"{DATASET_ID}.npz"
    if not path.exists():
        settings = DATA.copy()
        settings["seed"] = settings.pop("dataset_seed")
        arrays = generate_matrix_completion_instance(**settings)
        save_arrays(path, **arrays)
    return path


def load_dataset(path):
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["lambda_max"] = float(arrays["lambda_max"])
    dataset = MatrixCompletionDataset(
        dataset_id=DATASET_ID,
        dataset_hash=DATASET_HASH,
        empirical_obs_prob=len(arrays["observed_vals"]) / (DATA["d1"] * DATA["d2"]),
        **DATA,
        **arrays,
    )
    validate_dataset(dataset)
    return dataset
