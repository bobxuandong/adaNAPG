"""Data caching and result output for the experiment entry points."""

import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd


def verify_sha256(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected != actual:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")


def input_file(url, sha256, cache, raw_dir):
    name = url.rsplit("/", 1)[-1]
    target = (raw_dir if raw_dir is not None else cache) / name
    if raw_dir is not None or target.exists():
        verify_sha256(target, sha256)
        return target

    cache.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=cache, delete=False) as stream:
            temporary = Path(stream.name)
            with urlopen(url, timeout=60) as response:
                copyfileobj(response, stream)
        verify_sha256(temporary, sha256)
        temporary.replace(target)
    except URLError as error:
        raise RuntimeError(f"Download failed for {url}. Use --raw-dir with a local copy.") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def make_trace(objectives, batch_sizes):
    return pd.DataFrame({
        "iteration": np.arange(len(objectives)),
        "objective": objectives,
        "batch_size": batch_sizes,
        "cumulative_samples": np.cumsum(batch_sizes),
    })


def write_results(output, name, traces, settings, reference=None):
    from matplotlib.figure import Figure

    output.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(10.8, 4.2), layout="constrained")
    left, right = figure.subplots(1, 2)
    ylabel = "Objective value" if reference is None else "Relative optimality gap"
    for method, trace in traces.items():
        values = trace["objective"].to_numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite objective for {method}")
        if reference is not None:
            trace = trace.assign(relative_gap=(values - reference) / reference)
            values = np.maximum(trace["relative_gap"].to_numpy(), 1e-12)
        trace.to_csv(output / f"{method}.csv", index=False)
        line, = left.plot(trace["iteration"], values, label=method)
        mask = trace["cumulative_samples"] > 0
        right.plot(trace.loc[mask, "cumulative_samples"], values[mask], color=line.get_color())
    left.set_xlabel("Iteration")
    right.set_xlabel("Cumulative sample size")
    if reference is not None:
        right.set_xscale("log")
    for axis in (left, right):
        axis.set_ylabel(ylabel)
        if reference is not None:
            axis.set_yscale("log")
        axis.grid(alpha=0.25)
    left.legend(frameon=False)
    path = output / f"{name}.pdf"
    figure.savefig(path)
    (output / "settings.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {path}", flush=True)
