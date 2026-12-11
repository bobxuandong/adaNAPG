"""Rebuild the fixed 5,600/1,400 GISETTE experiment split from UCI."""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..common import input_file, save_arrays


URL = "https://archive.ics.uci.edu/static/public/170/gisette.zip"
SHA256 = "430bb631b3e494659f13763c117f06f5aa8a269b0d8e13ccf5b71d95303f3808"
ASSETS = Path(__file__).resolve().parent / "assets"
SPLIT = ASSETS / "split_indices.npz"


def load_uci(archive, name, dtype):
    member = next(member for member in archive.namelist() if Path(member).name == name)
    with archive.open(member) as stream:
        return np.loadtxt(stream, dtype=dtype)


def scale_features(train, validation):
    """Apply the published feature scales and six-decimal input precision."""
    upper = train.max(axis=0)
    # The validation scaling uses its own maximum for features absent from train.
    validation_upper = np.where(upper > 0, upper, validation.max(axis=0))
    lookup = np.zeros((1000, 1000), dtype=np.float32)
    precision = Decimal("0.000001")
    for maximum in np.unique(np.r_[upper, validation_upper]):
        if maximum:
            lookup[maximum] = [
                float(Decimal(f"{2 * raw / int(maximum) - 1:.6g}").quantize(precision, rounding=ROUND_HALF_UP))
                for raw in range(1000)
            ]
    return np.vstack((lookup[upper, train], lookup[validation_upper, validation]))


def prepare(directory, raw_dir):
    train_path, test_path = directory / "train.npz", directory / "test.npz"
    if train_path.exists() and test_path.exists():
        return directory
    source = input_file(URL, SHA256, directory, raw_dir)
    with ZipFile(source) as archive:
        train = load_uci(archive, "gisette_train.data", np.int16)
        validation = load_uci(archive, "gisette_valid.data", np.int16)
        # Match the class sign convention used by the experiment solvers.
        labels = -np.concatenate([
            load_uci(archive, "gisette_train.labels", np.float32),
            load_uci(archive, "gisette_valid.labels", np.float32),
        ])
    features = scale_features(train, validation)
    with np.load(SPLIT, allow_pickle=False) as indices:
        for split, path in (("train", train_path), ("test", test_path)):
            save_arrays(path, Y=features[indices[split]], Z=labels[indices[split], None])
    return directory


def load_data(path, device):
    import torch

    data = {}
    for split in ("train", "test"):
        with np.load(path / f"{split}.npz", allow_pickle=False) as archive:
            features = torch.from_numpy(archive["Y"])
            labels = torch.from_numpy(archive["Z"]).reshape(-1)
        features = torch.cat((features, torch.ones((len(features), 1), dtype=features.dtype)), dim=1)
        data[f"full_{split}_feature"] = features.to(device)
        data[f"full_{split}_label"] = labels.to(device)
    return data
