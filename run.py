"""Prepare data and reproduce the three main adaNAPG experiments."""

import argparse
from importlib import import_module
import os
from pathlib import Path
from tempfile import gettempdir


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "gisette": "gisette",
    "matrix": "matrix_completion",
    "inventory": "inventory_control",
}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least one")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("experiment", choices=(*EXPERIMENTS, "all"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/full or results/smoke")
    parser.add_argument("--smoke", action="store_true", help="Run a short check of every method")
    parser.add_argument("--raw-dir", type=Path, help="Read downloaded input files from this local directory")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu", help="PyTorch device for GISETTE")
    parser.add_argument("--threads", type=positive_int, default=1, help="Compute threads for GISETTE and matrix completion")
    parser.add_argument(
        "--workers", type=positive_int, default=4,
        help="Parallel simulation workers for inventory (default: %(default)s)",
    )
    args = parser.parse_args()

    output = args.output_dir or ROOT / "results" / ("smoke" if args.smoke else "full")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "adanapg-matplotlib"))
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(args.threads)

    from threadpoolctl import threadpool_limits

    selected = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    for experiment in selected:
        package = f"experiments.{EXPERIMENTS[experiment]}"
        data = import_module(f"{package}.data")
        with threadpool_limits(limits=args.threads):
            dataset = data.prepare(args.data_dir / experiment, args.raw_dir)
            print(f"Prepared {experiment}: {dataset}", flush=True)
            if args.action == "run":
                runner = import_module(f"{package}.run")
                runner.run(dataset, output / experiment, args)


if __name__ == "__main__":
    main()
