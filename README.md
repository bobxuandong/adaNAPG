# adaNAPG main experiments

Use Python 3.11. From this folder, install the dependencies and run a short check.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py run all --smoke
```

Run the full experiments individually.

```bash
python run.py run gisette
python run.py run matrix
python run.py run inventory
```

The commands above automatically download or generate any missing data.

- **GISETTE logistic regression** downloads `gisette.zip` to `data/gisette/`, scales the 5,000 features, and uses the bundled row indices for the 5,600/1,400 split. The solver adds an intercept and runs both regularization settings. [UCI dataset](https://archive.ics.uci.edu/dataset/170/gisette)
- **Low-rank matrix completion** generates the rank-five, 150 × 150 instance with seed 0 and saves it in `data/matrix/`. The instance includes the noisy observations and train, validation, and test splits.
- **Inventory control** downloads `test_bom_1000.pkl` to `data/inventory/`. The full run generates 50-period demand trajectories from the network's parameters. [Wang and Hong simulation and data](https://github.com/wangruohai/LSIO-RNNISA)

To use previously downloaded files, keep `gisette.zip` and `test_bom_1000.pkl` in one directory and pass `--raw-dir /path/to/downloads`.

Each run writes CSV traces, its settings, and a paired PDF under `results/full/` or `results/smoke/`.
