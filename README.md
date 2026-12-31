# BMLC: Baseline Machine Learning for Cheminformatics

Trains baseline ML models from sklearn on various fingerprints and descriptors from RDKit:

- **Featurizers**: Morgan, atom pair, donor pair, topological torsion, RDKit path, Avalon, MACCS, MQN, and RDKit 2D descriptors (raw or normalized, via descriptastorus), and Mordred 2D descriptors (via mordredcommunity). Featurizers can be concatenated, and reactions are featurized as `[reactant FP, product FP - reactant FP]`.
- **Models**: Lasso, Ridge, LinearSVR, SVR, PLS, MLP, random forest, and XGBoost.
- **Hyperparameter search**: Optuna (TPE sampler) minimizes the mean validation RMSE over the provided splits, then the best model is refit on each split.
- **Prediction**: an ensemble of the per-split models, reported as the mean and standard deviation.

## Main commands

```bash
# once, after cloning
brew install uv libomp
uv sync

# train on a csv with precomputed splits
cd examples/ESOL
uv run bash train.sh

# predict with the trained models
uv run bash predict.sh

# open the notebooks (or `uv run jupyter notebook`)
uv run jupyter lab

# run the tests
uv run --group dev pytest
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and, on macOS, the OpenMP runtime used by
XGBoost: `brew install uv libomp`. Without `libomp`, `import xgboost` fails with
`Library not loaded: @rpath/libomp.dylib`. Python 3.12; minimum versions are declared in
`pyproject.toml` and the exact versions used are locked in `uv.lock`.

```bash
uv sync    # creates .venv and installs the package in editable mode
```

`uv sync` also installs the packages needed for the notebooks (JupyterLab, ipykernel,
astartes, hiplot). To skip them, use `uv sync --no-default-groups`.

To run `python` without the `uv run` prefix, activate the environment once per terminal:

```bash
source .venv/bin/activate
```

## Train

`train.py` reads a csv with a SMILES column and a target column, plus a pickle of splits:
a list of `[train_indices, val_indices, test_indices]`, one entry per split.
Featurizer settings come from a yaml file; see `examples/ESOL/featurizer_settings.yaml`.

```bash
uv run python train.py \
    --save_dir results \
    --data_path data.csv \
    --target logSolubility \
    --split_path splits.pkl \
    --featurizer_yaml_path featurizer_settings.yaml \
    --models RF XGB \
    --n_trials 30 \
    --n_cpus_optuna 4
```

| Option | Default | Notes |
|---|---|---|
| `--smiles_column` | `smiles` | |
| `--rxn_mode` | off | SMILES are reactions, `reactants>>products` |
| `--models` | | one or more of `Lasso`, `LinearSVR`, `SVR`, `MLP`, `PLS`, `Ridge`, `RF`, `XGB` |
| `--n_trials` | 32 | Optuna trials per featurizer and model |
| `--n_cpus_optuna` | 4 | trials run in parallel; results are only reproducible run to run with 1 |
| `--n_cpus_featurize` | 2 | |
| `--random_state` | 42 | |

For each featurizer and model, `save_dir` gets `{model}_{name}_best_models.pkl`,
`_y_scalers.pkl`, `_summary.csv`, `_predictions.csv`, and `_optuna_results.csv`, plus
`{name}_settings.yaml` for prediction and `naive_baseline_summary.csv`.

The models are saved with `joblib.dump(..., compress=('zlib', 3))`, which shrinks the
5 random forests of the ESOL example from 96.4 MiB to 28.4 MiB (dump 1.1 s, load 0.3 s).
The file keeps the `.pkl` extension.

## Predict

```bash
uv run python predict.py \
    --save_dir results \
    --data_path new_data.csv \
    --model_path results/RF_MACCS_best_models.pkl \
    --y_scaler_path results/RF_MACCS_y_scalers.pkl \
    --featurizer_yaml_path results/MACCS_settings.yaml \
    --pred_name predictions.csv
```

The output csv has `mean_pred`, `ensemble_std`, and one column per split model.

`predict.py` loads the models with `joblib.load`, which reads the first bytes of the file
to detect whether it is compressed and handles both cases. Files saved with `joblib.dump`
(compressed or not) and older files saved with `pickle.dump` (such as
`examples/RDB7/training_results/XGB_MACCS_best_models.pkl`) all load without any option.
`pickle.load` cannot read a compressed file, so use `baseline_models.utils.utils.load_models`
(or `joblib.load`) when loading the `_best_models.pkl` files in your own code. Like pickle,
joblib can run arbitrary code when loading, so only load files you trust, with the same
scikit-learn and xgboost versions that saved them.

## Examples

| Folder | Dataset | Scripts |
|---|---|---|
| `examples/ESOL` | aqueous solubility, 1,128 molecules, scaffold and random splits | `train.sh`, `predict.sh` |
| `examples/RDB7` | reaction barrier `dE0`, 23,854 reactions (forward and reverse), random splits | `train.sh`, `predict.sh` |

Run each script from its own folder, e.g. `cd examples/RDB7 && uv run bash train.sh`.

### RDKit 2026.03.1 changed `NumHAcceptors`

RDKit 2026.03.1 changed the H-bond acceptor SMARTS used by `NumHAcceptors`
(`rdMolDescriptors.CalcNumHBA`, version 2.0.1 to 2.0.2) so that aromatic nitrogens with
three connections, such as the N in N-methylpyrrole or N-methylpyridone, are no longer
counted. Caffeine goes from 6 acceptors to 3, which matches PubChem. The change is
[rdkit issue #8997](https://github.com/rdkit/rdkit/issues/8997), fixed in
[rdkit PR #9060](https://github.com/rdkit/rdkit/pull/9060) and listed under Bug Fixes in the
[Release_2026_03_1 notes](https://github.com/rdkit/rdkit/releases/tag/Release_2026_03_1).

As a result, the `rdkit_2d` and `rdkit_2d_normalized` features differ from those made with
older RDKit versions for any molecule containing such a nitrogen (37 of the 1,128 ESOL
molecules). descriptastorus still normalizes this column with a distribution fitted to the
old definition.

## Mordred descriptors

The `mordred` featurizer computes the 1613 Mordred 2D descriptors with
[mordredcommunity](https://github.com/JacksonBurns/mordred-community) (imported as
`mordred`). The original `mordred` package does not install with numpy 2 and Python 3.12.
The 3D descriptors are not used because they need conformers. Mordred reports a value it
cannot compute, such as the maximum E-state of an atom type the molecule does not contain,
as NaN. `mordred` cannot be concatenated with other featurizers (`mordred+morgan`).

Select it in the featurizer settings yaml like any other featurizer. It takes no settings:

```yaml
mordred:
    parameters:
        - {}
    save_file_name: mordred
```

Descriptors need preprocessing that depends on the training molecules, so it is fit on the
training molecules of each split and stored inside that split's model, which therefore
accepts the raw featurizer output and `predict.py` needs no extra step. The same
preprocessing is used for every model type and for reactions:

1. Drop columns in which fewer than 5 training molecules differ from the most common value.
   This removes constant and all-NaN columns and columns that single out one or a few molecules.
2. z-score with the mean and standard deviation of the observed (non-NaN) training values.
3. Replace NaN with 0, the training mean after z-scoring.
4. Clip to +-6 standard deviations.

Each model checks that the Mordred descriptor set matches the one it was fit on and
warns if the `mordredcommunity` version differs. The design follows
[fastprop](https://github.com/JacksonBurns/fastprop/blob/4a93eeeb0841d79272121926b5697e0fe7fd4956/fastprop/data.py#L85-L118),
except that the variance uses observed values only and the clip is on by default as in the
[CheMeleon Mordred baselines](https://github.com/JacksonBurns/chemeleon/blob/b5e5bd88a7070c3f278e7e65e85b792617bf125c/models/rf_mordred/evaluate.py#L181-L191).

## Notebooks

```bash
uv run jupyter lab        # file browser, tabs, and terminals in one window
uv run jupyter notebook   # one notebook per browser tab
```

Both open the same `.ipynb` files and use the project environment's kernel. Start them with
`uv run` (or after `source .venv/bin/activate`) so the command comes from `.venv`. A bare
`jupyter notebook` outside the environment can start another Python's Jupyter, such as
Anaconda's, which does not have rdkit.

In VS Code, select `.venv/bin/python` as the notebook kernel instead.

| Notebook | Contents |
|---|---|
| `examples/ESOL/splits/create_splits_astartes.ipynb` | Creates the ESOL random and scaffold splits; rerunning overwrites the two split pickles |
| `examples/ESOL/UQ_RDKFingerprint_Tanimoto.ipynb` | Whether Tanimoto similarity to the training set predicts error on split 0 |
| `ipython/compare_fingerprint_generators.ipynb` | Checks that different RDKit APIs give the same Morgan and atom pair fingerprints |
| `ipython/parallel_plot.ipynb` | HiPlot parallel-coordinates plot of Optuna results |

## Tests

The tests cover the Mordred featurizer and its preprocessing: the minimum-support filter,
z-scoring on observed values, NaN filling, clipping, the descriptor-set check, reaction
mode, and training, saving and loading a model. They take about 5 seconds. The `dev` group
holds pytest and is not installed by `uv sync`.

```bash
uv run --group dev pytest             # all tests; the first run installs pytest
uv run --group dev pytest -k clip     # only tests with "clip" in their name
uv run --group dev pytest -x -q       # stop at the first failure, short output
```

Or install pytest once and use the activated environment: `uv sync --group dev`, then
`source .venv/bin/activate` and `pytest`. The tests are in `tests/`.

## Updating package versions

```bash
uv lock --upgrade   # newest versions allowed by pyproject.toml
uv sync
```

Rerun the examples and notebooks to check the outputs, then commit the updated `uv.lock`.

## Project structure

```
├── baseline_models/
│   ├── main.py                 # BaselineML: featurize, Optuna search, refit, save
│   ├── training.py             # train_model, Optuna objective, naive baseline, metrics
│   ├── models.py               # model constructors and their search spaces
│   ├── features/               # featurizers, create_features, and Mordred preprocessing
│   ├── plotting_utils/         # parity, residual, and classification plots
│   └── utils/                  # CLI parsing, logging, yaml
├── train.py                    # CLI: train
├── predict.py                  # CLI: predict
├── tests/                      # pytest tests for the Mordred featurizer and preprocessing
├── examples/                   # ESOL and RDB7 data, splits, scripts, and results
├── ipython/                    # notebooks
├── pyproject.toml
└── uv.lock
```
