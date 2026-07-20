# Surrogate Model ATLAS internal for MSVertex analysis

Python framework for training and applying a surrogate model for the ATLAS MSVertex long-lived particle analysis.

The goal of this repository is to reproduce and reinterpret MSVertex exclusion limits using event-level kinematic information and a machine-learning classifier. The code supports both ntuple-based studies and standalone generated samples.

## Code attribution and disclaimer

This repository contains research code developed for MSVertex reinterpretation studies using surrogate-model techniques.

This work is connected to the public LLP recasting repository [`llprecasting/recastingCodes`](https://github.com/llprecasting/recastingCodes) and follows the continuity of the work initiated by Abdelhamid Haddad. It was developed within the framework of the MSVertex surrogate-model project led by Dr. Louie Dartmoor Corpe.

Some utility files included in this repository were originally written by another contributor and are related to the repository [`ThomasChehab/recastingCodes`](https://github.com/ThomasChehab/recastingCodes). In particular, this concerns files such as:

* `tools/hepmc_parser.py`
* `tools/lhe_parser.py`
* `tools/computation_hep.py`
* `tools/samples.py`


In addition, some external directories stored under `tools/` originate from ATLAS-related software or analysis material and are kept here to preserve compatibility with the recasting workflow. This includes, in particular:

* `tools/abcd_pyhf/`
* `tools/madgraph/`
* `tools/models/`
* `tools/MSVertex/`

This repository is not an official ATLAS software package and does not provide official ATLAS results. The code, plots and numerical outputs should be understood as research-level reinterpretation tools and not as endorsed ATLAS material.

## Python environment

This workflow was developed and validated with **Python 3.9**. The exact package versions required to reproduce the validated environment are listed in `requirements.txt`.

From the repository root, create and activate an isolated Python environment:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify that all installed packages have compatible dependencies:

```bash
python -m pip check
```

Keep the virtual environment active while running the workflow. To leave it
once you have finished working in the current terminal session, run:

```bash
deactivate
```

## Status

The main SuMo, standalone and zalp_extend pipelines are functional.

The applicability-boundary script is currently under cleanup and should be treated as a development tool.

## Supported signal models

The current implementation supports:

* `ZALP`
* `ZH`
* `HZZd`
* `HSS`
* `HChiChi`

Models can also be trained by physics family:

* `ZX_family`: `ZALP`, `ZH`, `HZZd`
* `ggHX_family`: `HSS`, `HChiChi`

## Repository structure

```text
Surrogate Model ATLAS internal for MSVertex analysis/
├── config/
│   ├── dataset.py                        # Dataset features and training configuration
│   ├── default.py                        # Global paths, luminosity, cτ scan and model groups
│   └── plot_config.py                    # Plot styles, HEPData files and benchmark configuration
│
├── data/                                 # Directory containing the HEPData CSV file required for plotting
│ 
├── pipeline/
│   ├── plotting/
│   │   ├── applicability.py              # SuMo-to-ATLAS comparison and applicability metrics
│   │   ├── atlas_curves.py               # ATLAS observed curves and uncertainty-band rendering
│   │   ├── benchmark_utils.py            # Mass parsing, benchmark filtering and plot factors
│   │   ├── efficiency_plots.py           # Ntuple-versus-BDT efficiency plots
│   │   ├── hepdata.py                    # HEPData CSV parsing and validation
│   │   ├── legends.py                    # Combined and deduplicated plot legends
│   │   ├── overlays.py                   # Ntuple and BDT point overlays
│   │   ├── plots.py                      # High-level plotting orchestration
│   │   └── plotting_model_perf.py        # Classifier-performance and validation plots
│   │
│   ├── evaluate.py                       # Classifier evaluation and prediction utilities
│   ├── limits.py                         # Statistical exclusion-limit computation
│   ├── paths.py                          # Centralised input, output and cache paths
│   ├── preprocessing.py                  # Feature preprocessing and engineering
│   ├── standalone.py                     # Standalone-sample preparation and grouping
│   ├── training.py                       # Dataset preparation and model training
│   ├── utils.py                          # Shared pipeline helper functions
│   └── yields.py                         # Ntuple and BDT yield computation
│
├── scripts/
│   ├── config.json                       # Runtime configuration used by the main scripts
│   ├── SuMo_Pipeline.py                  # Main ntuple-based SuMo pipeline
│   ├── SuMo_Pipeline_extend.py           # Extended ZALP pipeline
│   ├── Standalone_Pipeline.py            # Standalone reinterpretation pipeline
│   └── SuMo_applicability_boundaries.py  # Applicability-boundary studies and scans
│                                      
│
├── tools/
│   ├── computations.py                   # ROOT DataFrame construction and numerical helpers
│   ├── detector_masks.py                 # MS barrel/endcap detector-acceptance masks
│   ├── hepmc_parser.py                   # HepMC event-topology and particle parsing
│   ├── lhe_parser.py                     # LHE event parsing utilities
│   ├── mass_ctau.py                      # Mass, lifetime and channel extraction
│   └── samples.py                        # Sample metadata, uncertainties and normalisation
│
├── README.md                             # Project overview, setup and usage documentation
└── requirements.txt                      # Install the required dependencies
```

## Workflow

The main SuMo pipeline is divided into seventh steps:

1. Build or load the dataset configuration.
2. Read ROOT ntuples and compute event-level dataframes.
3. Train or load the classifier.
4. Evaluate model performance.
5. Compute predicted and reference yields.
6. Compute exclusion limits.
7. Produce diagnostic and final limit plots.

The standalone pipeline applies the trained SuMo model to generated standalone samples, computes the corresponding yields and limits, and compares them to the ntuple-based reference.

## Configuration

Global paths and analysis constants are defined in:

```text
config/default.py
```

The main configuration object is `PipelineConfig`.

Important fields:

```python
eos_root = Path("/eos/user/a/agredelu/SuMo_OneForAll")
standalone_root = Path("/eos/user/a/abhaddad/MSVtx_Standalone")
hepdata_dir = Path("/eos/user/a/agredelu/Data")
lumi_pb = 140000.0
ctau_min = 1e-4
ctau_max = 2e3
nb_ctau = 20
```

Before running the pipeline, make sure that:

* `eos_root` points to the directory where outputs should be stored.
* `standalone_root` points to the directory containing standalone generated samples.
* `hepdata_dir` points to the directory containing HEP csv file.

## Dataset configuration and ROOT files

The dataset configuration is defined in:

```text
config/dataset.py
```

This file contains the input ROOT paths and the list of features used for each signal model.

Before running the pipeline, the user must either:

1. modify the ROOT file paths in `config/dataset.py` so that they point to ROOT files located in an accessible workspace;
2. or have read access to the default ROOT file paths already defined in the repository.

By default, the dataset paths point to CERN AFS/CernBox locations such as:

```text
/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/ZALP/*.root
/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/ZH/*.root
/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/HZZd/*.root
/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/HSS/*.root
/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/HChiChi/*.root
```

If these paths are not accessible, the pipeline will not find the input ROOT files. In that case, edit the `path` entries in the `inDirs` dictionary inside `config/dataset.py`.

Example:

```python
inDirs = {
    "ZALP": {
        "path": "/path/to/your/ZALP/*.root",
        "features": [
            "llp1_Lxy",
            "llp1_Lz",
            "llp1_eta",
            "llp1_pT",
            "llp1_ET",
            "llp1_child_pdgId",
            "llp2_Lxy",
            "llp2_Lz",
            "llp2_eta",
            "llp2_pT",
            "llp2_ET",
            "llp2_child_pdgId",
            "Z_pt",
            "Z_eta",
        ],
    },
}
```

The feature lists should only be modified if the structure of the ROOT ntuples is different from the expected one.

## Run the main SuMo pipeline

Example for a single signal model:

```bash
python3 scripts/SuMo_Pipeline.py \
  --sel ZALP \
  --eos_path /eos/user/a/agredelu/SuMo_OneForAll \
  --prepare_all_model false \
  --erase_classifier false \
  --erase_evaluation false \
  --erase_yield false \
  --erase_limits false \
  --weighted false
```

Example using a family model:

```bash
python3 scripts/SuMo_Pipeline.py \
  --sel HChiChi \
  --eos_path /eos/user/a/agredelu/SuMo_OneForAll \
  --prepare_all_model true \
  --erase_classifier false \
  --erase_evaluation false \
  --erase_yield false \
  --erase_limits false \
  --weighted false
```

When `--prepare_all_model true` is used, the model is trained on the corresponding model family instead of a single selection.

## Run the standalone pipeline

```bash
python3 scripts/Standalone_Pipeline.py \
  --sel HChiChi \
  --eos_path /eos/user/a/agredelu/SuMo_OneForAll \
  --prepare_all_model true \
  --erase_parsing false \
  --erase_classifier false \
  --erase_yield false \
  --erase_limits false
```

The standalone pipeline expects generated samples under:

```text
<standalone_root>/<sel>/
```

For example:

```text
/eos/user/a/abhaddad/MSVtx_Standalone/HChiChi/
```

## Applicability-boundary studies

A dedicated script is available to study where the standalone reinterpretation is valid or invalid in kinematic space:

```bash
python3 scripts/SuMo_applicability_boundaries.py \
  --sel ZH \
  --eos_path /eos/user/a/agredelu/SuMo_OneForAll
```

This script is still experimental.

## Useful command-line flags

| Flag                  | Description                                                            |
| --------------------- | ---------------------------------------------------------------------- |
| `--sel`               | Signal selection to process: `ZALP`, `ZH`, `HZZd`, `HSS`, or `HChiChi` |
| `--eos_path`          | Main output directory                                                  |
| `--prepare_all_model` | Use a grouped model family instead of a single-model training          |
| `--erase_classifier`  | Retrain the classifier and rebuild the training dataset                |
| `--erase_evaluation`  | Recompute evaluation outputs                                           |
| `--erase_yield`       | Recompute yields                                                       |
| `--erase_limits`      | Recompute exclusion limits                                             |
| `--erase_parsing`     | Reparse standalone generated samples                                   |
| `--weighted`          | Use weighted limit computation                                         |

## Outputs

Outputs are written under the configured EOS directory, typically with the following structure:

```text
<eos_root>/<model_owner>/
├── data/
├── models/
├── evaluation/
├── training_plots/
└── <sel>_results/
    ├── plots/
    └── standalone_results/
```

The main output files include:

* cached dataframes
* trained classifiers
* scaler parameters
* evaluation summaries
* yield tables
* exclusion-limit tables
* diagnostic plots
* final exclusion-limit comparison plots

## Dependencies

The repository mainly relies on the standard Python scientific stack:

```text
numpy
pandas
matplotlib
scikit-learn
xgboost
torch
uproot
```

Additional dependencies may be required depending on the standalone sample format.
