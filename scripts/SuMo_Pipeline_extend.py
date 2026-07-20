#!/usr/bin/env python3

"""
Run the extended SuMo pipeline for ZALP+ samples.

This script executes the dedicated ZALP+ workflow:

1. Load the dataset configuration.
2. Resolve all input and output paths.
3. Build the ZALP+ train/test dataset.
4. Train or load the XGBoost classifier.
5. Evaluate the model with the extended ZALP configuration.
6. Compute signal-region and sideband yields.
7. Produce relative-error and efficiency plots.

Unlike the standard SuMo pipeline, the extended ZALP workflow uses the
``isSR`` and ``isSB`` classes instead of the four ABCD regions.

Example
-------
python3 SuMo_Pipeline_extend.py \
    --sel ZALP+ \
    --eos_path /eos/user/a/agredelu/SuMo_OneForAll \
    --erase_classifier false \
    --erase_evaluation false \
    --erase_yield false \
    --weighted false
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add the repository root to sys.path when the script is launched directly.
# This allows imports such as ``pipeline.*`` and ``config.*`` to work without
# installing the repository as a Python package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import os
import pickle
import time
from typing import Any

import matplotlib.pyplot as plt

from config.dataset import save_dataset
from config.default import PipelineConfig

from pipeline.paths import prepare_paths
from pipeline.training import prepareDataset, train_model, save_params
from pipeline.evaluate import evaluate
from pipeline.plotting.plotting_model_perf import plot_all_diagnostics, plot_relative_error_by_mass
from pipeline.yields import compute_yields
from pipeline.limits import compute_limits
from pipeline.utils import build_points_real_and_bdt_with_bands, build_points_real_and_bdt
from pipeline.plotting.efficiency_plots import plot_fig_efficiency
from pipeline.utils import str2bool

from tools.mass_ctau import build_ctau_map_by_filename
from tools.computations import compute_dataframe, compute_dataframe_zalp_plus


# ============================================================================
# Command-line arguments
# ============================================================================

def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments controlling the extended ZALP pipeline.

    Returns
    -------
    argparse.Namespace
        Parsed runtime options.
    """

    parser = argparse.ArgumentParser(description="SuMo Pipeline Runner")  

    parser.add_argument("--sel", type=str, required=True, help="Selection (ex: ZALP, ZALP+, HZZd, ZH, HSS, HChiChi)")
    parser.add_argument("--eos_path", type=str, required=True)

    parser.add_argument("--erase_classifier", type=str2bool, required=True)
    parser.add_argument("--erase_evaluation", type=str2bool, required=True)
    parser.add_argument("--erase_yield", type=str2bool, required=True)
    parser.add_argument("--weighted", type=str2bool, required=True)

    return parser.parse_args()

# ============================================================================
# Dataset configuration
# ============================================================================

def load_config(
    eos_path: str | Path,
    dataset_root_dir: str | Path,
    dataset_filename: str = "dataset_root_file.pkl",
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Create and load the dataset configuration used by the pipeline.

    The extended pipeline deliberately refreshes the dataset configuration by
    calling ``save_dataset`` before reading the pickle file. This ensures that
    newly added ZALP+ files are included.

    Parameters
    ----------
    eos_path:
        EOS root directory containing the official datasets.

    dataset_root_dir:
        Directory in which the dataset configuration pickle is stored.

    dataset_filename:
        Name of the configuration pickle.

    verbose:
        If True, print each configured dataset path and feature list.

    Returns
    -------
    dict[str, Any]
        Mapping from dataset names to their path and feature configuration.

    Raises
    ------
    TypeError
        If the deserialised configuration is not a dictionary.
    """

    base_dir = Path(dataset_root_dir)
    config_path = base_dir / dataset_filename

    # Refresh the dataset configuration at every execution so new extended
    # ZALP samples are visible to the pipeline.
    save_dataset(eos_path)

    with config_path.open("rb") as f:
        configs = pickle.load(f)

    if not isinstance(configs, dict):
        raise TypeError(f"Expected a dict in {config_path}, got {type(configs).__name__}")

    if verbose:
        for dataset, config in configs.items():
            print(dataset)
            print("path:", config.get("path"))
            print("features:", config.get("features"))

    return configs
 
# ============================================================================
# Training and test dataset preparation
# ============================================================================

def prepare_dataset_data(
    sel,
    inputFiles,
    featureList,
    dataframes_path,
    dataset_path,
    shouldEraseClassifier,
):
    """
    Build or load the ZALP+ dataset used for training and evaluation.

    The ZALP+-specific DataFrame builder converts the extended ROOT schema into
    model-ready event DataFrames. These are then split reproducibly into
    training and test subsets.

    Parameters
    ----------
    sel:
        Signal selection name.

    inputFiles:
        Extended ZALP ROOT files used to construct the dataset.

    featureList:
        Ordered classifier input features.

    dataframes_path:
        Cache location for preprocessed DataFrames.

    dataset_path:
        Cache location for train/test arrays and scaler information.

    shouldEraseClassifier:
        If True, rebuild the DataFrames and prepared dataset.

    Returns
    -------
    dict
        Training arrays, test arrays, event weights, fitted scaler, split
        indices and the concatenated event DataFrame.
    """

    # Convert the extended ZALP ROOT files into event-level DataFrames.
    dfs = compute_dataframe_zalp_plus(
        sel=sel,
        inputFiles=inputFiles,
        feature_list=featureList,
        dataframes_path=dataframes_path,
        shouldErase=shouldEraseClassifier,
    )
    
    # Build the stratified train/test split and fit the feature scaler only on
    # the training subset.
    dataset = prepareDataset(
        dfs=dfs,
        featureList=featureList,
        dataset_path=dataset_path,
        test_size=0.25,
        random_state=21,
        shouldErase=shouldEraseClassifier,
    )

    (X_train, X_test, y_train, y_test, w_train, w_test, scaler, idx_train, idx_test, df_all) = dataset

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "w_train": w_train,
        "w_test": w_test,
        "scaler": scaler,
        "idx_train": idx_train,
        "idx_test": idx_test,
        "df_all": df_all,
    }
    
    
# ============================================================================
# Model training or loading
# ============================================================================

def train_or_load_model(
    sel,
    train_data,
    model_path,
    shouldEraseClassifier,
    save_params,
    std_path,
    mean_path,
    features_path,
    featureList,
    train_with_weight=False,
):
    """
    Train or load the extended ZALP classifier.

    Event weights can optionally be passed to XGBoost during training. The
    fitted scaler parameters and ordered feature list are exported for
    reproducible inference.

    Parameters
    ----------
    sel:
        Signal selection name.

    train_data:
        Dictionary returned by ``prepare_dataset_data``.

    model_path:
        Pickle path used to store or reload the trained classifier.

    shouldEraseClassifier:
        If True, retrain even when a cached model exists.

    save_params:
        Callable used to export preprocessing parameters.

    std_path, mean_path, features_path:
        Output paths for feature standard deviations, means and feature names.

    featureList:
        Ordered classifier input features.

    train_with_weight:
        If True, use nominal event weights during model fitting.

    Returns
    -------
    dict
        Dictionary containing the fitted scaler and classifier.
    """

    # Train or load the classifier using the dedicated weight configuration.
    classifier = train_model(
        sel=sel,
        X_train=train_data["X_train"],
        y_train=train_data["y_train"],
        w_train=train_data["w_train"],
        X_test=train_data["X_test"],
        y_test=train_data["y_test"],
        model_path=model_path,
        shouldErase=shouldEraseClassifier,
        train_with_weight=train_with_weight,
    )

    model_data = {"scaler": train_data["scaler"]}

    model_data["classifier"] = classifier

    # Export the preprocessing parameters needed to reproduce model inputs.
    save_params(std_path, mean_path, features_path, featureList, train_data["scaler"])

    return model_data
    
# ============================================================================
# Classifier evaluation
# ============================================================================

def evaluate_model_data(
    sel,
    train_data,
    model_data,
    pkl_file,
    txt_file,
    shouldEraseEvaluation,
    base_dir_model,
    event_level_path,
):
    """
    Evaluate the classifier using the extended ZALP class configuration.

    The ``zalp_extend`` flag instructs the evaluation code to interpret the
    output classes as signal region and sideband rather than ABCD regions.

    Parameters
    ----------
    sel:
        Signal selection name.

    train_data:
        Dataset dictionary returned by ``prepare_dataset_data``.

    model_data:
        Dictionary containing the trained classifier and fitted scaler.

    pkl_file, txt_file:
        Cache and text-report paths for evaluation results.

    shouldEraseEvaluation:
        If True, recompute the evaluation outputs.

    base_dir_model:
        Directory used for classifier diagnostic outputs.

    event_level_path:
        Output path for event-level predictions and diagnostics.

    Returns
    -------
    Any
        Evaluation result object returned by ``evaluate``.
    """

    results = evaluate(
        pkl_file=pkl_file,
        txt_file=txt_file,
        X_train=train_data["X_train"],
        X_test=train_data["X_test"],
        y_test=train_data["y_test"],
        y_train=train_data["y_train"],
        classifier=model_data["classifier"],
        shouldErase=shouldEraseEvaluation,
        base_dir_model=base_dir_model,
        sel=sel,
        idx_train=train_data["idx_train"],
        idx_test=train_data["idx_test"],
        df_all=train_data["df_all"],
        event_level_path = event_level_path,
        zalp_extend=True,
    )

    return results
    
# ============================================================================
# Yield computation
# ============================================================================

def compute_yields_data(
    sel,
    inputFiles,
    scaler,
    featureList,
    df_yields_path,
    log_df_yields_path,
    shouldEraseYield,
    classifier=None,
    zalp_extend=False,
):
    """
    Compute or load extended ZALP signal-region and sideband yields.

    Parameters
    ----------
    sel:
        Signal selection name.

    inputFiles:
        Extended ZALP ROOT files to evaluate.

    scaler:
        Fitted feature scaler.

    featureList:
        Ordered classifier input features.

    df_yields_path:
        Pickle path used to cache the resulting yield DataFrame.

    log_df_yields_path:
        Text file receiving detailed per-sample yield summaries.

    shouldEraseYield:
        If True, recompute all yields.

    classifier:
        Trained classifier.

    zalp_extend:
        If True, use the extended ZALP SR/SB schema.

    Returns
    -------
    pandas.DataFrame
        One result row per physical mass-lifetime point.
    """

    df_yields = compute_yields(
        sel,
        inputFiles,
        scaler,
        featureList,
        df_yields_path,
        log_df_yields_path,
        classifier,
        shouldErase=shouldEraseYield,
        zalp_extend=zalp_extend,
    )
    
    return df_yields

# ============================================================================
# Main pipeline
# ============================================================================

def main():
    """
    Execute the complete extended ZALP SuMo workflow.
    """

    args = parse_args()

    # ------------------------------------------------------------------
    # Runtime options
    # ------------------------------------------------------------------
    sel = args.sel
    eos_path = args.eos_path

    shouldEraseClassifier = args.erase_classifier
    shouldEraseEvaluation = args.erase_evaluation
    shouldEraseYield = args.erase_yield

    weighted = args.weighted

    # Central configuration object defining paths and analysis constants.
    config = PipelineConfig(
        eos_root=Path(eos_path),
    )

    # ------------------------------------------------------------------
    # Dataset and path configuration
    # ------------------------------------------------------------------
    in_dirs = load_config(
        eos_path=eos_path,
        dataset_root_dir=config.dataset_config_dir,
        dataset_filename=config.dataset_config_filename(),
    )

    path_data = prepare_paths(
        sel=sel,
        in_dirs=in_dirs,
        config=config,
        prepare_all_model=False,
    )

    # ------------------------------------------------------------------
    # ZALP+ train/test dataset
    # ------------------------------------------------------------------
    train_data = prepare_dataset_data(
        sel=sel,
        inputFiles=path_data["inputFiles"],
        featureList=path_data["featureList"],
        dataframes_path=path_data["dataframes_path"],
        dataset_path=path_data["dataset_path"],
        shouldEraseClassifier=shouldEraseClassifier,
        
    )

    # ------------------------------------------------------------------
    # Model training/loading
    # ------------------------------------------------------------------
    model_data = train_or_load_model(
        sel=sel,
        train_data=train_data,
        model_path=path_data["model_path"],
        shouldEraseClassifier=shouldEraseClassifier,
        save_params=save_params,
        std_path=path_data["std_path"],
        mean_path=path_data["mean_path"],
        features_path=path_data["features_path"],
        featureList=path_data["featureList"],
        train_with_weight=weighted,
    )

    # ------------------------------------------------------------------
    # Model evaluation
    # ------------------------------------------------------------------
    _ = evaluate_model_data(
        sel=sel,
        train_data=train_data,
        model_data=model_data,
        pkl_file=path_data["evaluation_pkl_path"],
        txt_file=path_data["evaluation_txt_path"],
        shouldEraseEvaluation=shouldEraseEvaluation,
        base_dir_model=path_data["classifier_base_dir"],
        event_level_path = path_data["event_level_path"],
    )

    # plot_all_diagnostics(
    #     results=results,
    #     base_dir_model=path_data["classifier_base_dir"],
    #     sel=sel,
    #     save_path_advanced_BDT1_diagnostics=path_data["nosel_diagnostics_plot_path"],
    #     save_path_advanced_BDT2_diagnostics=path_data["abcd_diagnostics_plot_path"],
    #     normalize=True,
    # )

    # ------------------------------------------------------------------
    # Extended ZALP yield computation
    # ------------------------------------------------------------------
    df_yields = compute_yields_data(
        sel=sel,
        inputFiles=path_data["inputFiles"],
        scaler=model_data["scaler"],
        featureList=path_data["featureList"],
        df_yields_path=path_data["yields_pkl_path"],
        log_df_yields_path=path_data["yields_txt_path"],
        shouldEraseYield=shouldEraseYield,
        classifier=model_data["classifier"],
        zalp_extend=True,
    )

    # Plot the relative difference between reference and BDT yields for the
    # signal region and sideband.
    plot_relative_error_by_mass(
        df_yields,
        regions=("isSR", "isSB"),
        save_dir=f"{path_data['results_plots_dir']}/relative_error"
    )

    # Plot the absolute reference-versus-BDT efficiency comparison.
    plot_fig_efficiency(
        df_yields=df_yields,
        save_dir=path_data["results_plots_dir"],
        sel=sel,
        regions=("isSR", "isSB"),
        weighted=weighted,
    )
        
    print("Success -> SuMo Pipeline finish")

if __name__ == "__main__":
    main()