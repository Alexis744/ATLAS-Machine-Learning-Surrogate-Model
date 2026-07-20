#!/usr/bin/env python3

"""
Run the complete SuMo training, evaluation, yield and limit pipeline.

The script performs the full reference-ntuple workflow:

1. Load the dataset configuration.
2. Resolve all input and output paths.
3. Build the train/test dataset.
4. Train or load the XGBoost surrogate model.
5. Evaluate the classifier and produce diagnostic plots.
6. Compute reference and BDT signal yields.
7. Convert yields into exclusion limits.
8. Produce the final Ntuple-versus-BDT comparison plots.

Example
-------
python3 SuMo_Pipeline.py \
    --sel ZALP \
    --eos_path /eos/user/a/agredelu/SuMo_OneForAll \
    --prepare_all_model true \
    --erase_classifier false \
    --erase_evaluation false \
    --erase_yield false \
    --erase_limits false \
    --weighted false
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add the repository root to sys.path when the script is launched directly.
# This allows imports such as ``pipeline.*`` and ``config.*`` to work without
# installing the project as a Python package.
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
from pipeline.plotting.plots import plot_fig, plot_fig_by_mass_with_band
from pipeline.utils import str2bool

from tools.mass_ctau import build_ctau_map_by_filename
from tools.computations import compute_dataframe


# ============================================================================
# Command-line arguments
# ============================================================================

def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments controlling the SuMo pipeline.

    Returns
    -------
    argparse.Namespace
        Parsed runtime options.
    """

    parser = argparse.ArgumentParser(description="SuMo Pipeline Runner")  

    parser.add_argument("--sel", type=str, required=True, help="Selection (ex: ZALP, HZZd, ZH, HSS, HChiChi)")
    parser.add_argument("--eos_path", type=str, required=True)
    parser.add_argument("--prepare_all_model", type=str2bool, required=True)
    parser.add_argument("--erase_classifier", type=str2bool, required=True)
    parser.add_argument("--erase_evaluation", type=str2bool, required=True)
    parser.add_argument("--erase_yield", type=str2bool, required=True)
    parser.add_argument("--erase_limits", type=str2bool, required=True)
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
    Load the dataset configuration used by the pipeline.

    If the configuration pickle does not exist, ``save_dataset`` is called to
    create it from the supplied EOS root directory.

    Parameters
    ----------
    eos_path:
        EOS root directory containing the official datasets.

    dataset_root_dir:
        Directory in which the dataset configuration pickle is stored.

    dataset_filename:
        Name of the dataset configuration pickle.

    verbose:
        If True, print the path and feature list of every configured dataset.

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

    # Build the dataset configuration on first use.
    if not config_path.exists():
        print("[INFO] Dataset config not found → creating it")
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
    Build or load the dataset used to train and evaluate the classifier.

    Official ROOT files are first converted into preprocessed DataFrames.
    These DataFrames are then concatenated, split into train/test subsets and
    standardised using the training-derived scaler.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    inputFiles:
        Official ntuple files used to construct the dataset.

    featureList:
        Ordered classifier input features.

    dataframes_path:
        Cache location for the preprocessed DataFrames.

    dataset_path:
        Cache location for the prepared train/test arrays.

    shouldEraseClassifier:
        If True, rebuild both the DataFrames and train/test dataset.

    model_path:
        Retained for compatibility with the wider pipeline interface.

    Returns
    -------
    dict
        Training arrays, test arrays, event weights, fitted scaler, split
        indices and the concatenated event DataFrame.
    """

    # Convert the official ntuples into model-ready event DataFrames.s
    dfs = compute_dataframe(
        sel=sel,
        inputFiles=inputFiles,
        feature_list=featureList,
        dataframes_path=dataframes_path,
        shouldErase=shouldEraseClassifier,
    )
    
    # Build the reproducible, stratified train/test split.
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
):
    """
    Train or load the XGBoost classifier and export preprocessing metadata.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    train_data:
        Dictionary returned by ``prepare_dataset_data``.

    model_path:
        Pickle path used to store or reload the classifier.

    shouldEraseClassifier:
        If True, retrain the classifier even when a cached model exists.

    save_params:
        Callable used to export scaler means, standard deviations and feature
        ordering.

    std_path, mean_path, features_path:
        Output paths for the standalone preprocessing parameters.

    featureList:
        Ordered classifier input features.

    Returns
    -------
    dict
        Dictionary containing the fitted scaler and classifier.
    """

    # Train the classifier or load the cached model.
    classifier = train_model(
        sel=sel,
        X_train=train_data["X_train"],
        y_train=train_data["y_train"],
        w_train=train_data["w_train"],
        X_test=train_data["X_test"],
        y_test=train_data["y_test"],
        model_path=model_path,
        shouldErase=shouldEraseClassifier,
    )

    model_data = {"scaler": train_data["scaler"]}

    model_data["classifier"] = classifier

    # Export preprocessing parameters for standalone or external inference.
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
    Evaluate the trained classifier on the train and test subsets.

    The evaluation function computes global and event-level diagnostics and
    stores them in reusable pickle and text outputs.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    train_data:
        Dataset dictionary returned by ``prepare_dataset_data``.

    model_data:
        Dictionary containing the trained classifier and scaler.

    pkl_file, txt_file:
        Cache and text-report paths for the evaluation results.

    shouldEraseEvaluation:
        If True, recompute the evaluation outputs.

    base_dir_model:
        Directory used by model-level diagnostic plots.

    event_level_path:
        Output path for event-level evaluation information.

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
):
    """
    Compute or load reference and BDT signal yields.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    inputFiles:
        Official ntuple files to evaluate.

    scaler:
        Fitted training scaler.

    featureList:
        Ordered classifier input features.

    df_yields_path:
        Pickle path used to cache the yield DataFrame.

    log_df_yields_path:
        Text log path for detailed per-sample yield summaries.

    shouldEraseYield:
        If True, recompute all yields.

    classifier:
        Trained classifier.

    train_data:
        Reserved compatibility argument retained for existing callers.

    Returns
    -------
    pandas.DataFrame
        One row per processed signal sample.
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
    )
    
    return df_yields
    
    
# ============================================================================
# Limit computation
# ============================================================================

def compute_limits_data(
    sel,
    df_yields,
    df_yields_path,
    limits_pkl,
    limits_txt,
    lumi_pb,
    shouldEraseLimits,
    weighted,
):
    """
    Compute or load exclusion limits from the yield DataFrame.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    df_yields:
        DataFrame containing reference and BDT yields.

    df_yields_path:
        Path of the cached yield DataFrame.

    limits_pkl, limits_txt:
        Cache and text-report paths for the limit results.

    lumi_pb:
        Integrated luminosity in inverse picobarns.

    shouldEraseLimits:
        If True, recompute the limits.

    weighted:
        If True, use weighted yields in the limit calculation.

    Returns
    -------
    pandas.DataFrame
        Limit results for all available mass and lifetime points.
    """

    df_limits = compute_limits(
        sel,
        df_yields,
        df_yields_path,
        limits_pkl,
        limits_txt,
        lumi_pb,
        should_erase=shouldEraseLimits,
        weighted=weighted,
    )
    return df_limits
    
# ============================================================================
# Final comparison plots
# ============================================================================

def make_final_plots(
    sel,
    base_dir,
    df_limits,
    inputFiles,
    weighted,
):
    """
    Plot reference ntuple limits against BDT surrogate-model limits.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    base_dir:
        Directory in which final plots are saved.

    df_limits:
        DataFrame containing reference and BDT limits.

    inputFiles:
        Official ntuple files used to reconstruct the filename-to-lifetime map.

    weighted:
        Whether the plotted limits were computed from weighted yields.
    """

    # Associate each sample filename with its proper decay length.
    ctau_map = build_ctau_map_by_filename(inputFiles)

    # Group the reference and BDT limit points by mass.
    by_mass_real, by_mass_bdt = build_points_real_and_bdt(sel, ctau_map, df_limits)

    # Draw the direct ntuple vs BDT comparison.
    plot_fig(
        sel,
        base_dir,
        by_mass_real,
        by_mass_bdt,
        label_real_tf="Ntuple",
        label_bdt_tf="BDT",
        mode_name_ntuple="Ntuple",
        mode_name_bdt="BDT",
        weighted=weighted,
    )

# ============================================================================
# Main pipeline
# ============================================================================

def main():
    """
    Execute the complete SuMo reference-ntuple pipeline.
    """

    args = parse_args()

    # ------------------------------------------------------------------
    # Runtime options
    # ------------------------------------------------------------------
    sel = args.sel
    eos_path = args.eos_path
    prepare_all_model = args.prepare_all_model

    shouldEraseClassifier = args.erase_classifier
    shouldEraseEvaluation = args.erase_evaluation
    shouldEraseYield = args.erase_yield
    shouldEraseLimits = args.erase_limits

    weighted = args.weighted

    # Central configuration object defining luminosity and output structure.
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
        prepare_all_model=prepare_all_model,
    )

    # ------------------------------------------------------------------
    # Train/test dataset preparation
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
    )

    # ------------------------------------------------------------------
    # Model evaluation
    # ------------------------------------------------------------------
    results = evaluate_model_data(
        sel=sel,
        train_data=train_data,
        model_data=model_data,
        pkl_file=path_data["evaluation_pkl_path"],
        txt_file=path_data["evaluation_txt_path"],
        shouldEraseEvaluation=shouldEraseEvaluation,
        base_dir_model=path_data["classifier_base_dir"],
        event_level_path = path_data["event_level_path"],
    )

    # Produce confusion matrices and other classifier diagnostics.
    plot_all_diagnostics(
        results=results,
        base_dir_model=path_data["classifier_base_dir"],
        sel=sel,
        save_path_advanced_BDT1_diagnostics=path_data["nosel_diagnostics_plot_path"],
        save_path_advanced_BDT2_diagnostics=path_data["abcd_diagnostics_plot_path"],
        normalize=True,
    )

    # ------------------------------------------------------------------
    # Select benchmark-specific input files
    # ------------------------------------------------------------------
    print("\n[DEBUG INPUT FILES BEFORE FILTER]")
    print("sel =", sel)
    print("n path_data inputFiles =", len(path_data["inputFiles"]))

    for f in path_data["inputFiles"]:
        name = Path(f).name
        if "chi" in name.lower() or "hchichi" in name.lower() or "mchi" in name.lower():
            print("[candidate HChiChi]", name)

    # Keep only the files associated with the requested benchmark.
    inputFiles = [name for name in path_data["inputFiles"] if sel in str(name)]

    print("\n[DEBUG INPUT FILES AFTER FILTER]")
    print("n selected inputFiles =", len(inputFiles))
    for f in inputFiles:
        print("[selected]", Path(f).name)

    # ------------------------------------------------------------------
    # Yield computation
    # ------------------------------------------------------------------
    df_yields = compute_yields_data(
        sel=sel,
        inputFiles=inputFiles,
        scaler=model_data["scaler"],
        featureList=path_data["featureList"],
        df_yields_path=path_data["yields_pkl_path"],
        log_df_yields_path=path_data["yields_txt_path"],
        shouldEraseYield=shouldEraseYield,
        classifier=model_data["classifier"],
    )

    # Plot the relative BDT/reference yield difference for every ABCD region.
    plot_relative_error_by_mass(
        df_yields,
        regions=("A1", "B1", "C1", "D1", "A2", "B2", "C2", "D2"),
        save_dir=f"{path_data['results_plots_dir']}/relative_error"
    )

    # ------------------------------------------------------------------
    # Limit computation
    # ------------------------------------------------------------------
    df_limits = compute_limits_data(
        sel=sel,
        df_yields=df_yields,
        df_yields_path=path_data["yields_pkl_path"],
        limits_pkl=path_data["limits_pkl_path"],
        limits_txt=path_data["limits_txt_path"],
        lumi_pb=config.lumi_pb,
        shouldEraseLimits=shouldEraseLimits,
        weighted=weighted,
    )

    # ------------------------------------------------------------------
    # Final Ntuple-versus-BDT comparison
    # ------------------------------------------------------------------
    make_final_plots(
        sel=sel,
        base_dir=path_data["results_plots_dir"],
        df_limits=df_limits,
        inputFiles=inputFiles,
        weighted=weighted,
    )
    
    print("Success -> SuMo Pipeline finish")

if __name__ == "__main__":
    main()