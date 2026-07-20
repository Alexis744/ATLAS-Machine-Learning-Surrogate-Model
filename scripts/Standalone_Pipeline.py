#!/usr/bin/env python3

"""
Run the complete standalone SuMo validation pipeline.

This script compares the limits obtained from standalone generated samples
with the reference limits derived from the official MSVertex ntuples.

The pipeline performs the following operations:

1. Load the dataset configuration and resolve all input/output paths.
2. Parse standalone generator files into an event-level DataFrame.
3. Prepare the training and test datasets from the official ntuples.
4. Train or load the XGBoost surrogate model.
5. Evaluate the model on standalone samples and compute signal yields.
6. Convert the standalone yields into exclusion limits.
7. Compare standalone and reference limits in the final plots.

Example
-------
python3 Standalone_Pipeline.py \
    --sel ZALP \
    --eos_path /eos/user/a/agredelu/SuMo_OneForAll \
    --prepare_all_model true \
    --generator pythia \
    --verbose true \
    --erase_parsing false \
    --erase_classifier false \
    --erase_yield false \
    --erase_limits false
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
from pathlib import Path

from config.dataset import save_dataset
from config.default import PipelineConfig

from pipeline.paths import prepare_paths
from pipeline.training import prepareDataset, train_model, save_params
from pipeline.yields import compute_yields
from pipeline.limits import compute_limits, load_limits
from pipeline.utils import build_groups_from_standalone_df
from pipeline.plotting.plots import plot_fig_by_mass_with_band
from pipeline.utils import str2bool, build_points_real_and_bdt_with_bands
from pipeline.standalone import build_inputfiles, build_dataframe

from tools.mass_ctau import build_ctau_map_by_filename, extract_mass_key, compute_mean_ctau
from tools.computations import compute_dataframe

# ============================================================================
# Command-line arguments
# ============================================================================
        
def parse_args():
    """
    Parse command-line options controlling the standalone pipeline.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Standalone Pipeline Runner")

    parser.add_argument("--sel", type=str, required=True, help="Selection (ex: ZALP, HZZd, ZH, HSS, HChiChi)")
    parser.add_argument("--eos_path", type=str, required=True)
    parser.add_argument("--prepare_all_model", type=str2bool, required=True)
    parser.add_argument("--generator", type=str, required=True)
    parser.add_argument("--verbose", type=str2bool, required=True)
    parser.add_argument("--erase_parsing", type=str2bool, required=True)
    parser.add_argument("--erase_classifier", type=str2bool, required=True)
    parser.add_argument("--erase_yield", type=str2bool, required=True)
    parser.add_argument("--erase_limits", type=str2bool, required=True)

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
    Load the dataset configuration used by the SuMo pipeline.

    If the configuration pickle does not yet exist, ``save_dataset`` is called
    to create it from the supplied EOS root directory.

    Parameters
    ----------
    eos_path:
        EOS root directory containing the official datasets.

    dataset_root_dir:
        Directory in which the dataset configuration pickle is stored.

    dataset_filename:
        Name of the configuration pickle.

    verbose:
        If True, print each dataset path and its selected feature list.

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

    # Build the configuration file on first use.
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
# Standalone kinematic parsing
# ============================================================================

def parse_kinematics(
    sel,
    standalone_dir,
    input_files,
    save_path_pythia,
    save_path_mg,
    ctau_min,
    ctau_max,
    nb_ctau,
    should_erase_parsing,
    generator="pythia",
    verbose=False,
):
    """
    Parse standalone generator files and construct their event DataFrame.

    A reference lifetime map is also built from the official ntuple files.
    This map associates each mass point with the mean proper decay lengths
    available in the official sample set.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    standalone_dir:
        Directory containing standalone generator files.

    input_files:
        Official ntuple files used to construct the reference lifetime map.

    save_path_pythia, save_path_mg:
        Cache paths used by the standalone parsing utilities.

    ctau_min, ctau_max:
        Minimum and maximum generated proper decay lengths.

    nb_ctau:
        Number of lifetime points generated or parsed.

    should_erase_parsing:
        If True, rebuild the parsed standalone DataFrame.

    generator:
        Event generator to process.

    verbose:
        Enable detailed parsing output.

    Returns
    -------
    tuple
        ``(df_all_pythia, filtered_input_files, ctau_map,
        inputfiles_standalone)``.
    """

    # Retrieve the standalone files associated with the selected benchmark.
    inputfiles_standalone = build_inputfiles(sel, OutDir=str(standalone_dir))

    # Build a map: mass -> available cτ values mapping from the reference ntuples.
    ctau_map = {}
    filtered_input_files = [name for name in input_files if sel in name]

    for fb in filtered_input_files:
        mass = extract_mass_key(fb, sel)
        ctau = compute_mean_ctau(fb)

        if mass not in ctau_map:
            ctau_map[mass] = []

        ctau_map[mass].append(ctau)

    # Parse or reload all standalone events for the requested generator.
    df_all_pythia = build_dataframe(
        sel=sel,
        save_path_pythia=save_path_pythia,
        save_path_mg=save_path_mg,
        inputfiles=inputfiles_standalone,
        ctau_min=ctau_min,
        ctau_max=ctau_max,
        nb_ctau=nb_ctau,
        generator=generator,
        shoulderase=should_erase_parsing,
        verbose=verbose,
    )

    return df_all_pythia, filtered_input_files, ctau_map, inputfiles_standalone
    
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
    Build or load the official ntuple dataset used to train the classifier.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    inputFiles:
        Official ntuple files used for training.

    featureList:
        Ordered classifier input features.

    dataframes_path:
        Cache location for the preprocessed input DataFrames.

    dataset_path:
        Cache location for the train/test arrays.

    shouldEraseClassifier:
        If True, regenerate the DataFrames and train/test split.

    Returns
    -------
    dict
        Training arrays, test arrays, event weights, fitted scaler, split
        indices and the concatenated event DataFrame.
    """

    # Convert the official ROOT files into dataframes.
    dfs = compute_dataframe(
        sel=sel,
        inputFiles=inputFiles,
        feature_list=featureList,
        dataframes_path=dataframes_path,
        shouldErase=shouldEraseClassifier,
    )
    
    # Build the reproducible stratified train/test split.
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
    Train or load the XGBoost classifier and export its preprocessing metadata.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    train_data:
        Dictionary returned by ``prepare_dataset_data``.

    model_path:
        Pickle path used to store or reload the trained classifier.

    shouldEraseClassifier:
        If True, retrain the model even when a cached classifier exists.

    save_params:
        Callable used to export scaler means, standard deviations and feature
        ordering. The name is retained from the original pipeline interface.

    std_path, mean_path, features_path:
        Output paths for standalone preprocessing parameters.

    featureList:
        Ordered classifier input features.

    Returns
    -------
    dict
        Dictionary containing the fitted scaler and classifier.
    """

    # Train the model or reload the cached classifier.
    model_outputs = train_model(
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

    classifier = model_outputs
    model_data["classifier"] = classifier

    # Export the preprocessing parameters required to evaluate standalone
    # samples independently of the training dataframe.
    save_params(std_path, mean_path, features_path, featureList, train_data["scaler"])

    return model_data

# ============================================================================
# Standalone yield computation
# ============================================================================

def compute_standalone_yields(
    df_all_pythia,
    sel,
    input_files,
    scaler,
    feature_list,
    df_res_file_pythia,
    txt_log_path_pythia,
    should_erase_yield,
    classifier=None,
):
    """
    Evaluate the classifier on standalone Pythia8 samples.

    The standalone DataFrame is grouped into individual physical samples. A
    reference lifetime map is then reconstructed from the official ntuple
    files and passed to ``compute_yields`` for debug matching.

    Parameters
    ----------
    df_all_pythia:
        Event-level standalone Pythia8 DataFrame.

    sel:
        Signal benchmark name.

    input_files:
        Reference ntuple files associated with the benchmark.

    scaler:
        Fitted training scaler.

    feature_list:
        Ordered classifier input features.

    df_res_file_pythia:
        Pickle path used to cache standalone Pythia8 yields.

    txt_log_path_pythia:
        Text log path for the Pythia8 yield calculation.

    df_res_file_mg, txt_log_path_mg:
        Reserved paths for the currently disabled MadGraph branch.

    should_erase_yield:
        If True, recompute standalone yields.

    classifier:
        Trained classifier.

    Returns
    -------
    tuple
        ``(df_res_pythia, ctau_map)``.
    """

    # Split the complete standalone DataFrame into physical signal samples.
    pythia_group = build_groups_from_standalone_df(df_all_pythia)

    ctau_map = {}

    # Associate each grouped standalone sample with the lifetime of the
    # corresponding official ntuple point. The zip assumes both collections
    # follow the same sample ordering.
    for (col, _df), fp in zip(pythia_group, input_files):
        fname = Path(fp).name

        m_llp = col["m_llp"]

        ctau = compute_mean_ctau(fp)
        mass = extract_mass_key(fname, sel)

        if mass not in ctau_map:
            ctau_map[mass] = []

        ctau_map[mass].append(ctau)

    # Evaluate the standalone DataFrame. In standalone mode, compute_yields
    # performs its own grouping before processing every sample.
    df_res_pythia = compute_yields(
        sel,
        df_all_pythia,
        scaler,
        feature_list,
        str(df_res_file_pythia),
        str(txt_log_path_pythia),
        classifier,
        shouldErase=should_erase_yield,
        standalone=True,
        ctau_map=ctau_map,
    )

    return df_res_pythia, ctau_map

# ============================================================================
# Generic limit computation
# ============================================================================

# def compute_limits_data(
#     sel,
#     df_yields,
#     df_yields_path,
#     limits_pkl,
#     limits_txt,
#     lumi_pb,
#     shouldEraseLimits,
#     weighted,
# ):
#     """
#     Compute exclusion limits from a yield DataFrame.

#     This is a lightweight wrapper retained for callers that need the generic
#     non-standalone limit interface.
#     """

#     df_limits = compute_limits(
#         sel,
#         df_yields,
#         df_yields_path,
#         limits_pkl,
#         limits_txt,
#         lumi_pb,
#         should_erase=shouldEraseLimits,
#         weighted=weighted,
#     )
#     return df_limits

# ============================================================================
# Standalone limit computation
# ============================================================================

def compute_limits_standalone(
    sel,
    lumi_pb,
    df_res_pythia,
    limits_pkl_pythia,
    limits_txt_pythia,
    should_erase_limits,
    load_limits_pkl,
    df_res_file_pythia,
):
    """
    Compute standalone Pythia8 limits and load the reference ntuple limits.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    lumi_pb:
        Integrated luminosity in inverse picobarns.

    df_res_pythia:
        Standalone Pythia8 yield DataFrame.

    limits_pkl_pythia, limits_txt_pythia:
        Cache and text-output paths for Pythia8 limits.

    should_erase_limits:
        If True, recompute Pythia8 limits.

    load_limits_pkl:
        Pickle containing the reference SuMo limits.

    df_res_file_pythia:
        Path of the standalone Pythia8 yield cache.


    Returns
    -------
    tuple
        ``(df_limits_standalone_pythia, df_limits_reference)``.
    """

    # Compute limits from the unweighted standalone event yields.
    df_limits_standalone_pythia = compute_limits(
        sel,
        df_res_pythia,
        str(df_res_file_pythia),
        str(limits_pkl_pythia),
        str(limits_txt_pythia),
        lumi_pb,
        should_erase=should_erase_limits,
        weighted=False,
        standalone=True,
    )
    
    # Load the official/reference SuMo limits used for comparison.
    df_limits = load_limits(str(load_limits_pkl))

    return df_limits_standalone_pythia, df_limits

# ============================================================================
# Final comparison plots
# ============================================================================

def make_final_plots(
    sel,
    base_dir,
    df_limits_standalone_pythia,
    df_limits,
    inputFiles,
    df_all_pythia,
):
    """
    Plot standalone BDT limits against the reference ntuple limits.

    The plotting utility groups points by mass and draws the observed and
    expected limit curves, including their uncertainty bands.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    base_dir:
        Directory in which plots are saved.

    df_limits_standalone_pythia:
        Limits computed from standalone Pythia8 samples.

    df_limits:
        Reference limits loaded from the official SuMo calculation.

    inputFiles:
        Official ntuple files used to build the filename-to-lifetime map.

    df_all_pythia:
        Standalone event DataFrame passed to the plotting diagnostics.
    """

    # Map each official filename to its corresponding proper decay length.
    ctau_map = build_ctau_map_by_filename(inputFiles)

    # Standalone points provide only BDT limits.
    _, by_mass_bdt_pythia = build_points_real_and_bdt_with_bands(
        sel,
        ctau_map,
        df_limits_standalone_pythia,
        standalone=True,
    )

    # Extract the reference ntuple limits used as the comparison curves.
    by_mass_real, _ = build_points_real_and_bdt_with_bands(
        sel,
        ctau_map,
        df_limits,
        standalone=True,
        ntuple=True,
    )

    plot_fig_by_mass_with_band(
        sel,
        str(base_dir),
        data_real_tf=by_mass_real,
        data_bdt_tf=by_mass_bdt_pythia,
        label_bdt_tf="BDT Pythia8",
        label_real_tf="Ntuple",
        standalone=True,
        df_all_pythia=df_all_pythia,
    )

# ============================================================================
# Main pipeline
# ============================================================================

def main():
    """
    Execute the complete standalone validation workflow.
    """

    args = parse_args()

    # ------------------------------------------------------------------
    # Runtime options
    # ------------------------------------------------------------------
    sel = args.sel
    eos_path = args.eos_path
    prepare_all_model = args.prepare_all_model

    generator = args.generator
    verbose = args.verbose
    
    should_erase_parsing = args.erase_parsing
    should_erase_classifier = args.erase_classifier
    should_erase_yield = args.erase_yield
    should_erase_limits = args.erase_limits

    # Central configuration object defining luminosity, cτ range and the
    # repository output structure.
    config = PipelineConfig(
        eos_root=Path(eos_path),
    )

    ctau_min = config.ctau_min
    ctau_max = config.ctau_max
    nb_ctau = config.nb_ctau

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
    # Standalone sample parsing
    # ------------------------------------------------------------------
    df_all_pythia, filtered_input_files, _, _ = parse_kinematics(
        sel=sel,
        standalone_dir=Path(config.standalone_root) / f"{sel}",
        input_files=path_data["inputFiles"],
        save_path_pythia=path_data["save_path_pythia"],
        save_path_mg=path_data["save_path_mg"],
        ctau_min=ctau_min,
        ctau_max=ctau_max,
        nb_ctau=nb_ctau,
        should_erase_parsing=should_erase_parsing,
        generator=generator,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # Official ntuple training dataset
    # ------------------------------------------------------------------
    train_data = prepare_dataset_data(
        sel=sel,
        inputFiles=filtered_input_files,
        featureList=path_data["featureList"],
        dataframes_path=path_data["dataframes_path"],
        dataset_path=path_data["dataset_path"],
        shouldEraseClassifier=should_erase_classifier,
    )

    # ------------------------------------------------------------------
    # Model training/loading and preprocessing export
    # ------------------------------------------------------------------
    model_data = train_or_load_model(
        sel=sel,
        train_data=train_data,
        model_path=path_data["model_path"],
        shouldEraseClassifier=should_erase_classifier,
        save_params=save_params,
        std_path=path_data["std_path"],
        mean_path=path_data["mean_path"],
        features_path=path_data["features_path"],
        featureList=path_data["featureList"],
    )

    # ------------------------------------------------------------------
    # Standalone classifier yields
    # ------------------------------------------------------------------
    df_res_pythia, _ = compute_standalone_yields(
        df_all_pythia=df_all_pythia,
        sel=sel,
        input_files=filtered_input_files,
        scaler=model_data["scaler"],
        feature_list=path_data["featureList"],
        df_res_file_pythia=path_data["df_res_file_pythia"],
        txt_log_path_pythia=path_data["txt_log_path_pythia"],
        should_erase_yield=should_erase_yield,
        classifier=model_data["classifier"],
    )

    # Reference limits must already have been computed by the main SuMo
    # pipeline before the standalone comparison can be produced.
    if not path_data["limits_pkl_path"].exists():
        file = path_data["limits_pkl_path"]
        raise FileNotFoundError(f"Reference SuMo limits not found: {file}")

    # ------------------------------------------------------------------
    # Standalone and reference limits
    # ------------------------------------------------------------------
    df_limits_standalone_pythia, df_limits = compute_limits_standalone(
        sel=sel,
        lumi_pb=config.lumi_pb,
        df_res_pythia=df_res_pythia,
        limits_pkl_pythia=path_data["limits_pkl_pythia"],
        limits_txt_pythia=path_data["limits_txt_pythia"],
        should_erase_limits=should_erase_limits,
        load_limits_pkl=path_data["limits_pkl_path"],
        df_res_file_pythia=path_data["df_res_file_pythia"],
    )

    # ------------------------------------------------------------------
    # Final comparison plots
    # ------------------------------------------------------------------
    make_final_plots(
        sel=sel,
        base_dir=path_data["results_standalone_dir"],
        df_limits_standalone_pythia=df_limits_standalone_pythia,
        df_limits=df_limits,
        inputFiles=filtered_input_files,
        df_all_pythia=df_all_pythia,
    )

    print("Success -> Standalone Pipeline finish")

if __name__ == "__main__":
    main()