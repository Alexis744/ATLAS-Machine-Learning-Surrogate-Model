#!/usr/bin/env python3

"""
###################################
#           RUN EXAMPLE
###################################

python3 SuMo_applicability_boundaries.py \
--sel ZALP \
--eos_path /eos/user/a/agredelu/SuMo_OneForAll \
--prepare_all_model true \
--lz1_min 0.44 \
--lz1_max 138 \
--lz2_min 0.46 \
--lz2_max 140 \
--lxy1_min 0.71 \
--lxy1_max 180 \
--lxy2_min 0.65 \
--lxy2_max 100

###################################
#           RUN EXAMPLE
###################################
"""

from __future__ import annotations

import sys
import pickle
import argparse
import os
from pathlib import Path
from typing import Union, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
import uproot

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.dataset import save_dataset
from config.default import PipelineConfig

from pipeline.preprocessing import preprocess_df
from pipeline.paths import prepare_paths
from pipeline.utils import str2bool

from tools.mass_ctau import extract_mass_key, extract_llp_mass
from tools.detector_masks import build_detector_masks_one_particle

CLASS_ID_TO_NAME = {
    0: "NoSel",
    1: "A",
    2: "B",
    3: "C",
    4: "D",
}

###################################
#             PARSER
###################################

def parse_features(value):
    return [x.strip() for x in value.split(",") if x.strip()]

def parse_args():
    parser = argparse.ArgumentParser(description="SuMo Applicability Runner")

    parser.add_argument("--sel", type=str, required=True, help="Selection (ex: ZALP, HZZd, ZH, HSS, HChiChi)")
    parser.add_argument("--eos_path", type=str, required=True)
    parser.add_argument("--prepare_all_model", type=str2bool, required=True)
    
    # Manual validity-boundary parameters used by apply_validity_boundary_mask().
    parser.add_argument("--lz1_min", type=float, required=True)
    parser.add_argument("--lz1_max", type=float, required=True)
    parser.add_argument("--lz2_min", type=float, required=True)
    parser.add_argument("--lz2_max", type=float, required=True)
    parser.add_argument("--lxy1_min", type=float, required=True)
    parser.add_argument("--lxy1_max", type=float, required=True)
    parser.add_argument("--lxy2_min", type=float, required=True)
    parser.add_argument("--lxy2_max", type=float, required=True)

    return parser.parse_args()

###################################
#       PREPARE DATASET
###################################

def load_config(
    eos_path: str | Path,
    dataset_root_dir: str | Path,
    dataset_filename: str = "dataset_root_file.pkl",
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Load the dataset configuration used by the SuMo pipeline.

    The dataset configuration is stored as a pickle file containing one entry
    per benchmark. Each entry usually contains:
      - the ROOT file path pattern,
      - the list of input features used by the classifier.

    If the configuration file does not exist, it is automatically created by
    calling save_dataset(eos_path).

    Parameters
    ----------
    eos_path : str or Path
        Root EOS directory used by save_dataset() to build the dataset
        configuration file.

    dataset_root_dir : str or Path
        Directory where the dataset configuration pickle file is expected.

    dataset_filename : str, default="dataset_root_file.pkl"
        Name of the dataset configuration pickle file.

    verbose : bool, default=True
        If True, print the loaded dataset names, input paths and feature lists.

    Returns
    -------
    dict[str, Any]
        Dataset configuration dictionary.
    """

    # Convert the dataset configuration directory to a Path object.
    base_dir = Path(dataset_root_dir)

    # Full path to the dataset configuration pickle file.
    config_path = base_dir / dataset_filename

    # If the dataset configuration does not exist yet, create it.
    # This allows the pipeline to initialize itself automatically.
    if not config_path.exists():
        print("[INFO] Dataset config not found → creating it")
        save_dataset(eos_path)

    # Load the dataset configuration from pickle.
    with config_path.open("rb") as f:
        configs = pickle.load(f)

    # Safety check: the loaded object must be a dictionary.
    if not isinstance(configs, dict):
        raise TypeError(f"Expected a dict in {config_path}, got {type(configs).__name__}")

    # Optional printout for debugging
    if verbose:
        for dataset, config in configs.items():
            print(dataset)
            print("path:", config.get("path"))
            print("features:", config.get("features"))

    return configs


def safe_float_label(x, ndigits=3):
    """
    Convert a value into a safe label.

    This helper is mainly used to build output filenames or directory names
    from mass or lifetime values.

    Conversion rules:
      - tuples are converted to strings, then "." is replaced by "p"
        and "-" by "m",
      - strings are returned unchanged,
      - numeric values are formatted with a fixed number of decimal digits,
        then made filename-safe.

    Examples
    --------
    1.0      -> "1p000"
    -0.5     -> "m0p500"
    (125, 5) -> "(125, 5)"
    """

    # Tuple values are typically used for two-mass benchmark points,
    # for example (m_mediator, m_llp).
    if isinstance(x, tuple):
        return str(x).replace(".", "p").replace("-", "m")

    # Strings are assumed to already be valid labels, such as "ALL".
    elif isinstance(x, str):
        return x

    # Numeric values are formatted with a fixed precision and sanitized
    # for safe use in filenames.
    else:
        return f"{float(x):.{ndigits}f}".replace(".", "p").replace("-", "m")

def load_ntuple_dataframe(ntuple_file, features, tree_name=None):
    """
    Load selected branches from a ROOT ntuple into a pandas DataFrame.

    The function:
      - opens the ROOT file with uproot,
      - automatically finds the first TTree if tree_name is not provided,
      - loads both requested features and preprocessing-required features,
      - handles Z/W naming differences for Z_pt and Z_eta,
      - applies the standard SuMo preprocessing.

    Parameters
    ----------
    ntuple_file : str or Path
        Path to the ROOT ntuple file.

    features : list[str] or tuple[str, ...]
        Features requested by the caller for plotting or analysis.

    tree_name : str, optional
        Name of the TTree to read.
        If None, the first TTree found in the ROOT file is used.

    Returns
    -------
    pandas.DataFrame
        Preprocessed dataframe containing the available requested branches.
        Returns an empty dataframe if no required branch is found.
    """

    ntuple_file = str(ntuple_file)

    # Open the ROOT file.
    with uproot.open(ntuple_file) as f:

        # If no tree name is provided, automatically select the first TTree.
        if tree_name is None:
            keys = [k for k in f.keys() if isinstance(f[k], uproot.behaviors.TTree.TTree)]
            if len(keys) == 0:
                raise ValueError(f"No TTree found in {ntuple_file}")
            tree_name = keys[0]

        # Access the selected TTree.
        tree = f[tree_name]

        # Store the available branch names for quick lookup.
        tree_keys = set(tree.keys())

        # Extra branches needed by preprocess_df().
        preprocess_features = [
            "llp1_pT", "llp1_Lz", "llp1_Lxy", "llp1_eta",
            "llp2_pT", "llp2_Lz", "llp2_Lxy", "llp2_eta",
            "llp1_child_pdgId", "llp2_child_pdgId",
            "Z_pt", "Z_eta",
        ]

        # Features explicitly requested by the caller.
        requested_features = list(features)

        # Load both requested features and preprocessing-required features.
        # set(...) avoids duplicate branch names.
        all_needed = list(set(requested_features + preprocess_features))

        available_features = []
        rename_map = {}

        # Keep only branches that actually exist in the TTree.
        #
        # Some samples may use W_pt/W_eta instead of Z_pt/Z_eta.
        # In that case, the W branches are loaded and later renamed to the
        # expected Z-like convention.
        for feature in all_needed:
            if feature in tree_keys:
                available_features.append(feature)

            elif feature == "Z_pt" and "W_pt" in tree_keys:
                available_features.append("W_pt")
                rename_map["W_pt"] = "Z_pt"

            elif feature == "Z_eta" and "W_eta" in tree_keys:
                available_features.append("W_eta")
                rename_map["W_eta"] = "Z_eta"

        # If no requested or preprocessing branch is available, return an
        # empty dataframe instead of crashing.
        if len(available_features) == 0:
            print(f"[WARN] No requested/preprocess feature found in {ntuple_file}")
            return pd.DataFrame()

        # Debug print: shows which ROOT branches will actually be loaded.
        print(available_features)

        # Read selected branches into a pandas dataframe.
        df = tree.arrays(available_features, library="pd")

        # Rename W_pt/W_eta to Z_pt/Z_eta when needed.
        # This is required because preprocess_df() expects Z_pt and Z_eta.
        if rename_map:
            df = df.rename(columns=rename_map)

        # Extract the LLP mass from the file name.
        mS = extract_llp_mass(ntuple_file)

        # Apply standard SuMo preprocessing.
        df = preprocess_df(df, ntuple_file, mS, eta_neg=True)

    return df

def channel_from_name(sample_label: str):
    """
    Infer the HChiChi decay channel from a sample name or file path.

    The function searches for channel-specific substrings in the input label
    and maps them to the channel names used in the standalone/application
    dataframes.

    Parameters
    ----------
    sample_label : str
        Sample name, file name, or full file path.

    Returns
    -------
    str or None
        Inferred channel name:
          - "tautaunu" for tau / ttnu samples,
          - "bb" for bb / bbnu samples,
          - "cbs" for cbs samples,
          - None if no known channel is found.
    """

    # If the input is not a string, no channel can be inferred safely.
    if not isinstance(sample_label, str):
        return None

    label = sample_label.lower()

    # Tau-channel
    if "tau" in label or "ttnu" in label:
        return "tautaunu"
    
    # Bottom-quark channel
    elif "bb" in label or "bbnu" in label:
        return "bb"

    # cbs channel
    elif "cbs" in label:
        return "cbs"

    return None

def plot_validity_fraction_heatmap(
    ax,
    df,
    mask,
    x_col,
    y_col,
    target_value,
    x_abs=False,
    y_abs=False,
    bins=40,
    cmap="viridis",
):
    """
    Plot a 2D heatmap of the fraction of events matching a given validity state.

    For each 2D bin in the (x_col, y_col) plane, the function computes:

        fraction = N(events with isValid == target_value) / N(total events)

    This is useful to visualize where valid, medium, or invalid points dominate
    in the LLP kinematic space.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis on which the heatmap is drawn.

    df : pandas.DataFrame
        Input dataframe containing x_col, y_col and "isValid".

    mask : array-like of bool
        Boolean mask selecting the subset of events to plot.

    x_col : str
        Name of the dataframe column used for the x-axis.

    y_col : str
        Name of the dataframe column used for the y-axis.

    target_value : float
        Validity value to count in each bin.
        Typical values:
            1.0 -> valid
            0.5 -> medium
            0.0 -> invalid

    x_abs : bool, default=False
        If True, use abs(x_col).

    y_abs : bool, default=False
        If True, use abs(y_col).

    bins : int, default=40
        Number of logarithmic bins per axis.

    cmap : str, default="viridis"
        Matplotlib colormap used for the heatmap.

    Returns
    -------
    tuple
        im : matplotlib QuadMesh or None
            Heatmap object returned by ax.pcolormesh().
            None is returned if there is no valid data to plot.

        n_events : int
            Number of events entering the 2D histogram.
    """

    # ------------------------------------------------------------------
    # Select only the requested subset and the columns needed for the plot.
    # ------------------------------------------------------------------
    sub = df.loc[mask, [x_col, y_col, "isValid"]].copy()

    # Nothing to plot if the selected subset is empty
    if sub.empty:
        ax.text(0.5, 0.5, "No events", transform=ax.transAxes,
                ha="center", va="center")
        return None, 0

    # Extract x, y and validity arrays.
    x = sub[x_col].abs().to_numpy(dtype=float) if x_abs else sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].abs().to_numpy(dtype=float) if y_abs else sub[y_col].to_numpy(dtype=float)
    
    valid_state = sub["isValid"].to_numpy(dtype=float)

    # Keep only finite and strictly positive values.
    # Strict positivity is required because the axes and bins are logarithmic.
    good = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)

    x = x[good]
    y = y[good]
    valid_state = valid_state[good]

    # Nothing to plot if all events were removed by the finite/positive mask.
    if len(x) == 0:
        ax.text(0.5, 0.5, "No positive events", transform=ax.transAxes,
                ha="center", va="center")
        return None, 0

    # Build logarithmic binning.
    x_edges = make_safe_log_edges(x, bins)
    y_edges = make_safe_log_edges(y, bins)

    # Count all events in each 2D bin.
    total_counts, _, _ = np.histogram2d(
        x,
        y,
        bins=[x_edges, y_edges],
    )

    # Count only events matching the requested validity state.
    target_mask = valid_state == target_value

    target_counts, _, _ = np.histogram2d(
        x[target_mask],
        y[target_mask],
        bins=[x_edges, y_edges],
    )

    # Compute the target fraction per bin.
    # Empty bins are kept as NaN so they appear blank in the heatmap.
    fraction = np.full_like(total_counts, np.nan, dtype=float)

    non_empty = total_counts > 0
    fraction[non_empty] = target_counts[non_empty] / total_counts[non_empty]

    # ------------------------------------------------------------------
    # Draw the heatmap.
    #
    # histogram2d returns an array indexed as [x_bin, y_bin], while
    # pcolormesh expects the plotted matrix as [y_bin, x_bin].
    # This is why fraction.T is used.
    # ------------------------------------------------------------------
    im = ax.pcolormesh(
        x_edges,
        y_edges,
        fraction.T,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        shading="auto",
    )

    return im, int(total_counts.sum())

def make_safe_log_edges(values, bins):
    """
    Build logarithmic bin edges, even when all values are identical.
    """

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]

    vmin = values.min()
    vmax = values.max()

    if vmin == vmax:
        vmin *= 0.8
        vmax *= 1.2

    return np.logspace(np.log10(vmin), np.log10(vmax), bins + 1)

#########################################################
# Break function
#########################################################
def plot_standalone_split_lz_lxy_by_validity(
    sel,
    target_mass,
    target_ctau,
    df_standalone,
    output_dir,
    eta_cut=1.3,
):
    """
    Plot 2D validity-fraction heatmaps in the LLP1/LLP2 detector-coordinate space.

    The function splits events into four eta-region combinations:

        top-left     : LLP1 barrel-like / LLP2 endcap-like
        top-right    : LLP1 endcap-like / LLP2 endcap-like
        bottom-left  : LLP1 barrel-like / LLP2 barrel-like
        bottom-right : LLP1 endcap-like / LLP2 barrel-like

    For each validity state:
        - valid   : isValid == 1.0
        - medium  : isValid == 0.5
        - invalid : isValid == 0.0

    one 2x2 heatmap figure is produced.

    Each heatmap bin shows:

        fraction = N(events with target validity state) / N(total events in bin)

    The coordinate convention is:

        barrel-like region : use Lxy
        endcap-like region : use |Lz|

    Parameters
    ----------
    sel : str
        Signal selection name, e.g. "ZALP", "ZH", "HZZd", "HSS", "HChiChi".

    target_mass : str, float or tuple
        Mass point to select.
        - "ALL" selects all masses.
        - float for single-mass models such as ZALP.
        - (m_mediator, m_llp) for ZH/HZZd/HSS.
        - (m_llp, channel) for HChiChi.

    target_ctau : str or float
        Lifetime value used only for plot titles and filenames in this function.
        NOTE: this function currently does not filter on ctau.

    df_standalone : pandas.DataFrame
        Standalone dataframe containing LLP kinematics and validity labels.

    output_dir : str or Path
        Base directory where the plots are saved.

    eta_cut : float, default=1.3
        Eta boundary used to separate barrel-like and endcap-like regions.

    alpha : float, default=0.45
        Currently unused.
        Kept for compatibility with older scatter-plot versions.

    s : float, default=8
        Currently unused.
        Kept for compatibility with older scatter-plot versions.

    Returns
    -------
    None
        The function saves figures to disk.
    """

    df = df_standalone.copy()

    # Check that all required columns are available.
    required_cols = [
        "llp1_eta", "llp1_Lz", "llp1_Lxy",
        "llp2_eta", "llp2_Lz", "llp2_Lxy",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing columns in df_standalone: {missing}\n"
            "Cette fonction nécessite llp1 ET llp2."
        )

    # ------------------------------------------------------------------
    # Build the mass-selection mask.
    # ------------------------------------------------------------------
    if target_mass == "ALL":
        mass_mask = np.ones(len(df), dtype=bool)

    elif sel in ["HZZd", "ZH", "HSS"]:
        # Two-mass benchmarks use (mediator mass, LLP mass).
        mass_mask = (
            (df["m_mediator"] == target_mass[0])
            &
            (df["m_llp"] == target_mass[1])
        )

    elif sel in ["HChiChi"]:
        # HChiChi uses (LLP mass, channel).
        mass_mask = (
            (df["m_llp"] == target_mass[0])
            &
            (df["channel"] == target_mass[1])
        )
    else:
        # Single-mass benchmarks, typically ZALP.
        mass_mask = df["m_llp"] == target_mass

    # # Build one mask per validity category.
    # validity_masks = {
    #     "valid": mass_mask & (df["isValid"] == 1.0),
    #     "medium": mass_mask & (df["isValid"] == 0.5),
    #     "invalid": mass_mask & (df["isValid"] == 0.0),
    # }

    # ------------------------------------------------------------------
    # Split events into barrel-like and endcap-like eta regions.
    #
    # Convention used here:
    #   - barrel-like : |eta| < eta_cut  -> use Lxy
    #   - endcap-like : |eta| >= eta_cut -> use |Lz|
    # ------------------------------------------------------------------
    llp1_barrel_like = df["llp1_eta"].abs() < eta_cut
    llp1_endcap_like = ~llp1_barrel_like

    llp2_barrel_like = df["llp2_eta"].abs() < eta_cut
    llp2_endcap_like = ~llp2_barrel_like

    # Keep only strictly positive decay lengths because the heatmaps use
    # logarithmic binning and logarithmic axes.
    positive_mask = (
        (df["llp1_Lz"].abs() > 0)
        &
        (df["llp1_Lxy"] > 0)
        &
        (df["llp2_Lz"].abs() > 0)
        &
        (df["llp2_Lxy"] > 0)
    )

    # ------------------------------------------------------------------
    # Prepare the output directory for this mass point.
    # ------------------------------------------------------------------
    output_dir = Path(output_dir)
    mass_dir = output_dir / f"mass_{safe_float_label(target_mass)}"
    mass_dir.mkdir(parents=True, exist_ok=True)

    # Common mask used for all four subplots.
    mask_common = mass_mask & positive_mask

    # Map validity names to their numerical isValid values.
    validity_targets = {
        "valid": 1.0,
        "medium": 0.5,
        "invalid": 0.0,
    }

    # ------------------------------------------------------------------
    # Compute global validity fractions for the selected mass point.
    # These numbers are shown in the figure title.
    # ------------------------------------------------------------------
    # n_valid = validity_masks["valid"].sum()
    # n_medium = validity_masks["medium"].sum()
    # n_invalid = validity_masks["invalid"].sum()
    # n_all = n_valid + n_medium + n_invalid

    # global_fractions = {
    #     "valid": n_valid / n_all if n_all > 0 else 0.0,
    #     "medium": n_medium / n_all if n_all > 0 else 0.0,
    #     "invalid": n_invalid / n_all if n_all > 0 else 0.0,
    # }

    # ------------------------------------------------------------------
    # Produce one 2x2 figure per validity target.
    # ------------------------------------------------------------------
    for validity_name, target_value in validity_targets.items():

        fig, axs = plt.subplots(
            2,
            2,
            figsize=(9, 8),
            sharex="col",
            sharey="row",
            gridspec_kw={
                "wspace": 0.08,
                "hspace": 0.08,
            },
        )

        # Axes layout:
        #
        #   ax_tl | ax_tr
        #   -------------
        #   ax_bl | ax_br
        #
        # where:
        #   tl = top-left
        #   tr = top-right
        #   bl = bottom-left
        #   br = bottom-right
        ax_tl = axs[0, 0]
        ax_tr = axs[0, 1]
        ax_bl = axs[1, 0]
        ax_br = axs[1, 1]

        # Apply logarithmic axes and log tick formatting to all subplots.
        for ax in axs.flat:
            # Use logarithmic scaling on both axes.
            ax.set_xscale("log")
            ax.set_yscale("log")

            # Add grid lines for both major and minor ticks.
            # Major grid lines are stronger, minor grid lines are lighter.
            ax.grid(True, which="major", alpha=0.35)
            ax.grid(True, which="minor", alpha=0.12)

        images = []

        # --------------------------------------------------------------
        # Bottom-left subplot:
        # LLP1 barrel-like, LLP2 barrel-like.
        #
        # Since both LLPs are barrel-like, use Lxy for both axes.
        # --------------------------------------------------------------
        m_bl = mask_common & llp1_barrel_like & llp2_barrel_like

        im, n_bl = plot_validity_fraction_heatmap(
            ax=ax_bl,
            df=df,
            mask=m_bl,
            x_col="llp1_Lxy",
            y_col="llp2_Lxy",
            target_value=target_value,
            x_abs=False,
            y_abs=False,
            bins=40,
        )

        if im is not None:
            images.append(im)

        # --------------------------------------------------------------
        # Bottom-right subplot:
        # LLP1 endcap-like, LLP2 barrel-like.
        #
        # LLP1 is endcap-like -> use |Lz|.
        # LLP2 is barrel-like -> use Lxy.
        # --------------------------------------------------------------
        m_br = mask_common & llp1_endcap_like & llp2_barrel_like

        im, n_br = plot_validity_fraction_heatmap(
            ax=ax_br,
            df=df,
            mask=m_br,
            x_col="llp1_Lz",
            y_col="llp2_Lxy",
            target_value=target_value,
            x_abs=True,
            y_abs=False,
            bins=40,
        )

        if im is not None:
            images.append(im)

        # --------------------------------------------------------------
        # Top-left subplot:
        # LLP1 barrel-like, LLP2 endcap-like.
        #
        # LLP1 is barrel-like -> use Lxy.
        # LLP2 is endcap-like -> use |Lz|.
        # --------------------------------------------------------------
        m_tl = mask_common & llp1_barrel_like & llp2_endcap_like

        im, n_tl = plot_validity_fraction_heatmap(
            ax=ax_tl,
            df=df,
            mask=m_tl,
            x_col="llp1_Lxy",
            y_col="llp2_Lz",
            target_value=target_value,
            x_abs=False,
            y_abs=True,
            bins=40,
        )

        if im is not None:
            images.append(im)

        # --------------------------------------------------------------
        # Top-right subplot:
        # LLP1 endcap-like, LLP2 endcap-like.
        #
        # Since both LLPs are endcap-like, use |Lz| for both axes.
        # --------------------------------------------------------------
        m_tr = mask_common & llp1_endcap_like & llp2_endcap_like

        im, n_tr = plot_validity_fraction_heatmap(
            ax=ax_tr,
            df=df,
            mask=m_tr,
            x_col="llp1_Lz",
            y_col="llp2_Lz",
            target_value=target_value,
            x_abs=True,
            y_abs=True,
            bins=40,
        )

        if im is not None:
            images.append(im)

        # Add one shared colorbar if at least one subplot contains data.
        if images:
            cbar = fig.colorbar(
                images[-1],
                ax=axs.ravel().tolist(),
                fraction=0.046,
                pad=0.02,
            )
            cbar.set_label(f"{validity_name.capitalize()} fraction per bin")

        # Hide duplicated tick labels to make the 2x2 layout cleaner.
        ax_tl.tick_params(labelbottom=False)
        ax_tr.tick_params(labelbottom=False)

        ax_tr.tick_params(labelleft=False)
        ax_br.tick_params(labelleft=False)

        # Axis labels define which coordinate is being used in each region.
        ax_bl.set_xlabel(r"llp1 $L_{xy}$  for $|\eta_1| < 1.3$")
        ax_br.set_xlabel(r"llp1 $|L_z|$  for $|\eta_1| \geq 1.3$")

        ax_bl.set_ylabel(r"llp2 $L_{xy}$  for $|\eta_2| < 1.3$")
        ax_tl.set_ylabel(r"llp2 $|L_z|$  for $|\eta_2| \geq 1.3$")

        # Summary numbers displayed in the global figure title.
        n_total = int(mask_common.sum())
        frac_global = global_fractions[validity_name]

        fig.suptitle(
            f"{sel} | {validity_name} fraction heatmap | "
            f"m={target_mass} | ctau={target_ctau} | "
            f"N={n_total} | global frac={frac_global:.3f}",
            y=0.98,
        )

        # Build a safe output filename.
        filename = (
            f"{sel}"
            f"_m{safe_float_label(target_mass)}"
            f"_ctau{safe_float_label(target_ctau)}"
            f"_{validity_name}_fraction_heatmap"
            f"_split_axes_eta{str(eta_cut).replace('.', 'p')}.png"
        )

        save_path = mass_dir / filename

        fig.savefig(save_path, dpi=200, bbox_inches="tight")

        print(f"[SAVED] {save_path}")

        plt.close(fig)

def apply_validity_boundary_mask(df, boundaries, eta_cut=1.3):
    """
    Apply validity-boundary cuts to a dataframe.

    This function takes the defined boundaries and applies them event-by-event.

    The returned mask tells whether each event falls inside the selected
    validity-boundary region.

    Current coordinate convention:

        if LLP is barrel-like, i.e. |eta| < eta_cut:
            use |Lz|

        if LLP is endcap-like, i.e. |eta| >= eta_cut:
            use Lxy

    The event is selected if:

        positive decay lengths
        AND LLP1 passes its upper boundary
        AND LLP2 passes its upper boundary
        AND at least one LLP passes its lower boundary

    In formula form:

        selected =
            positive_mask
            &
            llp1_upper
            &
            llp2_upper
            &
            (llp1_lower | llp2_lower)

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing LLP kinematics.

        Required columns:
          - llp1_eta
          - llp2_eta
          - llp1_Lz
          - llp2_Lz
          - llp1_Lxy
          - llp2_Lxy

    boundaries : dict-like or pandas.Series
        Boundary values returned by the scan function.

        Expected keys:
          - lz1_min, lz1_max
          - lz2_min, lz2_max
          - lxy1_min, lxy1_max
          - lxy2_min, lxy2_max

    eta_cut : float, default=1.3
        Eta threshold used to split barrel-like and endcap-like LLPs.

    Returns
    -------
    pandas.Series
        Boolean mask indexed like df.
        True means the event is inside the validity-boundary region.
    """

    # Convert boundaries to a plain dictionary.
    b = dict(boundaries)

    # Eta-region split
    eta1 = df["llp1_eta"].abs().to_numpy()
    eta2 = df["llp2_eta"].abs().to_numpy()

    # Barrel-like means |eta| < eta_cut.
    llp1_barrel = eta1 < eta_cut
    llp2_barrel = eta2 < eta_cut

    # ------------------------------------------------------------------
    # Decay-length arrays
    # ------------------------------------------------------------------
    # Lz can be signed depending on the input convention, so use abs(Lz).
    Lz1 = df["llp1_Lz"].abs().to_numpy(dtype=float)
    Lz2 = df["llp2_Lz"].abs().to_numpy(dtype=float)

    # Lxy is already a transverse distance, so it should be positive.
    Lxy1 = df["llp1_Lxy"].to_numpy(dtype=float)
    Lxy2 = df["llp2_Lxy"].to_numpy(dtype=float)

    # Keep only events with strictly positive decay lengths.
    positive_mask = (
        (Lz1 > 0)
        &
        (Lxy1 > 0)
        &
        (Lz2 > 0)
        &
        (Lxy2 > 0)
    )

    # ------------------------------------------------------------------
    # Upper-bound cuts
    # ------------------------------------------------------------------
    # Current convention:
    #   - barrel-like LLPs are tested with Lxy,
    #   - endcap-like LLPs are tested with |Lz|.

    # if llp1_barrel == True  -> tested with Lxy1
    # else -> tested with Lz1
    llp1_upper = np.where(
        llp1_barrel,
        Lxy1 < b["lxy1_max"],
        Lz1 < b["lz1_max"],
    )

    llp2_upper = np.where(
        llp2_barrel,
        Lxy2 < b["lxy2_max"],
        Lz2 < b["lz2_max"],
    )

    # ------------------------------------------------------------------
    # Lower-bound cuts
    # ------------------------------------------------------------------
    # Same convention as above, but for the minimum boundary.
    llp1_lower = np.where(
        llp1_barrel,
        Lxy1 > b["lxy1_min"],
        Lz1 > b["lz1_min"],
    )

    llp2_lower = np.where(
        llp2_barrel,
        Lxy2 > b["lxy2_min"],
        Lz2 > b["lz2_min"],
    )

    # ------------------------------------------------------------------
    # Final validity-boundary mask
    # ------------------------------------------------------------------
    # Both LLPs must pass their upper cuts.
    # At least one LLP must pass its lower cut.
    mask = positive_mask & llp1_upper & llp2_upper & (llp1_lower | llp2_lower)

    # Return as a pandas Series to preserve the original dataframe index.
    return pd.Series(mask, index=df.index, name="validity_boundary_mask")

def plot_calibration_applicability(
    family_name,
    df_list,
    best,
    eta_cut,
    outdir,
    deviation_col="deviation_sigma",
    selected_col="is_selected_boundary",
    show=False,
    regression_degree=2,
    annotate_points=False,
    logx=False,
):
    """
    Plot the relationship between the applicability-boundary selection
    and the SuMo/ATLAS limit deviation.

    The function builds one summary point per:

        benchmark / LLP mass / cTau

    For each point, it computes:
      - the fraction of standalone events selected by the validity-boundary mask,
      - the average deviation between the SuMo limit and the ATLAS limit,
      - an optional x-axis quantity controlled by `deviation_col`.

    The plot then shows:
      - one connected line per benchmark,
      - one global polynomial trend for the full family.

    Parameters
    ----------
    family_name : str
        Name of the benchmark family, e.g. "ZX_family" or "ggHX_family".

    df_list : list[tuple[str, pandas.DataFrame]]
        List of benchmark dataframes.
        Expected format:
            [
                ("ZALP", df_zalp),
                ("ZH", df_zh),
                ...
            ]

    best : pandas.Series or dict-like
        Best validity-boundary parameters returned by the boundary scan.

    eta_cut : float
        Eta threshold used by apply_validity_boundary_mask().

    outdir : str or Path
        Base output directory where the calibration plot will be saved.

    deviation_col : str, default="deviation_percent"
        Column used on the x-axis.
        Useful values:
          - "deviation_percent"
          - "selected_fraction"
          - "efficiency_bdt"
          - "ctau"

    selected_col : str, default="is_selected_boundary"
        Name of the temporary column storing whether each event is selected
        by the validity-boundary mask.

    show : bool, default=False
        If True, display the plot interactively.

    regression_degree : int, default=2
        Polynomial degree used for the global family trend.

    annotate_points : bool, default=False
        If True, annotate each point with its mass and cTau.

    logx : bool, default=False
        If True, use a logarithmic x-axis and fit the trend in log10(x).

    Returns
    -------
    None
        The figure is saved to disk.
    """

    # if family_name == "ZX_family":
    #     expected_benchmarks = ["ZALP", "HZZd", "ZH"]
    # elif family_name == "ggHX_family":
    #     expected_benchmarks = ["HSS", "HChiChi"]
    # else:
    #     raise ValueError(
    #         f"Unknown family_name={family_name}. "
    #         "Expected 'ZX_family' or 'ggHX_family'."
    #     )

    summary_rows = []

    # ============================================================
    # 1. Build one point per benchmark / mass / ctau
    # ============================================================
    for benchmark_name, df in df_list:

        # if benchmark_name not in expected_benchmarks:
        #     print(
        #         f"[WARNING] benchmark {benchmark_name} not expected "
        #         f"for family {family_name}"
        #     )

        df = df.copy()

        # For HChiChi, remove the tau channel from this applicability plot.
        if benchmark_name == "HChiChi":
            print("BEFORE", len(df))
            df = df.loc[df["channel"] != "tautaunu"].copy()
            print("AFTER", len(df))

        # Group the dataframe by LLP mass and lifetime.
        # for key in ["m_mediator", "m_llp", "channel", "ctau"]:
        #     print(df[key])

        for (m_mediator, mass, channel, ctau), df_by_point in df.groupby(["m_mediator", "m_llp", "channel", "ctau"], dropna=False,):
            print(m_mediator, mass, channel, ctau)
            # Temporary hard cut to skip high-mass points.
            if mass > 400.0 or (m_mediator, mass) in [(125.0, 5.0), (125.0, 55.0), (60.0, 5.0), (60.0, 15.0), (1000.0, 475.0),]:
                print(f"SKIP {mass, ctau} point")
                continue

            df_by_point = df_by_point.copy()
            
            # Restore the sign of the deviation.
            negative_deviation = (df_by_point['limit_sumo'] < df_by_point['limit_atlas'])

            df_by_point.loc[negative_deviation, "deviation_sigma"] = (
                -df_by_point.loc[negative_deviation, "deviation_sigma"].abs()
            )

            # Apply the validity-boundary mask.
            mask_selected = apply_validity_boundary_mask(
                df_by_point,
                best,
                eta_cut=eta_cut,
            )

            df_by_point[selected_col] = mask_selected.to_numpy()

            # Compute selected fraction for this mass / cTau point.
            n_total = len(df_by_point)
            n_selected = int(df_by_point[selected_col].sum())
            frac_selected = n_selected / n_total if n_total > 0 else np.nan

            # ------------------------------------------------------------
            # Choose the x-axis value.
            # ------------------------------------------------------------
            if deviation_col == "efficiency_bdt":

                # efficiency_bdt is expected to be a dictionary-like object
                print(df_by_point[deviation_col])

                # Here only the A2 efficiency is used.
                deviation_value = df_by_point[deviation_col].iloc[0]["A2"]

                # Keep the signed SuMo/ATLAS deviation as the y-axis quantity.
                deviation_percent = float(df_by_point["deviation_sigma"].mean())
            
            elif deviation_col == "selected_fraction":

                # Use the fraction selected by the boundary mask as x-axis.
                deviation_value = frac_selected

                # Keep the signed SuMo/ATLAS deviation as the y-axis quantity.
                deviation_percent = float(df_by_point["deviation_sigma"].mean())

            else:
                # Use the mean value of the requested column as x-axis.
                deviation_value = float(df_by_point[deviation_col].mean())

                # Keep the signed SuMo/ATLAS deviation as y-axis quantity.
                deviation_percent = float(df_by_point["deviation_sigma"].mean())

            print(
                f"{benchmark_name}, mass={mass}, ctau={ctau}: "
                f"selected {n_selected}/{n_total} = {frac_selected:.3f}, "
                f"{deviation_col}={deviation_value:.3f}"
            )

            # ------------------------------------------------------------
            # Avoid overwriting deviation_percent when it is already used
            # as the x-axis column.
            # ------------------------------------------------------------
            if deviation_col == 'deviation_sigma':
                deviation_percent_col = 'Other'
            else:
                deviation_percent_col = 'deviation_sigma'

            # Store the summary point.
            summary_rows.append(
                {
                    "family": family_name,
                    "benchmark": benchmark_name,
                    "m_llp": mass,
                    "ctau": ctau,
                    deviation_col: deviation_value,
                    "n_total": n_total,
                    "n_selected": n_selected,
                    "selected_fraction": frac_selected,
                    deviation_percent_col:deviation_percent,
                }
            )

    # Convert all summary points into one dataframe.
    summary = pd.DataFrame(summary_rows)

    if summary.empty:
        raise ValueError("No points were produced. Check df_list and groupby columns.")

    # ============================================================
    # 2. Plot one line per benchmark
    # ============================================================
    fig, ax = plt.subplots(figsize=(8, 5))

    for benchmark_name, df_bench in summary.groupby("benchmark"):

        # Sort points along the x-axis before connecting them.
        df_bench = df_bench.sort_values(deviation_col)

        x = df_bench[deviation_col].to_numpy()
        # y = df_bench["selected_fraction"].to_numpy()
        y = df_bench["deviation_sigma"].to_numpy()

        ax.plot(
            x,
            y,
            marker="o",
            linestyle="-",
            linewidth=1.5,
            markersize=5,
            alpha=0.9,
            label=benchmark_name,
        )

        # Optional annotation of each point with mass and cTau.
        if annotate_points:
            for _, row in df_bench.iterrows():
                ax.annotate(
                    f"m={row['m_llp']}, cτ={row['ctau']}",
                    # xy=(row[deviation_col], row["selected_fraction"]),
                    xy=(row[deviation_col], row["deviation_sigma"]),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=6,
                    alpha=0.8,
                )

    # ============================================================
    # 3. Global family trend / regression
    # ============================================================
    # df_reg = summary.dropna(subset=[deviation_col, "selected_fraction"]).copy()
    df_reg = summary.dropna(subset=[deviation_col, "deviation_sigma"]).copy()

    x_all = df_reg[deviation_col].to_numpy(dtype=float)
    # y_all = df_reg["selected_fraction"].to_numpy(dtype=float)
    y_all = df_reg["deviation_sigma"].to_numpy(dtype=float)

    # Keep only finite points.
    valid = np.isfinite(x_all) & np.isfinite(y_all)
    x_all = x_all[valid]
    y_all = y_all[valid]

    # If the x-axis is logarithmic, only strictly positive x values are valid.
    if logx:
        positive = x_all > 0
        x_all = x_all[positive]
        y_all = y_all[positive]

    # Fit a polynomial trend only if there are at least two unique x values.
    if len(np.unique(x_all)) >= 2:

        if logx:
            x_fit_input = np.log10(x_all)
        else:
            x_fit_input = x_all

        # Prevent fitting a polynomial degree larger than the number of points allows.
        degree = min(regression_degree, len(np.unique(x_fit_input)) - 1)

        coeffs = np.polyfit(x_fit_input, y_all, deg=degree)

        # Build a smooth x-grid for the fitted trend.
        if logx:
            x_fit = np.logspace(
                np.log10(x_all.min()),
                np.log10(x_all.max()),
                300,
            )
            y_fit = np.polyval(coeffs, np.log10(x_fit))
        else:
            x_fit = np.linspace(x_all.min(), x_all.max(), 300)
            y_fit = np.polyval(coeffs, x_fit)

        # Clip extreme fitted values to keep the plot readable.
        y_fit = np.clip(y_fit, -5.0, 5.0)

        ax.plot(
            x_fit,
            y_fit,
            linestyle="--",
            linewidth=2.5,
            color="black",
            label=f"{family_name} global trend",
        )

    else:
        print("[WARNING] Not enough unique x values for global regression.")

    # ============================================================
    # 4. Formatting
    # ============================================================
    ax.set_xlabel(deviation_col)
    # ax.set_ylabel("Selected fraction")
    ax.set_ylabel("deviation_sigma")
    ax.set_ylim(-5.05, 5.05)

    ax.set_title(
        f"{family_name} | Calibration applicability\n"
        f"One point per benchmark mass/lifetime point"
    )

    if logx:
        ax.set_xscale("log")

    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()

    # ============================================================
    # 5. Save
    # ============================================================
    save_dir = Path(outdir) / "calibration_applicability" / family_name
    save_dir.mkdir(parents=True, exist_ok=True)

    # save_path = save_dir / (
    #     f"{family_name}_selected_fraction_vs_{deviation_col}.png"
    # )
    save_path = save_dir / (
        f"{family_name}_deviation_sigma_vs_{deviation_col}.png"
    )

    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"[SAVED] {save_path}")

    # csv_path = save_dir / (
    #     f"{family_name}_selected_fraction_vs_{deviation_col}.csv"
    # )
    # csv_path = save_dir / (
    #     f"{family_name}_deviation_percent_vs_{deviation_col}.csv"
    # )

    # summary.to_csv(csv_path, index=False)
    # print(f"[SAVED] {csv_path}")

    if show:
        plt.show()

    plt.close(fig)

###################################
#             MAIN
###################################

def main():
    """
    Main entry point for the SuMo applicability-boundary script.

    Workflow:
      1. Read command-line arguments.
      2. Build manual validity-boundary parameters from user arguments.
      3. Load the global pipeline configuration.
      4. Resolve all paths for the selected benchmark family.
      5. Load standalone and efficiency dataframes for each family member.
      6. Build per-mass validity heatmaps.
      7. Build the full family dataframe.
      8. Plot the calibration/applicability summary using the manual boundaries.
    """

    # ------------------------------------------------------------------
    # Parse command-line arguments.
    # ------------------------------------------------------------------
    args = parse_args()

    sel = args.sel
    eos_path = Path(args.eos_path)
    prepare_all_model = args.prepare_all_model

    # ------------------------------------------------------------------
    # Build manual validity-boundary parameters.
    #
    # These values replace the previous `best` object returned by the scan.
    # Only these 8 boundary values are required by apply_validity_boundary_mask().
    # The scan-quality diagnostics such as score, recall, or N_selected are not
    # needed when applying the mask manually.
    # ------------------------------------------------------------------
    best = {
        "lz1_min": args.lz1_min,
        "lz1_max": args.lz1_max,

        "lz2_min": args.lz2_min,
        "lz2_max": args.lz2_max,

        "lxy1_min": args.lxy1_min,
        "lxy1_max": args.lxy1_max,

        "lxy2_min": args.lxy2_min,
        "lxy2_max": args.lxy2_max,
    }

    # Initialize the pipeline configuration.
    config = PipelineConfig(
        eos_root=Path(eos_path),
    )

    # Load the dataset configuration.
    in_dirs = load_config(
        eos_path=eos_path,
        dataset_root_dir=config.dataset_config_dir,
        dataset_filename=config.dataset_config_filename(),
    )

    # Define the benchmark family associated with the selected benchmark.
    if sel in ["ZALP", "ZH", "HZZd"]:
        family_name = "ZX_family"
        family_members = ["ZALP", "ZH", "HZZd"]
    else:
        family_name = "ggHX_family"
        family_members = ["HSS", "HChiChi"]

    # Resolve all paths needed for each benchmark in the selected family.
    path_dict = {
        benchmark: prepare_paths(
            sel=benchmark,
            in_dirs=in_dirs,
            config=config,
            prepare_all_model=prepare_all_model,
        )
        for benchmark in family_members
    }
    
    # Features loaded from the official ntuples for comparison plots.
    #
    # Full possible feature list:
    #   llp1_Lxy, llp1_Lz, llp1_eta, llp1_pT, llp1_ET,
    #   llp2_Lxy, llp2_Lz, llp2_eta, llp2_pT, llp2_ET
    features = ("llp1_Lxy", "llp1_Lz", "llp1_eta")

    family_dfs = []

    # Load standalone and efficiency dataframes for every family member.
    for benchmark, paths in path_dict.items():

        df_path_standalone = paths["df_standalone_path"]
        df_path_eff = paths["df_res_file_pythia"]

        print(f"Loading {benchmark} from {df_path_standalone}")

        # Load standalone event-level dataframe.
        with open(df_path_standalone, "rb") as f:
            df_bench_standalone = pickle.load(f)
        
        # Load benchmark-level efficiency/yield dataframe.
        with open(df_path_eff, "rb") as f:
            df_bench_eff = pickle.load(f)

        df_bench_standalone = df_bench_standalone.copy()
        df_bench_eff = df_bench_eff.copy()

        # if benchmark =='ZALP' :
        #     print(df_bench_standalone.columns)
        #     print(df_bench_standalone)
        # print(df_bench_eff.columns)
        # print(df_bench_eff['total_event'])
        # print(df_bench_eff['signal_dict_bdt_nominal'])

        # Convert raw BDT signal counts into BDT efficiencies.
        df_bench_eff["efficiency_bdt"] = df_bench_eff.apply(
            lambda row: {
                region: value / row["total_event"] * 100
                for region, value in row["signal_dict_bdt_nominal"].items()
            },
            axis=1
        )

        print(df_bench_eff['efficiency_bdt'])

        print(
            df_bench_standalone
            .groupby(["m_mediator", "m_llp", "channel"], dropna=False)["ctau"]
            .nunique()
        )

        # Extract mediator mass from mass_key if it is a tuple.
        df_bench_eff["m_mediator"] = df_bench_eff["mass_key"].apply(
            lambda x: x[0] if isinstance(x, tuple) else np.nan
        )

        # Merge BDT efficiencies into the standalone dataframe.
        df_bench_standalone = df_bench_standalone.merge(
            df_bench_eff[["m_mediator", "m_llp", "channel", "ctau", "efficiency_bdt"]],
            on=["m_mediator", "m_llp", "channel", "ctau"],
            how="left",
        )

        print(df_bench_standalone['efficiency_bdt'])

        # Add benchmark name as an explicit column for later grouping/plotting.
        df_bench_standalone["benchmark"] = benchmark

        # print(df_bench_standalone.columns)
        # print(df_bench_standalone)

        # Add this benchmark dataframe to the family list.
        family_dfs.append((benchmark, df_bench_standalone))

        print(f"{benchmark}: N={len(df_bench_standalone)}")

    # Paths associated with the benchmark selected by --sel.
    path_data = path_dict[sel]

    # Load the event-level probability dataframe.
    if os.path.exists(path_data["event_level_path" ]):
        print(f"Loading event-level proba dataframe from {path_data['event_level_path']} ...")
        with open(path_data["event_level_path" ], "rb") as f:
            df_event = pickle.load(f)


        class_cols = [
            "proba_NoSel",
            "proba_A",
            "proba_B",
            "proba_C",
            "proba_D",
            "misclassification_score",
            "is_correct",
        ]

    else:
        raise ValueError(f"Event-level dataframe not found at {path_data['event_level_path']}")

    mass_to_ntuples = {}
    mass_to_standalone = {}

    df_event["low_margin_score"] = 1.0 - df_event["prediction_margin"]

    score_cols = (
        "misclassification_score",
        "prediction_entropy",
        "low_margin_score",
    )

    # Keep only input ROOT files associated with the selected benchmark.
    inputFiles = [name for name in path_data["inputFiles"] if sel in str(name)]

    # Load official ntuple dataframes for each mass point.
    for file in inputFiles:

        print(file)

        # Extract mass information from the input file name.
        mass = extract_mass_key(file, sel)

        # HChiChi mass points also need the decay channel.
        if sel =="HChiChi":
            channel_sample = channel_from_name(file)
            mass = (mass, channel_sample)

        # Skip problematic or unwanted ZH points.
        elif sel == "ZH" and mass in [(200.0, 80.0), (400.0, 175.0)]:
            continue
        
        # Skip problematic or unwanted HSS points.
        elif sel == "HSS" and mass in [(1000.0, 275.0), (1000.0, 475.0)]:
            continue

        # Load and preprocess the official ntuple dataframe.
        df_ntuple = load_ntuple_dataframe(
            ntuple_file=file,
            features=features,
        )

        # Store all ntuple chunks associated with this mass point.
        if mass not in mass_to_ntuples:
            mass_to_ntuples[mass] = []

        mass_to_ntuples[mass].append(df_ntuple)

    # ------------------------------------------------------------------
    # Select the dataframe corresponding to the requested benchmark.
    #
    # family_dfs order is:
    #   ZX_family   : ZALP=0, ZH=1, HZZd=2
    #   ggHX_family : HSS=0, HChiChi=1
    # ------------------------------------------------------------------
    if sel == 'ZALP':
        idx = 0
    elif sel == 'ZH':
        idx = 1
    elif sel == 'HZZd':
        idx = 2
    elif sel == 'HSS':
        idx = 0
    elif sel == 'HChiChi':
        idx = 1

    # Produce validity-fraction heatmaps for each mass point.
    # for mass in mass_to_ntuples:

    #     plot_standalone_split_lz_lxy_by_validity(
    #         sel=sel,
    #         target_mass=mass,
    #         target_ctau="ALL",
    #         df_standalone=family_dfs[idx][1],
    #         output_dir=path_data["limit_application"],
    #         eta_cut=1.3,
    #     ) 
    # plot_standalone_split_lz_lxy_by_validity(
    #     sel=sel,
    #     target_mass="ALL",
    #     target_ctau="ALL",
    #     df_standalone=family_dfs[idx][1],
    #     output_dir=path_data["limit_application"],
    #     eta_cut=1.3,
    # ) 

    # Build the full family dataframe.
    df_family = pd.concat(
        [df for _, df in family_dfs],
        ignore_index=True,
    )

    print(f"\nFamily = {family_name}")
    print(f"Family members = {family_members}")
    print(f"Total family events = {len(df_family)}")

    # Plot calibration/applicability summary.
    plot_calibration_applicability(
        family_name=family_name,
        df_list=family_dfs,
        best=best,
        eta_cut=1.3,
        outdir=path_data["classifier_base_dir"],
        deviation_col="efficiency_bdt",
        logx=False,
    )

if __name__ == "__main__":
    main()

    # scan_cache_path = path_data["classifier_base_dir"] / f"{family_name}_validity_boundary_scan.pkl"

    # if os.path.exists(scan_cache_path):
    #     print(f"Loading validity boundary scan from {scan_cache_path}")

    #     with open(scan_cache_path, "rb") as f:
    #         cache = pickle.load(f)

    #     best = cache["best"]
    #     trials = cache["trials"]
    #     region_df = cache["region_df"]

    # else:
    #     print(f"Computing validity boundary scan for {family_name}")

    #     best, trials, region_df = scan_validity_boundaries_global(
    #         sel=family_name,
    #         target_mass="ALL",
    #         target_ctau="ALL",
    #         df_standalone=df_family,
    #         eta_cut=1.3,
    #         target_values=(1.0,),
    #         n_grid=40,
    #         n_starts=30,
    #         max_rounds=5,
    #         min_events=1,
    #         min_region_events=5,
    #         beta=0.8,
    #         random_state=42,
    #     )

    #     cache = {
    #         "best": best,
    #         "trials": trials,
    #         "region_df": region_df,
    #     }

    #     with open(scan_cache_path, "wb") as f:
    #         pickle.dump(cache, f)

    #     print(f"Saved validity boundary scan to {scan_cache_path}")

    # print("\n=== BEST FAMILY GLOBAL BOUNDARIES ===")
    # print(best[
    #     [
    #         "lz1_min", "lz1_max",
    #         "lz2_min", "lz2_max",
    #         "lxy1_min", "lxy1_max",
    #         "lxy2_min", "lxy2_max",
    #         "score",
    #         "valid_frac_selected",
    #         "valid_recall_selected",
    #         "N_selected",
    #         "N_valid_selected",
    #     ]
    # ])

    # print("\n=== FAMILY REGION STATS ===")
    # print(region_df)

    # print("\n=== TOP FAMILY TRIALS ===")
    # print(trials.head(20))

    # for mass in mass_to_ntuples:

    #     df_ntuple_mass = pd.concat(
    #         mass_to_ntuples[mass],
    #         ignore_index=True
    #     )

    #     # for feature in features:

    #     #     plot_kinematics(
    #     #         sel=sel,
    #     #         feature=feature,
    #     #         target_mass=mass,
    #     #         target_ctau="ALL",
    #     #         df_standalone=df_standalone,
    #     #         df_ntuple=df_ntuple_mass,
    #     #         output_dir=output_dir,
    #     #         bins=50,
    #     #         density=False
    #     #     )

    #         # for score_col in score_cols:
    #         #     plot_event_score_mean_by_abcd_region(
    #         #         sel=sel,
    #         #         feature=feature,
    #         #         df_event=df_event,
    #         #         output_dir=output_dir,
    #         #         target_mass=mass,
    #         #         split="test",
    #         #         score_col=score_col,
    #         #         bins=40,
    #         #         show_std_band=True,
    #         #     )

    # df_all_ntuple = pd.concat(
    #     [df for dfs in mass_to_ntuples.values() for df in dfs],
    #     ignore_index=True
    # )

    # if sel in ["HSS", "HChiChi"]:
    #     features = (
    #         "llp1_Lxy",
    #         "llp1_Lz",
    #         "llp1_eta",
    #         # "llp1_pT",
    #         # "llp1_ET",
    #     )
    # else:
    #     features = (
    #         "llp1_Lxy",
    #         "llp1_Lz",
    #         "llp1_eta",
    #         # "llp1_pT",
    #         # "llp1_ET",
    #         # "Z_pt",
    #         "Z_eta",
    #     )

# def plot_kinematics(
#     sel,
#     feature,
#     target_mass,
#     target_ctau,
#     df_standalone,
#     df_ntuple,
#     output_dir,
#     bins=50,
#     density=False
# ):

#     barrel_mask_ntuple, endcap_mask_ntuple = build_detector_masks_one_particle(
#         df_ntuple,
#         standalone=True
#     )
#     barrel_mask_standalone, endcap_mask_standalone = build_detector_masks_one_particle(
#         df_standalone,
#         standalone=True
#     )

#     outside_mask_ntuple = ~(barrel_mask_ntuple | endcap_mask_ntuple)
#     outside_mask_standalone = ~(barrel_mask_standalone | endcap_mask_standalone)

#     fig, ax = plt.subplots(figsize=(7, 5))

#     if sel in ["HZZd", "ZH", "HSS", "HChiChi"]:
#         if target_mass != "ALL":
#             mass_mask = (
#                 (df_standalone["m_mediator"] == target_mass[0])
#                 &
#                 (df_standalone["m_llp"] == target_mass[1])
#             )
#     else:
#         if target_mass != "ALL":
#             mass_mask = (
#                 df_standalone["m_llp"] == target_mass
#             )

#     print(df_standalone.columns)
#     print(sel)
#     print(df_standalone["filename"])

#     if target_mass == "ALL":
#         valid_mask = df_standalone["isValid"] == 1.0 
#         medium_mask = df_standalone["isValid"] == 0.5 
#         invalid_mask = df_standalone["isValid"] == 0.0 
#     else:
#         valid_mask = (df_standalone["isValid"] == 1.0) & mass_mask
#         medium_mask = (df_standalone["isValid"] == 0.5) & mass_mask
#         invalid_mask = (df_standalone["isValid"] == 0.0) & mass_mask

#         print("N events for mass =", target_mass)
#     print("valid   =", valid_mask.sum())
#     print("medium", medium_mask.sum())
#     print("invalid =", invalid_mask.sum())

#     use_logx = any(key in feature for key in ["Lxy", "Lz", "pT", "ET"])

#     df_ntuple = df_ntuple[df_ntuple["selection"] == sel]

#     ntuple_values = df_ntuple[feature].dropna()
#     valid_values = df_standalone.loc[valid_mask, feature].dropna()
#     medium_values = df_standalone.loc[medium_mask, feature].dropna()
#     invalid_values = df_standalone.loc[invalid_mask, feature].dropna()

#     if use_logx:
#         ntuple_values = ntuple_values[ntuple_values > 0]
#         valid_values = valid_values[valid_values > 0]
#         medium_values = medium_values[medium_values > 0]
#         invalid_values = invalid_values[invalid_values > 0]

#         all_values = pd.concat(
#             [ntuple_values, valid_values, medium_values, invalid_values],
#             ignore_index=True
#         ).dropna()

#         if len(all_values) == 0:
#             print(f"[WARN] No positive values for log plot: {feature}")
#             plt.close(fig)
#             return

#         xmin = all_values.min()
#         xmax = all_values.max()

#         hist_bins = np.logspace(
#             np.log10(xmin),
#             np.log10(xmax),
#             bins + 1
#         )
#     else:
#         all_values = pd.concat(
#             [ntuple_values, valid_values, medium_values, invalid_values],
#             ignore_index=True
#         ).dropna()

#         hist_bins = np.histogram_bin_edges(all_values, bins=bins)

#     ax.hist(
#         invalid_values,
#         bins=hist_bins,
#         density=density,
#         histtype="stepfilled",
#         color="red",
#         alpha=0.45,
#         label=f"Standalone invalid | N={len(invalid_values)}",
#         zorder=1,
#     )

#     ax.hist(
#         medium_values,
#         bins=hist_bins,
#         density=density,
#         histtype="stepfilled",
#         color="orange",
#         alpha=0.45,
#         label=f"Standalone medium | N={len(medium_values)}",
#         zorder=2,
#     )

#     ax.hist(
#         valid_values,
#         bins=hist_bins,
#         density=density,
#         histtype="stepfilled",
#         color="green",
#         alpha=0.45,
#         label=f"Standalone valid | N={len(valid_values)}",
#         zorder=3,
#     )

#     ax.hist(
#         ntuple_values,
#         bins=hist_bins,
#         density=density,
#         histtype="step",
#         linewidth=2.0,
#         linestyle="--",
#         color="black",
#         label=f"Ntuple ref | N={len(ntuple_values)}",
#         zorder=4,
#     )

#     ax.set_title(
#         f"{feature} | m={target_mass} GeV"
#     )
#     ax.set_xlabel(feature)
#     ax.set_ylabel("Normalized entries" if density else "Entries")
#     ax.grid(alpha=0.3)
#     ax.legend()

#     if use_logx:
#         ax.set_xscale("log")

#     if use_logx:
#         ax.set_yscale("log")

#     plt.tight_layout()

#     mass_dir = Path(output_dir) / f"mass_{safe_float_label(target_mass)}"
#     mass_dir.mkdir(parents=True, exist_ok=True)

#     filename = (
#         f"{feature}"
#         f"_m{safe_float_label(target_mass)}"
#         f"_ntuple_vs_valid_invalid.png"
#     )

#     save_path = mass_dir / filename
#     fig.savefig(save_path, dpi=200, bbox_inches="tight")

#     print(f"[SAVED] {save_path}\n")

#     plt.show()
#     plt.close(fig)

#     # ============================================================
#     # Fraction valid / medium / invalid per kinematic bin
#     # ============================================================

#     valid_counts, _ = np.histogram(valid_values, bins=hist_bins)
#     medium_counts, _ = np.histogram(medium_values, bins=hist_bins)
#     invalid_counts, _ = np.histogram(invalid_values, bins=hist_bins)

#     total_counts = valid_counts + medium_counts + invalid_counts

#     non_empty = total_counts > 0

#     frac_valid = np.zeros_like(total_counts, dtype=float)
#     frac_medium = np.zeros_like(total_counts, dtype=float)
#     frac_invalid = np.zeros_like(total_counts, dtype=float)

#     frac_valid[non_empty] = valid_counts[non_empty] / total_counts[non_empty]
#     frac_medium[non_empty] = medium_counts[non_empty] / total_counts[non_empty]
#     frac_invalid[non_empty] = invalid_counts[non_empty] / total_counts[non_empty]

#     if use_logx:
#         bin_centers = np.sqrt(hist_bins[:-1] * hist_bins[1:])
#     else:
#         bin_centers = 0.5 * (hist_bins[:-1] + hist_bins[1:])

#     fig_frac, ax_frac = plt.subplots(figsize=(7, 5))

#     ax_frac.plot(
#         bin_centers[non_empty],
#         frac_invalid[non_empty],
#         marker="o",
#         linewidth=2,
#         color="red",
#         label="Invalid fraction",
#     )

#     ax_frac.plot(
#         bin_centers[non_empty],
#         frac_medium[non_empty],
#         marker="o",
#         linewidth=2,
#         color="orange",
#         label="Medium fraction",
#     )

#     ax_frac.plot(
#         bin_centers[non_empty],
#         frac_valid[non_empty],
#         marker="o",
#         linewidth=2,
#         color="green",
#         label="Valid fraction",
#     )

#     if use_logx:
#         ax_frac.set_xscale("log")

#     ax_frac.set_ylim(-0.05, 1.05)
#     ax_frac.set_title(
#         f"Validity fraction vs {feature} | m={target_mass} GeV"
#     )
#     ax_frac.set_xlabel(feature)
#     ax_frac.set_ylabel("Fraction per bin")
#     ax_frac.grid(alpha=0.3)
#     ax_frac.legend()

#     plt.tight_layout()

#     fraction_filename = (
#         f"{feature}"
#         f"_m{safe_float_label(target_mass)}"
#         f"_validity_fraction_per_bin.png"
#     )

#     fraction_save_path = mass_dir / fraction_filename

#     fig_frac.savefig(
#         fraction_save_path,
#         dpi=200,
#         bbox_inches="tight",
#     )

#     print(f"[SAVED] {fraction_save_path}\n")

#     plt.show()
#     plt.close(fig_frac)

#     summary_file = mass_dir / f"detector_summary_m{safe_float_label(target_mass)}.txt"

#     write_detector_summary(
#         summary_file,
#         target_mass,
#         barrel_mask_ntuple,
#         endcap_mask_ntuple,
#         outside_mask_ntuple,
#         barrel_mask_standalone,
#         endcap_mask_standalone,
#         outside_mask_standalone,
#         valid_mask,
#         medium_mask,
#         invalid_mask,
#     )

# def write_detector_summary(
#     filepath,
#     target_mass,
#     barrel_mask_ntuple,
#     endcap_mask_ntuple,
#     outside_mask_ntuple,
#     barrel_mask_standalone,
#     endcap_mask_standalone,
#     outside_mask_standalone,
#     valid_mask,
#     medium_mask,
#     invalid_mask,
# ):

#     def count(mask):
#         return int(mask.sum())

#     def frac(value, total):
#         return 100.0 * value / total if total > 0 else 0.0

#     ntuple_total = len(barrel_mask_ntuple)

#     valid_total = int(valid_mask.sum())
#     medium_total = int(medium_mask.sum())
#     invalid_total = int(invalid_mask.sum())

#     rows_counts = [
#         [
#             "Ntuple",
#             ntuple_total,
#             count(barrel_mask_ntuple),
#             count(endcap_mask_ntuple),
#             count(outside_mask_ntuple),
#         ],
#         [
#             "Standalone Valid",
#             valid_total,
#             count(barrel_mask_standalone & valid_mask),
#             count(endcap_mask_standalone & valid_mask),
#             count(outside_mask_standalone & valid_mask),
#         ],
#         [
#             "Standalone Medium",
#             medium_total,
#             count(barrel_mask_standalone & medium_mask),
#             count(endcap_mask_standalone & medium_mask),
#             count(outside_mask_standalone & medium_mask),
#         ],
#         [
#             "Standalone Invalid",
#             invalid_total,
#             count(barrel_mask_standalone & invalid_mask),
#             count(endcap_mask_standalone & invalid_mask),
#             count(outside_mask_standalone & invalid_mask),
#         ],
#     ]

#     rows_frac = []

#     for name, total, barrel, endcap, outside in rows_counts:
#         rows_frac.append([
#             name,
#             f"{frac(barrel, total):.1f}",
#             f"{frac(endcap, total):.1f}",
#             f"{frac(outside, total):.1f}",
#         ])

#     md = []

#     md.append(f"# Detector Occupancy Summary")
#     md.append("")
#     md.append(f"**Mass:** `{target_mass}`")
#     md.append("")

#     md.append("## Event Counts")
#     md.append("")
#     md.append("| Category | Total | Barrel | Endcap | Outside |")
#     md.append("|----------|------:|-------:|-------:|--------:|")

#     for row in rows_counts:
#         md.append(
#             f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} |"
#         )

#     md.append("")
#     md.append("## Detector Fractions (%)")
#     md.append("")
#     md.append("| Category | Barrel (%) | Endcap (%) | Outside (%) |")
#     md.append("|----------|-----------:|-----------:|------------:|")

#     for row in rows_frac:
#         md.append(
#             f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |"
#         )

#     md.append("")
#     md.append("## Summary")
#     md.append("")
#     md.append(f"- Valid events   : **{valid_total}**")
#     md.append(f"- Medium events  : **{medium_total}**")
#     md.append(f"- Invalid events : **{invalid_total}**")
#     md.append(f"- Ntuple events  : **{ntuple_total}**")

#     markdown = "\n".join(md)

#     print("\n" + markdown + "\n")

#     md_filepath = str(filepath).replace(".txt", ".md")

#     with open(md_filepath, "w") as f:
#         f.write(markdown)

# def filter_event_class_group(
#     df,
#     class_group: str,
#     class_col: str = "true_class",
# ):
#     if class_group == "ALL":
#         return df

#     if class_group == "NoSel":
#         return df[df[class_col] == 0].copy()

#     if class_group == "ABCD":
#         return df[df[class_col].isin([1, 2, 3, 4])].copy()

#     raise ValueError(
#         f"Unknown class_group={class_group}. "
#         "Expected 'ALL', 'NoSel', or 'ABCD'."
#     )

# def filter_event_mass(
#     df: pd.DataFrame,
#     sel: str,
#     target_mass: Any = "ALL",
# ) -> pd.DataFrame:
#     """
#     Filter an event-level dataframe by target mass.

#     Parameters
#     ----------
#     df:
#         Event-level probability dataframe.

#     sel:
#         Signal selection name.

#     target_mass:
#         Mass selector. Can be:
#         - "ALL"
#         - float for single-mass models
#         - tuple(m_mediator, mass) for ZH/HZZd/HSS
#         - tuple(mass, channel) for HChiChi

#     Returns
#     -------
#     pandas.DataFrame
#         Filtered dataframe.
#     """
#     if target_mass == "ALL":
#         return df.copy()

#     if sel == "HChiChi":
#         return df[
#             (df["mass"] == target_mass[0])
#             &
#             (df["channel"] == target_mass[1])
#         ].copy()

#     if isinstance(target_mass, tuple):
#         return df[
#             (df["m_mediator"] == target_mass[0])
#             &
#             (df["mass"] == target_mass[1])
#         ].copy()

#     return df[df["mass"] == target_mass].copy()

# def compute_binned_mean_curve(
#     values: np.ndarray,
#     scores: np.ndarray,
#     bin_edges: np.ndarray,
# ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
#     """
#     Compute mean score, standard deviation and event count in each bin.

#     Parameters
#     ----------
#     values:
#         Feature values.

#     scores:
#         Event-level scores associated with the values.

#     bin_edges:
#         Histogram bin edges.

#     Returns
#     -------
#     tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
#         Bin centers, mean scores, standard deviations and event counts.
#     """
#     bin_ids = np.digitize(values, bin_edges) - 1

#     x_centers = []
#     mean_scores = []
#     std_scores = []
#     n_events = []

#     for bin_index in range(len(bin_edges) - 1):
#         mask = bin_ids == bin_index

#         if not np.any(mask):
#             continue

#         left = bin_edges[bin_index]
#         right = bin_edges[bin_index + 1]

#         if left > 0 and right > 0:
#             center = np.sqrt(left * right)
#         else:
#             center = 0.5 * (left + right)

#         x_centers.append(center)
#         mean_scores.append(np.mean(scores[mask]))
#         std_scores.append(np.std(scores[mask]))
#         n_events.append(np.sum(mask))

#     return (
#         np.asarray(x_centers),
#         np.asarray(mean_scores),
#         np.asarray(std_scores),
#         np.asarray(n_events),
#     )

# def plot_event_score_mean_by_abcd_region(
#     sel: str,
#     feature: str,
#     df_event: pd.DataFrame,
#     output_dir: Union[str, Path],
#     target_mass: Any = "ALL",
#     split: str = "test",
#     score_col: str = "misclassification_score",
#     bins: int = 40,
#     class_col: str = "true_class",
#     show_std_band: bool = False,
# ) -> None:
#     """
#     Plot the mean event-level score versus a kinematic feature for A, B, C and D.

#     One curve is drawn per ABCD class on the same figure. This is useful to compare
#     which physical region dominates the model uncertainty or misclassification
#     score in a given kinematic range.

#     Parameters
#     ----------
#     sel:
#         Signal selection name.

#     feature:
#         Kinematic feature to plot.

#     df_event:
#         Event-level probability dataframe produced by `build_event_level_proba_df`.

#     output_dir:
#         Base output directory.

#     target_mass:
#         Mass selector. Use "ALL" to aggregate all masses.

#     split:
#         Dataset split to use, usually "train" or "test".

#     score_col:
#         Event-level score column to average per bin.

#     bins:
#         Number of bins.

#     class_col:
#         Column containing the true class index.

#     show_std_band:
#         If True, draw ±1 std bands for each class. Usually False is cleaner
#         when plotting A/B/C/D together.

#     Returns
#     -------
#     None
#     """
#     required_columns = {"split", class_col, feature, score_col}
#     missing = required_columns - set(df_event.columns)

#     if missing:
#         raise KeyError(f"Missing required columns in df_event: {sorted(missing)}")

#     df_event = df_event[df_event["selection"] == sel].copy()

#     df = df_event[df_event["split"] == split].copy()
#     df = filter_event_mass(df=df, sel=sel, target_mass=target_mass)

#     df = df[df[class_col].isin([1, 2, 3, 4])].copy()

#     if df.empty:
#         print(
#             f"[WARNING] Empty ABCD dataframe for "
#             f"feature={feature}, mass={target_mass}, split={split}, score={score_col}"
#         )
#         return

#     values_all = df[feature].to_numpy(dtype=float)
#     scores_all = df[score_col].to_numpy(dtype=float)

#     finite_mask = np.isfinite(values_all) & np.isfinite(scores_all)
#     df = df.loc[finite_mask].copy()

#     if df.empty:
#         print(
#             f"[WARNING] No finite values for "
#             f"feature={feature}, mass={target_mass}, split={split}, score={score_col}"
#         )
#         return

#     use_logx = any(key in feature for key in ["Lxy", "Lz", "pT", "ET"])

#     if use_logx:
#         df = df[df[feature] > 0].copy()

#         if df.empty:
#             print(f"[WARNING] No positive values for log-x feature={feature}")
#             return

#         values_for_bins = df[feature].to_numpy(dtype=float)

#         bin_edges = np.logspace(
#             np.log10(values_for_bins.min()),
#             np.log10(values_for_bins.max()),
#             bins + 1,
#         )
#     else:
#         values_for_bins = df[feature].to_numpy(dtype=float)
#         bin_edges = np.histogram_bin_edges(values_for_bins, bins=bins)

#     fig, ax = plt.subplots(figsize=(7, 5))

#     for class_id in [1, 2, 3, 4]:
#         class_name = CLASS_ID_TO_NAME[class_id]

#         df_class = df[df[class_col] == class_id].copy()

#         if df_class.empty:
#             continue

#         values = df_class[feature].to_numpy(dtype=float)

#         if score_col == "misclassification_score":
#             proba_col = f"proba_{class_name}"
#             if proba_col not in df_class.columns:
#                 raise KeyError(f"Missing probability column: {proba_col}")

#             scores = 1.0 - df_class[proba_col].to_numpy(dtype=float)
#         else:
#             scores = df_class[score_col].to_numpy(dtype=float)

#         x_centers, mean_scores, std_scores, n_events = compute_binned_mean_curve(
#             values=values,
#             scores=scores,
#             bin_edges=bin_edges,
#         )

#         if len(x_centers) == 0:
#             continue

#         ax.plot(
#             x_centers,
#             mean_scores,
#             marker="o",
#             linewidth=2,
#             label=f"Region {class_name} | N={len(df_class)}",
#         )

#         if show_std_band:
#             ax.fill_between(
#                 x_centers,
#                 mean_scores - std_scores,
#                 mean_scores + std_scores,
#                 alpha=0.15,
#             )

#     if use_logx:
#         ax.set_xscale("log")

#     ax.set_xlabel(feature)
#     ax.set_ylabel(f"Mean {score_col}")
#     ax.set_title(
#         f"ABCD regions | Mean {score_col} vs {feature} | m={target_mass}"
#     )
#     ax.grid(alpha=0.3)
#     ax.legend()

#     plt.tight_layout()

#     save_dir = (
#         Path(output_dir)
#         / "event_level_score_mean"
#         / score_col
#         / "ABCD_regions"
#         / f"mass_{safe_float_label(target_mass)}"
#     )
#     save_dir.mkdir(parents=True, exist_ok=True)

#     save_path = save_dir / (
#         f"mean_{score_col}_vs_{feature}"
#         f"_m{safe_float_label(target_mass)}"
#         f"_{split}"
#         f"_ABCD_regions.png"
#     )

#     fig.savefig(save_path, dpi=200, bbox_inches="tight")

#     print(f"[SAVED] {save_path}")

#     plt.show()
#     plt.close(fig)

# def plot_event_score_mean_by_bin(
#     sel,
#     feature,
#     df_event,
#     output_dir,
#     target_mass="ALL",
#     split="test",
#     score_col="misclassification_score",
#     bins=40,
#     class_group="ALL",
#     class_col="true_class",
# ):
#     df = df_event[df_event["split"] == split].copy()

#     # =========================
#     # Mass / channel filtering
#     # =========================
#     if target_mass != "ALL":
#         if sel != "HChiChi":
#             if isinstance(target_mass, tuple):
#                 df = df[
#                     (df["m_mediator"] == target_mass[0])
#                     &
#                     (df["mass"] == target_mass[1])
#                 ].copy()
#             else:
#                 df = df[df["mass"] == target_mass].copy()
#         else:
#             df = df[
#                 (df["mass"] == target_mass[0])
#                 &
#                 (df["channel"] == target_mass[1])
#             ].copy()

#     # =========================
#     # Class filtering
#     # =========================
#     df = filter_event_class_group(
#         df=df,
#         class_group=class_group,
#         class_col=class_col,
#     )

#     if df.empty:
#         print(
#             f"[WARNING] Empty dataframe for "
#             f"feature={feature}, mass={target_mass}, split={split}, class_group={class_group}"
#         )
#         return

#     # =========================
#     # Values / scores
#     # =========================
#     values = df[feature].to_numpy()
#     scores = df[score_col].to_numpy()

#     finite_mask = np.isfinite(values) & np.isfinite(scores)
#     values = values[finite_mask]
#     scores = scores[finite_mask]

#     if len(values) == 0:
#         print(
#             f"[WARNING] No finite values for "
#             f"feature={feature}, mass={target_mass}, split={split}, class_group={class_group}"
#         )
#         return

#     use_logx = any(key in feature for key in ["Lxy", "Lz", "pT", "ET"])

#     if use_logx:
#         positive_mask = values > 0
#         values = values[positive_mask]
#         scores = scores[positive_mask]

#         if len(values) == 0:
#             print(
#                 f"[WARNING] No positive values for log-x feature={feature}, "
#                 f"class_group={class_group}"
#             )
#             return

#         bin_edges = np.logspace(
#             np.log10(values.min()),
#             np.log10(values.max()),
#             bins + 1,
#         )

#         bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])

#     else:
#         bin_edges = np.histogram_bin_edges(values, bins=bins)
#         bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

#     bin_id = np.digitize(values, bin_edges) - 1

#     mean_score = []
#     std_score = []
#     n_events = []
#     x_centers = []

#     for i in range(len(bin_centers)):
#         mask_bin = bin_id == i

#         if mask_bin.sum() == 0:
#             continue

#         x_centers.append(bin_centers[i])
#         mean_score.append(scores[mask_bin].mean())
#         std_score.append(scores[mask_bin].std())
#         n_events.append(mask_bin.sum())

#     if len(x_centers) == 0:
#         print(
#             f"[WARNING] No non-empty bins for "
#             f"feature={feature}, mass={target_mass}, split={split}, class_group={class_group}"
#         )
#         return

#     x_centers = np.array(x_centers)
#     mean_score = np.array(mean_score)
#     std_score = np.array(std_score)

#     # =========================
#     # Plot
#     # =========================
#     fig, ax = plt.subplots(figsize=(7, 5))

#     ax.plot(
#         x_centers,
#         mean_score,
#         marker="o",
#         linewidth=2,
#         label=f"{class_group} | mean {score_col}",
#     )

#     ax.fill_between(
#         x_centers,
#         mean_score - std_score,
#         mean_score + std_score,
#         alpha=0.20,
#         label="±1 std",
#     )

#     if use_logx:
#         ax.set_xscale("log")

#     ax.set_xlabel(feature)
#     ax.set_ylabel(f"Mean {score_col}")
#     ax.set_title(
#         f"{class_group} | Mean {score_col} vs {feature} | m={target_mass}"
#     )
#     ax.grid(alpha=0.3)
#     ax.legend()

#     plt.tight_layout()

#     save_dir = (
#         Path(output_dir)
#         / "event_level_score_mean"
#         / score_col
#         / class_group
#         / f"mass_{safe_float_label(target_mass)}"
#     )
#     save_dir.mkdir(parents=True, exist_ok=True)

#     save_path = save_dir / (
#         f"mean_{score_col}_vs_{feature}"
#         f"_m{safe_float_label(target_mass)}"
#         f"_{split}"
#         f"_{class_group}.png"
#     )

#     fig.savefig(save_path, dpi=200, bbox_inches="tight")

#     print(f"[SAVED] {save_path}")

#     plt.show()
#     plt.close(fig)

# def plot_standalone_split_lz_lxy_by_validity(
#     sel,
#     target_mass,
#     target_ctau,
#     df_standalone,
#     output_dir,
#     eta_cut=1.3,
#     alpha=0.45,
#     s=8,
# ):

#     df = df_standalone.copy()

#     if sel in ["ZH", "HChiChi", "HSS"]
#         required_cols = [
#             "llp1_eta", "llp1_Lz", "llp1_Lxy",
#             "llp2_eta", "llp2_Lz", "llp2_Lxy",
#             "isValid",
#         ]
#     else:
#         required_cols = [
#             "llp1_eta", "llp1_Lz", "llp1_Lxy",
#             "isValid",
#         ]

#     missing = [c for c in required_cols if c not in df.columns]
#     if missing:
#         raise KeyError(f"Missing columns in df_standalone: {missing}")

#     # ------------------------------------------------------------------
#     # Mass mask
#     # ------------------------------------------------------------------
#     if target_mass == "ALL":
#         mass_mask = np.ones(len(df), dtype=bool)

#     elif sel in ["HZZd", "ZH", "HSS", "HChiChi"]:
#         mass_mask = (
#             (df["m_mediator"] == target_mass[0])
#             &
#             (df["m_llp"] == target_mass[1])
#         )

#     else:
#         mass_mask = df["m_llp"] == target_mass

#     validity_masks = {
#         "valid": mass_mask & (df["isValid"] == 1.0),
#         "medium": mass_mask & (df["isValid"] == 0.5),
#         "invalid": mass_mask & (df["isValid"] == 0.0),
#     }

#     colors = {
#         "valid": "green",
#         "medium": "orange",
#         "invalid": "red",
#     }

#     # ------------------------------------------------------------------
#     # Build split coordinates
#     # ------------------------------------------------------------------
#     llp1_is_low_eta = df["llp1_eta"].abs() < eta_cut
#     llp2_is_low_eta = df["llp2_eta"].abs() < eta_cut

#     x_raw = np.where(
#         llp1_is_low_eta,
#         df["llp1_Lz"].abs(),
#         df["llp1_Lxy"],
#     )

#     y_raw = np.where(
#         llp2_is_low_eta,
#         df["llp2_Lz"].abs(),
#         df["llp2_Lxy"],
#     )

#     df["_x_raw"] = x_raw
#     df["_y_raw"] = y_raw
#     df["_x_side"] = np.where(llp1_is_low_eta, 0, 1)  # 0 = Lz side, 1 = Lxy side
#     df["_y_side"] = np.where(llp2_is_low_eta, 0, 1)

#     df_base = df.loc[mass_mask].copy()
#     df_base = df_base[(df_base["_x_raw"] > 0) & (df_base["_y_raw"] > 0)]

#     def get_range(values):
#         values = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
#         values = values[values > 0]

#         if len(values) == 0:
#             return None

#         vmin = values.min()
#         vmax = values.max()

#         if vmin == vmax:
#             vmin *= 0.8
#             vmax *= 1.2

#         return vmin, vmax

#     x_lz_range = get_range(df_base.loc[df_base["_x_side"] == 0, "_x_raw"])
#     x_lxy_range = get_range(df_base.loc[df_base["_x_side"] == 1, "_x_raw"])
#     y_lz_range = get_range(df_base.loc[df_base["_y_side"] == 0, "_y_raw"])
#     y_lxy_range = get_range(df_base.loc[df_base["_y_side"] == 1, "_y_raw"])

#     ranges = {
#         "x_lz": x_lz_range,
#         "x_lxy": x_lxy_range,
#         "y_lz": y_lz_range,
#         "y_lxy": y_lxy_range,
#     }

#     # for name, r in ranges.items():
#     #     if r is None:
#     #         print(f"[WARN] Empty range for {name}. Using dummy range [1, 10].")
#     #         ranges[name] = (1.0, 10.0)

#     def map_to_half(values, side, low, high, r_left, r_right):
#         """
#         side = 0 -> map dans [low, 0.48]
#         side = 1 -> map dans [0.52, high]
#         """
#         values = np.asarray(values, dtype=float)
#         side = np.asarray(side)

#         out = np.full(len(values), np.nan)

#         left_min, left_max = r_left
#         right_min, right_max = r_right

#         left_mask = side == 0
#         right_mask = side == 1

#         values_map = np.log10(values)
#         left_min, left_max = np.log10(left_min), np.log10(left_max)
#         right_min, right_max = np.log10(right_min), np.log10(right_max)

#         # left half
#         if left_max > left_min:
#             out[left_mask] = low + (0.48 - low) * (
#                 (values_map[left_mask] - left_min) / (left_max - left_min)
#             )

#         # right half
#         if right_max > right_min:
#             out[right_mask] = 0.52 + (high - 0.52) * (
#                 (values_map[right_mask] - right_min) / (right_max - right_min)
#             )

#         return out

#     df["_x_plot"] = map_to_half(
#         df["_x_raw"],
#         df["_x_side"],
#         low=0.0,
#         high=1.0,
#         r_left=ranges["x_lz"],
#         r_right=ranges["x_lxy"],
#     )

#     df["_y_plot"] = map_to_half(
#         df["_y_raw"],
#         df["_y_side"],
#         low=0.0,
#         high=1.0,
#         r_left=ranges["y_lz"],
#         r_right=ranges["y_lxy"],
#     )

#     def make_ticks(r, side_min, side_max, n=4):
#         vmin, vmax = r

#         ticks_raw = np.logspace(np.log10(vmin), np.log10(vmax), n)
#         ticks_pos = side_min + (side_max - side_min) * (
#             (np.log10(ticks_raw) - np.log10(vmin))
#             / (np.log10(vmax) - np.log10(vmin))
#         )

#         tick_labels = []
#         for v in ticks_raw:
#             if v >= 100:
#                 tick_labels.append(f"{v:.0f}")
#             elif v >= 10:
#                 tick_labels.append(f"{v:.1f}")
#             else:
#                 tick_labels.append(f"{v:.2g}")

#         return ticks_pos, tick_labels

#     x_lz_ticks, x_lz_labels = make_ticks(ranges["x_lz"], 0.0, 0.48)
#     x_lxy_ticks, x_lxy_labels = make_ticks(ranges["x_lxy"], 0.52, 1.0)

#     y_lz_ticks, y_lz_labels = make_ticks(ranges["y_lz"], 0.0, 0.48)
#     y_lxy_ticks, y_lxy_labels = make_ticks(ranges["y_lxy"], 0.52, 1.0)

#     xticks = np.concatenate([x_lz_ticks, x_lxy_ticks])
#     xticklabels = x_lz_labels + x_lxy_labels

#     yticks = np.concatenate([y_lz_ticks, y_lxy_ticks])
#     yticklabels = y_lz_labels + y_lxy_labels

#     # ------------------------------------------------------------------
#     # Plot one figure per validity
#     # ------------------------------------------------------------------
#     output_dir = Path(output_dir)
#     mass_dir = output_dir / f"mass_{safe_float_label(target_mass)}"
#     mass_dir.mkdir(parents=True, exist_ok=True)

#     for validity, mask in validity_masks.items():
#         df_plot = df.loc[mask].copy()

#         df_plot = df_plot[
#             (df_plot["_x_raw"] > 0)
#             &
#             (df_plot["_y_raw"] > 0)
#         ]

#         df_plot = df_plot.dropna(subset=["_x_plot", "_y_plot"])

#         fig, ax = plt.subplots(figsize=(8, 7))

#         ax.scatter(
#             df_plot["_x_plot"],
#             df_plot["_y_plot"],
#             s=s,
#             alpha=alpha,
#             color=colors[validity],
#             label=f"{validity} | N={len(df_plot)}",
#         )

#         # Cut lines
#         ax.axvline(0.5, color="black", linestyle="--", linewidth=1.5)
#         ax.axhline(0.5, color="black", linestyle="--", linewidth=1.5)

#         # Detector-ish guide lines, visually useful
#         ax.text(
#             0.24, -0.10,
#             rf"llp1 | $|\eta_1| < {eta_cut}$ : $|L_z|$",
#             ha="center",
#             va="top",
#             transform=ax.transAxes,
#         )

#         ax.text(
#             0.76, -0.10,
#             rf"llp1 | $|\eta_1| \geq {eta_cut}$ : $L_{{xy}}$",
#             ha="center",
#             va="top",
#             transform=ax.transAxes,
#         )

#         ax.text(
#             -0.12, 0.24,
#             rf"llp2 | $|\eta_2| < {eta_cut}$ : $|L_z|$",
#             ha="right",
#             va="center",
#             rotation=90,
#             transform=ax.transAxes,
#         )

#         ax.text(
#             -0.12, 0.76,
#             rf"llp2 | $|\eta_2| \geq {eta_cut}$ : $L_{{xy}}$",
#             ha="right",
#             va="center",
#             rotation=90,
#             transform=ax.transAxes,
#         )

#         ax.set_xticks(xticks)
#         ax.set_xticklabels(xticklabels, rotation=45, ha="right")

#         ax.set_yticks(yticks)
#         ax.set_yticklabels(yticklabels)

#         ax.set_xlim(0.0, 1.0)
#         ax.set_ylim(0.0, 1.0)

#         ax.set_xlabel("LLP1 split axis")
#         ax.set_ylabel("LLP2 split axis")

#         ax.set_title(
#             f"{sel} | {validity} | m={target_mass} | ctau={target_ctau}"
#         )

#         ax.grid(alpha=0.25)
#         ax.legend(loc="upper right")

#         plt.tight_layout()

#         filename = (
#             f"{sel}"
#             f"_m{safe_float_label(target_mass)}"
#             f"_ctau{safe_float_label(target_ctau)}"
#             f"_{validity}"
#             f"_split_Lz_Lxy_eta{str(eta_cut).replace('.', 'p')}.png"
#         )

#         save_path = mass_dir / filename
#         fig.savefig(save_path, dpi=200, bbox_inches="tight")

#         print(f"[SAVED] {save_path}")

#         plt.show()
#         plt.close(fig)

# def mass_mask_for_scan(df, sel, target_mass):
#     """
#     Build a boolean mask selecting the requested mass point.

#     This helper is used before scanning validity boundaries. It standardizes
#     the mass selection logic across benchmarks.

#     Parameters
#     ----------
#     df : pandas.DataFrame
#         Standalone dataframe containing at least:
#           - "m_llp" for the LLP mass,
#           - "m_mediator" for two-mass benchmarks.

#     sel : str
#         Signal selection name.
#         Expected examples:
#           - "ZALP"
#           - "ZH"
#           - "HZZd"
#           - "HSS"
#           - "HChiChi"

#     target_mass : str, float or tuple/list
#         Mass point to select.

#         Accepted formats:
#           - "ALL" to keep all events,
#           - float for single-mass benchmarks such as ZALP,
#           - (m_mediator, m_llp) for ZH/HZZd/HSS,
#           - currently also expected as (m_mediator, m_llp) for HChiChi
#             in this implementation.

#     Returns
#     -------
#     numpy.ndarray
#         Boolean mask with the same length as df.
#     """

#     # Keep all events when no specific mass point is requested.
#     if target_mass == "ALL":
#         return np.ones(len(df), dtype=bool)

#     # Two-mass benchmarks are selected with:
#     #   target_mass = (m_mediator, m_llp)
#     if sel in ["HZZd", "ZH", "HSS"]:

#         # Safety check to avoid silently using an invalid target_mass format.
#         if not isinstance(target_mass, (tuple, list)) or len(target_mass) != 2:
#             raise ValueError(
#                 "For HZZd/ZH/HSS, target_mass must be 'ALL' "
#                 "or a tuple/list like (m_mediator, m_llp)."
#             )

#         # Select events matching both mediator mass and LLP mass.
#         return (
#             (df["m_mediator"] == target_mass[0])
#             &
#             (df["m_llp"] == target_mass[1])
#         ).to_numpy(dtype=bool)

#     if sel == "HChiChi":

#         # Safety check to avoid silently using an invalid target_mass format.
#         if not isinstance(target_mass, (tuple, list)) or len(target_mass) != 2:
#             raise ValueError(
#                 "For HChiChi, target_mass must be 'ALL' "
#                 "or a tuple/list like (m_llp, channel)."
#             )

#         # Select events matching both channel and LLP mass.
#         return (
#             (df["m_llp"] == target_mass[0])
#             &
#             (df["channel"] == target_mass[1])
#         ).to_numpy(dtype=bool)

#     # Single-mass benchmarks are selected only with the LLP mass.
#     return (df["m_llp"] == target_mass).to_numpy(dtype=bool)


# def ctau_mask_for_scan(df, target_ctau, ctau_cols=("ctau", "llp_ctau", "ctau_llp")):
#     """
#     Build a boolean mask selecting the requested lifetime point.

#     This helper is used before scanning validity boundaries. It supports
#     several possible column names for the LLP lifetime because different
#     dataframes may use slightly different naming conventions.

#     Parameters
#     ----------
#     df : pandas.DataFrame
#         Standalone dataframe containing a lifetime column.

#     target_ctau : str or float
#         Lifetime point to select.

#         Accepted values:
#           - "ALL" to keep all events,
#           - a numerical cTau value to select one lifetime point.

#     ctau_cols : tuple[str, ...], default=("ctau", "llp_ctau", "ctau_llp")
#         Candidate column names that may contain the lifetime value.

#     Returns
#     -------
#     numpy.ndarray
#         Boolean mask with the same length as df.

#     Raises
#     ------
#     KeyError
#         If target_ctau is not "ALL" and none of the candidate lifetime columns
#         exist in the dataframe.
#     """

#     # Keep all events when no specific lifetime point is requested.
#     if target_ctau == "ALL":
#         return np.ones(len(df), dtype=bool)

#     # Try each possible cTau column name and use the first one found.
#     for col in ctau_cols:
#         if col in df.columns:
#             return (df[col] == target_ctau).to_numpy(dtype=bool)

#     # If a specific lifetime was requested but no lifetime column exists,
#     # fail explicitly instead of silently returning a wrong mask.
#     raise KeyError(
#         f"target_ctau={target_ctau} demandé, mais aucune colonne ctau trouvée "
#         f"parmi {ctau_cols}."
#     )


# def auto_log_grid(values, n_grid=35, q_low=0.2, q_high=99.8, extra_values=None):
#     """
#     Build a robust logarithmic scan grid from a set of positive values.

#     This helper is used to define candidate boundary values for Lxy/Lz scans.
#     The grid is built from the data distribution itself, while avoiding extreme
#     outliers through percentile cuts.

#     Parameters
#     ----------
#     values : array-like
#         Input values used to define the scan range.
#         Only finite and strictly positive values are kept.

#     n_grid : int, default=35
#         Number of logarithmically spaced points generated between the lower and
#         upper scan bounds.

#     q_low : float, default=0.2
#         Lower percentile used to define the lower edge of the scan range.

#     q_high : float, default=99.8
#         Upper percentile used to define the upper edge of the scan range.

#     extra_values : array-like, optional
#         Additional physically motivated values to force into the grid.
#         Example: [0.1, 1.0, 10.0, 100.0].

#     Returns
#     -------
#     numpy.ndarray
#         Sorted array of positive finite grid values.

#     Raises
#     ------
#     ValueError
#         If there are not enough positive finite input values, or if the final
#         grid contains fewer than two valid points.
#     """
    
#     values = np.asarray(values, dtype=float)

#     # Keep only finite and strictly positive values
#     # because the grid is logarithmic.
#     values = values[np.isfinite(values) & (values > 0)]

#     # A logarithmic grid is not meaningful with too few valid values.
#     if len(values) < 5:
#         raise ValueError("Not enough positive finite values to build a scan grid.")

#     # ------------------------------------------------------------------
#     # Define a robust scan range using percentiles.
#     # ------------------------------------------------------------------
#     # This avoids letting a few extreme outliers fully determine the grid.
#     lo = np.percentile(values, q_low)
#     hi = np.percentile(values, q_high)

#     # Slightly expand the percentile-based range, while keeping it bounded
#     # by the actual data range.
#     lo = max(lo, np.min(values) * 0.5)
#     hi = min(hi, np.max(values) * 1.5)

#     # Fallback protection in case the percentile range is invalid.
#     if lo <= 0 or hi <= lo:
#         lo = np.min(values)
#         hi = np.max(values)

#     # Build the logarithmic grid.
#     grid = np.geomspace(lo, hi, n_grid)

#     # ------------------------------------------------------------------
#     # Add optional hand-picked values.
#     # ------------------------------------------------------------------
#     # These values are useful if you want to guarantee that physically
#     # meaningful boundaries such as 1 m, 10 m or 100 m are tested.
#     if extra_values is not None:
#         extra_values = np.asarray(extra_values, dtype=float)
#         extra_values = extra_values[np.isfinite(extra_values) & (extra_values > 0)]
#         grid = np.concatenate([grid, extra_values])

#     # ------------------------------------------------------------------
#     # Clean and sort the final grid.
#     # ------------------------------------------------------------------
#     # np.unique removes duplicates, which can appear if extra_values overlap
#     # with the automatically generated grid.
#     grid = np.unique(grid)
#     grid = grid[(grid > 0) & np.isfinite(grid)]
#     grid.sort()

#     # The scan needs at least two values to define min/max candidates.
#     if len(grid) < 2:
#         raise ValueError("Grid has less than 2 valid values.")

#     return grid


# def closest_log_value(grid, value):
#     grid = np.asarray(grid, dtype=float)

#     if value <= 0:
#         return float(grid[0])

#     return float(grid[np.argmin(np.abs(np.log10(grid) - np.log10(value)))])


# def scan_validity_boundaries_global(
#     sel,
#     target_mass,
#     target_ctau,
#     df_standalone,
#     eta_cut=1.3,
#     target_values=(1.0,),
#     n_grid=35,
#     n_starts=25,
#     max_rounds=5,
#     min_events=1000,
#     min_region_events=50,
#     beta=0.5,
#     random_state=42,
#     grid_overrides=None,
# ):
#     """
#     Scan global validity boundaries in the LLP1/LLP2 kinematic space.

#     The goal is to find global lower/upper cuts on Lz/Lxy variables that select
#     as many target-validity events as possible while keeping enough statistics.

#     The scan considers four eta-region combinations:

#         BL_barrel_barrel : LLP1 barrel-like / LLP2 barrel-like
#         BR_endcap_barrel : LLP1 endcap-like / LLP2 barrel-like
#         TL_barrel_endcap : LLP1 barrel-like / LLP2 endcap-like
#         TR_endcap_endcap : LLP1 endcap-like / LLP2 endcap-like

#     Current coordinate convention used by this function:

#         if LLP is barrel-like, i.e. |eta| < eta_cut:
#             use |Lz|

#         if LLP is endcap-like, i.e. |eta| >= eta_cut:
#             use Lxy

#     WARNING
#     -------
#     This convention is the opposite of the one used in the previous heatmap
#     plotting function if you defined barrel-like as Lxy and endcap-like as Lz.
#     Keep this only if that inversion is intentional.

#     The scanned selection mask is:

#         selected =
#             llp1_upper
#             &
#             llp2_upper
#             &
#             (llp1_lower | llp2_lower)

#     Meaning:
#         - both LLPs must be below their corresponding upper boundary,
#         - at least one LLP must be above its corresponding lower boundary.

#     The scan optimizes an F-beta score between:
#         - precision: fraction of selected events that are target-validity events,
#         - recall: fraction of all target-validity events recovered by the mask.

#     Parameters
#     ----------
#     sel : str
#         Signal selection name.

#     target_mass : str, float or tuple
#         Mass point to scan.
#         Use "ALL" to scan all masses together.

#     target_ctau : str or float
#         Lifetime point to scan.
#         Use "ALL" to scan all lifetimes together.

#     df_standalone : pandas.DataFrame
#         Standalone dataframe containing LLP kinematics and the "isValid" column.

#     eta_cut : float, default=1.3
#         Eta threshold used to split events into barrel-like and endcap-like
#         regions.

#     target_values : tuple[float], default=(1.0,)
#         isValid values considered as the target class.
#         Example:
#             (1.0,) selects valid events only.
#             (1.0, 0.5) selects valid + medium events.

#     n_grid : int, default=35
#         Number of automatically generated logarithmic scan values per variable.

#     n_starts : int, default=25
#         Number of starting points used for the coordinate-descent scan.

#     max_rounds : int, default=5
#         Maximum number of coordinate-descent passes per starting point.

#     min_events : int, default=1000
#         Minimum number of selected events required for a candidate boundary set.

#     min_region_events : int, default=50
#         Minimum number of selected events required in each populated eta-region.

#     beta : float, default=0.5
#         F-beta parameter.
#         beta < 1 favors precision.
#         beta > 1 favors recall.

#     random_state : int, default=42
#         Random seed used to generate random starting points.

#     grid_overrides : dict, optional
#         Optional manual scan grids.
#         Example:
#             {
#                 "lz1": np.array([...]),
#                 "lz2": np.array([...]),
#                 "lxy1": np.array([...]),
#                 "lxy2": np.array([...]),
#             }

#     Returns
#     -------
#     best : pandas.Series
#         Best boundary set and associated metrics.

#     trials : pandas.DataFrame
#         Best result obtained from each restart, sorted by score.

#     best_region_df : pandas.DataFrame
#         Region-level statistics for the best boundary set.
#     """

#     required_cols = [
#         "llp1_eta", "llp1_Lz", "llp1_Lxy",
#         "llp2_eta", "llp2_Lz", "llp2_Lxy",
#         "isValid",
#     ]

#     missing = [c for c in required_cols if c not in df_standalone.columns]
#     if missing:
#         raise KeyError(f"Missing columns in df_standalone: {missing}")

#     df = df_standalone.copy()

#     mass_mask = mass_mask_for_scan(df, sel, target_mass)
#     ctau_mask = ctau_mask_for_scan(df, target_ctau)

#     positive_mask = (
#         (df["llp1_Lz"].abs().to_numpy() > 0)
#         &
#         (df["llp1_Lxy"].to_numpy() > 0)
#         &
#         (df["llp2_Lz"].abs().to_numpy() > 0)
#         &
#         (df["llp2_Lxy"].to_numpy() > 0)
#     )

#     common_mask = mass_mask & ctau_mask & positive_mask

#     d = df.loc[common_mask].copy()

#     if len(d) == 0:
#         raise RuntimeError("No event left after mass/ctau/positive masks.")

#     eta1 = d["llp1_eta"].abs().to_numpy()
#     eta2 = d["llp2_eta"].abs().to_numpy()

#     b1 = eta1 < eta_cut
#     b2 = eta2 < eta_cut

#     Lz1 = d["llp1_Lz"].abs().to_numpy(dtype=float)
#     Lz2 = d["llp2_Lz"].abs().to_numpy(dtype=float)

#     Lxy1 = d["llp1_Lxy"].to_numpy(dtype=float)
#     Lxy2 = d["llp2_Lxy"].to_numpy(dtype=float)

#     valid_values = d["isValid"].to_numpy(dtype=float)
#     target_values = np.asarray(target_values, dtype=float)
#     target = np.isin(valid_values, target_values)

#     n_total = len(d)
#     n_target_total = int(target.sum())

#     if n_target_total == 0:
#         raise RuntimeError(f"No event with isValid in {target_values}.")

#     regions = {
#         "BL_barrel_barrel": b1 & b2,
#         "BR_endcap_barrel": (~b1) & b2,
#         "TL_barrel_endcap": b1 & (~b2),
#         "TR_endcap_endcap": (~b1) & (~b2),
#     }

#     extra_values = np.array([
#         1e-6, 1e-5, 1e-4, 1e-3, 1e-2,
#         0.03, 0.1, 0.3,
#         1.0, 3.0, 10.0, 30.0,
#         100.0, 300.0, 1000.0,
#         3000.0, 1e4, 1e5,
#     ])

#     if grid_overrides is None:
#         grid_overrides = {}

#     values_for_grid = {
#         "lz1": Lz1[b1],
#         "lz2": Lz2[b2],
#         "lxy1": Lxy1[~b1],
#         "lxy2": Lxy2[~b2],
#     }

#     grids = {}

#     for name, values in values_for_grid.items():
#         if name in grid_overrides:
#             grid = np.asarray(grid_overrides[name], dtype=float)
#             grid = grid[np.isfinite(grid) & (grid > 0)]
#             grid = np.unique(grid)
#             grid.sort()
#         else:
#             grid = auto_log_grid(
#                 values,
#                 n_grid=n_grid,
#                 extra_values=extra_values,
#             )

#         if len(grid) < 2:
#             raise ValueError(f"Grid for {name} has less than 2 points.")

#         grids[name] = grid

#     bases = ["lz1", "lz2", "lxy1", "lxy2"]

#     param_names = []
#     for base in bases:
#         param_names.append(f"{base}_min")
#         param_names.append(f"{base}_max")

#     def evaluate(params):
#         for base in bases:
#             if params[f"{base}_min"] >= params[f"{base}_max"]:
#                 return -np.inf, None, None

#         llp1_upper = np.where(
#             b1,
#             Lz1 < params["lz1_max"],
#             Lxy1 < params["lxy1_max"],
#         )

#         llp2_upper = np.where(
#             b2,
#             Lz2 < params["lz2_max"],
#             Lxy2 < params["lxy2_max"],
#         )

#         llp1_lower = np.where(
#             b1,
#             Lz1 > params["lz1_min"],
#             Lxy1 > params["lxy1_min"],
#         )

#         llp2_lower = np.where(
#             b2,
#             Lz2 > params["lz2_min"],
#             Lxy2 > params["lxy2_min"],
#         )

#         selected = llp1_upper & llp2_upper & (llp1_lower | llp2_lower)

#         n_selected = int(selected.sum())

#         if n_selected < min_events:
#             return -np.inf, None, None

#         n_target_selected = int((selected & target).sum())

#         if n_target_selected == 0:
#             return -np.inf, None, None

#         precision = n_target_selected / n_selected
#         recall = n_target_selected / n_target_total

#         if precision <= 0 or recall <= 0:
#             score = -np.inf
#         else:
#             score = (
#                 (1.0 + beta**2)
#                 * precision
#                 * recall
#                 / ((beta**2 * precision) + recall)
#             )

#         region_rows = []

#         for region_name, region_mask in regions.items():
#             n_region_total = int(region_mask.sum())
#             n_region_selected = int((selected & region_mask).sum())
#             n_region_target = int((selected & region_mask & target).sum())

#             if n_region_selected > 0:
#                 region_precision = n_region_target / n_region_selected
#             else:
#                 region_precision = 0.0

#             if n_region_total >= min_region_events:
#                 if n_region_selected < min_region_events:
#                     return -np.inf, None, None

#             region_rows.append({
#                 "region": region_name,
#                 "N_region_total": n_region_total,
#                 "N_region_selected": n_region_selected,
#                 "N_region_valid_selected": n_region_target,
#                 "valid_frac_region": region_precision,
#             })

#         row = dict(params)
#         row.update({
#             "score": score,
#             "valid_frac_selected": precision,
#             "valid_recall_selected": recall,
#             "N_total": n_total,
#             "N_valid_total": n_target_total,
#             "N_selected": n_selected,
#             "N_valid_selected": n_target_selected,
#             "selected_frac_total": n_selected / n_total,
#         })

#         return score, row, pd.DataFrame(region_rows)

#     rng = np.random.default_rng(random_state)

#     starts = []

#     # Start proche de ton intuition visuelle : min ~ 1, max ~ 100
#     p0 = {}
#     for base in bases:
#         p0[f"{base}_min"] = closest_log_value(grids[base], 1.0)
#         p0[f"{base}_max"] = closest_log_value(grids[base], 100.0)

#         if p0[f"{base}_min"] >= p0[f"{base}_max"]:
#             p0[f"{base}_min"] = float(grids[base][0])
#             p0[f"{base}_max"] = float(grids[base][-1])

#     starts.append(p0)

#     # Start très large
#     p_wide = {}
#     for base in bases:
#         p_wide[f"{base}_min"] = float(grids[base][0])
#         p_wide[f"{base}_max"] = float(grids[base][-1])

#     starts.append(p_wide)

#     # Random starts
#     while len(starts) < n_starts:
#         p = {}

#         for base in bases:
#             grid = grids[base]

#             i_min = rng.integers(0, len(grid) - 1)
#             i_max = rng.integers(i_min + 1, len(grid))

#             p[f"{base}_min"] = float(grid[i_min])
#             p[f"{base}_max"] = float(grid[i_max])

#         starts.append(p)

#     all_best_rows = []
#     best_score = -np.inf
#     best_params = None
#     best_row = None
#     best_region_df = None

#     for i_start, start_params in enumerate(starts):
#         current = dict(start_params)
#         current_score, current_row, current_region_df = evaluate(current)

#         for _ in range(max_rounds):
#             improved = False

#             for param_name in param_names:
#                 base = param_name.rsplit("_", 1)[0]

#                 for value in grids[base]:
#                     trial = dict(current)
#                     trial[param_name] = float(value)

#                     score, row, region_df = evaluate(trial)

#                     if score > current_score:
#                         current = trial
#                         current_score = score
#                         current_row = row
#                         current_region_df = region_df
#                         improved = True

#             if not improved:
#                 break

#         if current_row is not None:
#             current_row["restart"] = i_start
#             all_best_rows.append(current_row)

#             if current_score > best_score:
#                 best_score = current_score
#                 best_params = dict(current)
#                 best_row = dict(current_row)
#                 best_region_df = current_region_df.copy()

#     if best_row is None:
#         raise RuntimeError(
#             "No valid boundary found. Try lowering min_events/min_region_events "
#             "or increasing n_grid/n_starts."
#         )

#     trials = pd.DataFrame(all_best_rows)
#     trials = trials.sort_values("score", ascending=False).reset_index(drop=True)

#     best = pd.Series(best_row)

#     return best, trials, best_region_df

# def scan_validity_boundary_sensitivity(
#     scan_function,
#     sel,
#     target_mass,
#     target_ctau,
#     df_standalone,
#     eta_cut=1.3,
#     betas=(0.2, 0.3, 0.5, 0.7, 1.0),
#     min_events_values=(500, 1000, 2000, 5000),
#     seeds=(1, 2, 3, 4, 5),
#     n_grid=45,
#     n_starts=40,
#     max_rounds=6,
#     min_region_events=50,
# ):
#     rows = []

#     for beta in betas:
#         for min_events in min_events_values:
#             for seed in seeds:
#                 best, trials, region_df = scan_function(
#                     sel=sel,
#                     target_mass=target_mass,
#                     target_ctau=target_ctau,
#                     df_standalone=df_standalone,
#                     eta_cut=eta_cut,
#                     target_values=(1.0,),
#                     n_grid=n_grid,
#                     n_starts=n_starts,
#                     max_rounds=max_rounds,
#                     min_events=min_events,
#                     min_region_events=min_region_events,
#                     beta=beta,
#                     random_state=seed,
#                 )

#                 row = best.to_dict()
#                 row["beta"] = beta
#                 row["min_events"] = min_events
#                 row["seed"] = seed

#                 rows.append(row)

#     out = pd.DataFrame(rows)

#     boundary_cols = [
#         "lz1_min", "lz1_max",
#         "lz2_min", "lz2_max",
#         "lxy1_min", "lxy1_max",
#         "lxy2_min", "lxy2_max",
#     ]

#     metric_cols = [
#         "score",
#         "valid_frac_selected",
#         "valid_recall_selected",
#         "N_selected",
#         "N_valid_selected",
#     ]

#     return out[["beta", "min_events", "seed"] + boundary_cols + metric_cols]