from __future__ import annotations

"""
High-level plotting orchestration for SuMo-versus-ATLAS comparisons.

This module coordinates the specialised plotting helpers located in:

- ``plotting.atlas_curves`` for ATLAS/HEPData curves and uncertainty bands;
- ``plotting.benchmark_utils`` for benchmark-specific filtering;
- ``plotting.legends`` for deduplicated legends;
- ``plotting.overlays`` for ntuple and BDT limit points.

Four public functions are provided:

``plot_fig``
    Build the compact benchmark-level comparison figure. Depending on the
    benchmark, the figure contains one, two or three panels.

``make_fig_multi``
    Configure one benchmark-level panel from ``PLOT_CONFIG`` and delegate the
    actual ATLAS and SuMo drawing to lower-level helpers.

``plot_fig_by_mass_with_band``
    Build a grid with one panel per physical mass point. In standalone mode,
    this function also aggregates the event-level DataFrames returned by the
    ATLAS comparison routine and saves them for applicability studies.

``make_fig_one_mass_with_band``
    Resolve the correct HEPData figure, styles and labels for one mass point,
    draw the ATLAS/reference/BDT comparison and return any event-level
    applicability information.

Supported benchmark families
----------------------------
ZALP
    One scalar ALP mass per curve.

HZZd
    Mass points represented by ``(m_H, m_Zd)``.

ZH
    Mass points represented by ``(m_phi, m_S)`` and distributed over three
    configured HEPData figures.

HSS
    Mass points represented by ``(m_phi, m_S)`` and distributed over three
    configured HEPData figures.

HChiChi
    Standalone points represented by ``(m_chi, channel)``. The supported
    channels are ``tautaunu``, ``bb`` and ``cbs``.

Maintenance notes
-----------------
The HEPData directory is currently hard-coded to
``/eos/user/a/agredelu/Data`` in ``make_fig_multi`` and
``make_fig_one_mass_with_band``. Moving this path into the central pipeline
configuration would make the module portable outside the original CERN
environment.

The module preserves the original scientific control flow. Comments and
docstrings explain the benchmark routing, but no physics definitions or plot
selection rules are changed.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sys
from config.default import PipelineConfig

# Add the repository root to sys.path when the script is launched directly.
# This allows imports such as ``pipeline.*`` and ``config.*`` to work without
# installing the project as a Python package.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.plot_config import PLOT_CONFIG
from plotting.atlas_curves import (
    make_atlas_figure_from_csv_byMass,
    make_atlas_figure_from_csv_multi,
)
from plotting.benchmark_utils import (
    filter_chichi_dict_by_channel,
    filter_dict,
)
from plotting.legends import (
    add_combined_legend_bymass,
    add_combined_legend_simple,
)
from plotting.overlays import (
    overlay_estimated_points,
    overlay_estimated_points_no_bands,
    overlay_estimated_points_with_bands,
)

# =============================================================================
# Benchmark-level comparison figures
# =============================================================================

def plot_fig(
    sel,
    base_dir,
    data_real_tf,
    data_bdt_tf,
    label_real_tf="Real_TF",
    label_bdt_tf="BDT_TF",
    mode_name_ntuple="Ntuple",
    mode_name_bdt="BDT",
    weighted=False,
):
    """
    Build the compact benchmark-level ATLAS, ntuple and BDT comparison figure.
    
    The function selects a benchmark-specific layout and filters the input
    dictionaries to the mass points belonging to each configured HEPData
    figure.
    
    Layout by benchmark
    -------------------
    HZZd
        Two panels corresponding to ``fig18a`` and ``fig18b``.
    
    ZH
        Three panels corresponding to ``fig17b``, ``fig17c`` and ``fig17d``.
    
    HSS
        Three panels corresponding to ``fig12b``, ``fig12c`` and ``fig12d``.
    
    HChiChi
        Three panels corresponding to the ``tautaunu``, ``bb`` and ``cbs``
        decay channels.
    
    ZALP or fallback single-panel selection
        One panel containing all configured masses.
    
    Each panel is built through ``make_fig_multi``. The resulting figure is
    saved at 300 dpi and displayed with ``plt.show``.
    
    Parameters
    ----------
    sel:
        Benchmark or selection name.
    
    base_dir:
        Directory in which the final PNG file is saved.
    
    data_real_tf:
        Dictionary mapping mass keys to reference or ntuple limit points.
    
    data_bdt_tf:
        Dictionary mapping mass keys to BDT limit points.
    
    label_real_tf:
        Legend label associated with the reference points.
    
    label_bdt_tf:
        Legend label associated with the BDT points.
    
    mode_name_ntuple:
        Readable name of the reference calculation shown in titles and
        legends.
    
    mode_name_bdt:
        Readable name of the surrogate-model calculation shown in
        subplot titles.
    
    weighted:
        Flag inserted into the output filename so nominal and weighted outputs
        can coexist.
    
    Notes
    -----
    Mass keys must follow the same representation as the corresponding
    ``PLOT_CONFIG`` entries. For example, ZH/HSS/HZZd generally use two-element
    tuples, whereas ZALP uses scalar masses.
    """

    # ------------------------------------------------------------------
    # HZZd: split the configured points between ATLAS figures 18a/18b
    # ------------------------------------------------------------------
    if "HZZd" in sel:
        fig1_keys = set(PLOT_CONFIG["HZZd"]["file_map"]["fig18a"]["style_by_mass"].keys())
        fig2_keys = set(PLOT_CONFIG["HZZd"]["file_map"]["fig18b"]["style_by_mass"].keys())

        data_real_tf_fig1   = filter_dict(data_real_tf, fig1_keys)
        data_bdt_tf_fig1    = filter_dict(data_bdt_tf, fig1_keys)

        data_real_tf_fig2   = filter_dict(data_real_tf, fig2_keys)
        data_bdt_tf_fig2    = filter_dict(data_bdt_tf, fig2_keys)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        file_name1_left = make_fig_multi(
            axes[0],
            data_real_tf_fig1,
            data_bdt_tf_fig1,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=1
        )

        file_name2_left = make_fig_multi(
            axes[1],
            data_real_tf_fig2,
            data_bdt_tf_fig2,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=2
        )

        axes[0].set_title(f"{file_name1_left} - {mode_name_ntuple} vs {mode_name_bdt}")
        axes[1].set_title(f"{file_name2_left} - {mode_name_ntuple} vs {mode_name_bdt}")

        fig.tight_layout()
        out_path = f"{base_dir}/Plot_with_real_and_bdt_estimation_HZZd_{weighted=}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.show()

        print("OK -> ", out_path)

    # ------------------------------------------------------------------
    # ZH: build one panel for each configured HEPData figure
    # ------------------------------------------------------------------
    elif "ZH" in sel:
        fig1_keys = set(PLOT_CONFIG["ZH"]["file_map"]["fig17b"]["style_by_mass"].keys())
        fig2_keys = set(PLOT_CONFIG["ZH"]["file_map"]["fig17c"]["style_by_mass"].keys())
        fig3_keys = set(PLOT_CONFIG["ZH"]["file_map"]["fig17d"]["style_by_mass"].keys())

        data_real_tf_fig1   = filter_dict(data_real_tf, fig1_keys)
        data_bdt_tf_fig1    = filter_dict(data_bdt_tf, fig1_keys)

        data_real_tf_fig2   = filter_dict(data_real_tf, fig2_keys)
        data_bdt_tf_fig2    = filter_dict(data_bdt_tf, fig2_keys)

        data_real_tf_fig3   = filter_dict(data_real_tf, fig3_keys)
        data_bdt_tf_fig3    = filter_dict(data_bdt_tf, fig3_keys)

        fig, axes = plt.subplots(1, 3, figsize=(21, 5))

        file_name1_left = make_fig_multi(
            axes[0],
            data_real_tf_fig1,
            data_bdt_tf_fig1,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=1
        )

        file_name2_left = make_fig_multi(
            axes[1],
            data_real_tf_fig2,
            data_bdt_tf_fig2,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=2
        )

        file_name3_left = make_fig_multi(
            axes[2],
            data_real_tf_fig3,
            data_bdt_tf_fig3,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=3
        )

        axes[0].set_title(f"{file_name1_left} - {mode_name_ntuple} vs {mode_name_bdt}")
        axes[1].set_title(f"{file_name2_left} - {mode_name_ntuple} vs {mode_name_bdt}")
        axes[2].set_title(f"{file_name3_left} - {mode_name_ntuple} vs {mode_name_bdt}")

        fig.tight_layout()
        out_path = f"{base_dir}/Plot_with_real_and_bdt_estimation_ZH_{weighted=}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.show()

        print("OK -> ", out_path)

    # ------------------------------------------------------------------
    # HSS: split the mass grid across figures 12b, 12c and 12d
    # ------------------------------------------------------------------
    elif "HSS" in sel:
        fig1_keys = set(PLOT_CONFIG["HSS"]["file_map"]["fig12b"]["style_by_mass"].keys())
        fig2_keys = set(PLOT_CONFIG["HSS"]["file_map"]["fig12c"]["style_by_mass"].keys())
        fig3_keys = set(PLOT_CONFIG["HSS"]["file_map"]["fig12d"]["style_by_mass"].keys())

        data_real_tf_fig1   = filter_dict(data_real_tf, fig1_keys)
        data_bdt_tf_fig1    = filter_dict(data_bdt_tf, fig1_keys)

        data_real_tf_fig2   = filter_dict(data_real_tf, fig2_keys)
        data_bdt_tf_fig2    = filter_dict(data_bdt_tf, fig2_keys)

        data_real_tf_fig3   = filter_dict(data_real_tf, fig3_keys)
        data_bdt_tf_fig3    = filter_dict(data_bdt_tf, fig3_keys)

        fig, axes = plt.subplots(1, 3, figsize=(21, 5))

        file_name1_left = make_fig_multi(
            axes[0],
            data_real_tf_fig1,
            data_bdt_tf_fig1,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=1
        )

        file_name2_left = make_fig_multi(
            axes[1],
            data_real_tf_fig2,
            data_bdt_tf_fig2,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=2
        )

        file_name3_left = make_fig_multi(
            axes[2],
            data_real_tf_fig3,
            data_bdt_tf_fig3,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=3
        )

        axes[0].set_title(f"{file_name1_left} - {mode_name_ntuple} vs {mode_name_bdt}")
        axes[1].set_title(f"{file_name2_left} - {mode_name_ntuple} vs {mode_name_bdt}")
        axes[2].set_title(f"{file_name3_left} - {mode_name_ntuple} vs {mode_name_bdt}")

        fig.tight_layout()
        out_path = f"{base_dir}/Plot_with_real_and_bdt_estimation_HSS_{weighted=}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.show()

        print("OK -> ", out_path)

    # ------------------------------------------------------------------
    # HChiChi: separate points by decay channel before plotting
    # ------------------------------------------------------------------
    elif "HChiChi" in sel:

        data_real_tf_tau = filter_chichi_dict_by_channel(data_real_tf, "tautaunu")
        data_bdt_tf_tau  = filter_chichi_dict_by_channel(data_bdt_tf, "tautaunu")

        data_real_tf_bb  = filter_chichi_dict_by_channel(data_real_tf, "bb")
        data_bdt_tf_bb   = filter_chichi_dict_by_channel(data_bdt_tf, "bb")

        data_real_tf_cbs = filter_chichi_dict_by_channel(data_real_tf, "cbs")
        data_bdt_tf_cbs  = filter_chichi_dict_by_channel(data_bdt_tf, "cbs")

        fig, axes = plt.subplots(1, 3, figsize=(21, 5))

        file_name_tau_left = make_fig_multi(
            axes[0],
            data_real_tf_tau,
            data_bdt_tf_tau,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=1
        )

        file_name_bb_left = make_fig_multi(
            axes[1],
            data_real_tf_bb,
            data_bdt_tf_bb,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=2
        )

        file_name_cbs_left = make_fig_multi(
            axes[2],
            data_real_tf_cbs,
            data_bdt_tf_cbs,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple,
            file_key=3
        )

        axes[0].set_title(f"{file_name_tau_left} - {mode_name_ntuple} vs {mode_name_bdt}")
        axes[1].set_title(f"{file_name_bb_left} - {mode_name_ntuple} vs {mode_name_bdt}")
        axes[2].set_title(f"{file_name_cbs_left} - {mode_name_ntuple} vs {mode_name_bdt}")

        fig.tight_layout()
        out_path = f"{base_dir}/Plot_with_real_and_bdt_estimation_Chi_{weighted=}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.show()

        print("OK -> ", out_path)

    # ------------------------------------------------------------------
    # Single-panel fallback, used by the ZALP benchmark
    # ------------------------------------------------------------------
    else:
        fig, axes = plt.subplots(1, 1, figsize=(7, 5))

        file_name_left = make_fig_multi(
            axes,
            data_real_tf,
            data_bdt_tf,
            label1=label_real_tf,
            label2=label_bdt_tf,
            sel=sel,
            mode=mode_name_ntuple
        )

        axes.set_title(f"{file_name_left} - {mode_name_ntuple} vs {mode_name_bdt}")

        fig.tight_layout()
        out_path = f"{base_dir}/Plot_with_real_and_bdt_estimation_ZALP_{weighted=}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.show()

        print("OK -> ", out_path)

def make_fig_multi(ax, data1, data2, label1, label2, sel, mode, file_key=None):
    """
    Configure and draw one benchmark-level comparison panel.
    
    The function translates ``sel`` and ``file_key`` into one concrete
    ``PLOT_CONFIG`` entry. It resolves:
    
    - the main HEPData CSV filename;
    - the mass-specific uncertainty-band files;
    - line and marker styles;
    - the legend title;
    - x- and y-axis labels.
    
    It then delegates the actual rendering to three lower-level helpers:
    
    1. ``make_atlas_figure_from_csv_multi`` draws ATLAS curves and bands;
    2. ``overlay_estimated_points`` adds reference and BDT points;
    3. ``add_combined_legend_simple`` builds the final legend.
    
    Parameters
    ----------
    ax:
        Matplotlib axis receiving the panel.
    
    data1:
        Reference or ntuple limit points grouped by mass.
    
    data2:
        BDT limit points grouped by mass.
    
    label1, label2:
        Labels associated with the two point collections.
    
    sel:
        Signal benchmark name.
    
    mode:
        Reference calculation mode shown in the legend.
    
    file_key:
        Integer selector used when a benchmark is split across several
        HEPData figures or decay channels.
    
    Returns
    -------
    str
        HEPData base filename used for the panel.
    
    Raises
    ------
    ValueError
        If the benchmark is unknown or ``file_key`` is invalid.
    """

    # Directory containing the HEPData CSV files.
    hepdata_dir  = PipelineConfig.hepdata_dir 

    # Resolve the benchmark-specific HEPData and style configuration.
    if "ZALP" in sel:
        cfg = PLOT_CONFIG["ZALP"]

        file_name = "HEPData-ins2905251-v1-fig_15b"
        Styles = cfg["styles"]
        mass_style = cfg["style_by_mass"]
        band_file_by_mass = cfg["band_file_by_mass"]
        legend_title = cfg["legend_title"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = cfg["y_axis"]

    elif "ZH" in sel:
        cfg = PLOT_CONFIG["ZH"]

        if file_key == 1:
            channel_key = "fig17b"
        elif file_key == 2:
            channel_key = "fig17c"
        elif file_key == 3:
            channel_key = "fig17d"
        else:
            raise ValueError("Pour ZH, file_key doit valoir 1, 2 ou 3.")

        channel_info = cfg["file_map"][channel_key]

        file_name = channel_info["file_name"]
        Styles = channel_info["styles"]
        mass_style = channel_info["style_by_mass"]
        band_file_by_mass = channel_info["band_file_by_mass"]
        legend_title = channel_info["decay_label"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = cfg["y_axis"]

    elif "HSS" in sel:
        cfg = PLOT_CONFIG["HSS"]

        if file_key == 1:
            channel_key = "fig12b"
        elif file_key == 2:
            channel_key = "fig12c"
        elif file_key == 3:
            channel_key = "fig12d"
        else:
            raise ValueError("Pour HSS, file_key doit valoir 1, 2 ou 3.")

        channel_info = cfg["file_map"][channel_key]

        file_name = channel_info["file_name"]
        Styles = channel_info["styles"]
        mass_style = channel_info["style_by_mass"]
        band_file_by_mass = channel_info["band_file_by_mass"]
        legend_title = channel_info["decay_label"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = channel_info["y_axis"]

    elif "HZZd" in sel:
        cfg = PLOT_CONFIG["HZZd"]

        if file_key == 1:
            channel_key = "fig18a"
        elif file_key == 2:
            channel_key = "fig18b"
        else:
            raise ValueError("Pour HZZd, file_key doit valoir 1 ou 2.")

        channel_info = cfg["file_map"][channel_key]

        file_name = channel_info["file_name"]
        Styles = channel_info["styles"]
        mass_style = channel_info["style_by_mass"]
        band_file_by_mass = channel_info["band_file_by_mass"]
        legend_title = cfg["legend_title"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = cfg["y_axis"]

    elif "HChiChi" in sel:
        cfg = PLOT_CONFIG["HChiChi"]

        if file_key == 1:
            channel_key = "tautaunu"
        elif file_key == 2:
            channel_key = "bb"
        elif file_key == 3:
            channel_key = "cbs"
        else:
            raise ValueError("Pour HChiChi, file_key doit valoir 1, 2 ou 3.")

        channel_info = cfg["file_map"][channel_key]

        file_name = channel_info["file_name"]
        Styles = channel_info["styles"]
        mass_style = channel_info["style_by_mass"]
        band_file_by_mass = channel_info["band_file_by_mass"]
        legend_title = channel_info["decay_label"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = cfg["y_axis"]

    else:
        raise ValueError(f"sel non reconnu : {sel}")

    csv_path = Path(f"{hepdata_dir }/{file_name}.csv")

    # Draw the official ATLAS observed curves and expected bands.
    make_atlas_figure_from_csv_multi(
        sel,
        ax,
        csv_path,
        file_name,
        Styles,
        band_file_by_mass,
        x_axis_label,
        y_axis_label,
        mode
    )

    # Overlay reference/ntuple points as open squares.
    overlay_estimated_points(
        ax,
        data1,
        marker="s",
        label=label1,
        style_by_mass=mass_style
    )

    # Overlay BDT points as open stars.
    overlay_estimated_points(
        ax,
        data2,
        marker="*",
        label=label2,
        style_by_mass=mass_style
    )

    # Merge HEPData and manually defined marker explanations.
    add_combined_legend_simple(ax, legend_title, mode)

    return file_name

# =============================================================================
# One-panel-per-mass plotting workflow
# =============================================================================

def plot_fig_by_mass_with_band(
    sel,
    base_dir,
    data_real_tf=None,
    data_bdt_tf=None,
    label_real_tf="Ntuples",
    label_bdt_tf="BDT",
    standalone=False,
    df_all_pythia=None,
    weighted=False,
):
    """
    Build one ATLAS/reference/BDT comparison panel per physical mass point.
    
    The function creates a benchmark-specific grid and calls
    ``make_fig_one_mass_with_band`` for every mass point.
    
    Grid logic
    ----------
    HZZd
        Fixed 2x4 grid.
    
    ZH and HSS
        Four columns and as many rows as required.
    
    HChiChi
        Three columns. This branch requires ``standalone=True`` and sorts
        points by channel then mass.
    
    ZALP or another scalar-mass selection
        One row with one column per mass.
    
    In standalone mode, each panel may return an event-level DataFrame
    augmented with ATLAS and SuMo limit metrics. All returned DataFrames are
    concatenated and saved as:
    
    ``Kinematics_dataframe_<selection>.pkl``
    
    This pickle is later used by the applicability-boundary analysis.
    
    Parameters
    ----------
    sel:
        Benchmark or selection name.
    
    base_dir:
        Directory used for the figure and optional pickle outputs.
    
    data_real_tf:
        Reference or ntuple limit points grouped by mass.
    
    data_bdt_tf:
        BDT limit points grouped by mass.
    
    label_real_tf, label_bdt_tf:
        Labels used for reference and BDT points.
    
    standalone:
        Enable standalone-event matching and DataFrame export.
    
    df_all_pythia:
        Event-level standalone DataFrame passed to the ATLAS comparison
        function.
    
    weighted:
        Flag inserted into the figure filename.
    
    Raises
    ------
    ValueError
        If no points are available, a mass point is absent from
        ``PLOT_CONFIG``, or HChiChi is requested without standalone mode.
    """

    all_valid_dataframes = []

    save_df_path = f"{base_dir}/Kinematics_dataframe_{sel}"
    if "HZZd" in sel:
        points = sorted(set(data_real_tf.keys()) | set(data_bdt_tf.keys()))
        if len(points) == 0:
            raise ValueError("Aucun point HZZd trouvé.")

        fig, axes = plt.subplots(2, 4, figsize=(24, 10), squeeze=False)

        for i, target_point in enumerate(points):
            row = 0 if i < 4 else 1
            col = i % 4
            ax = axes[row, col]

            if standalone:
                make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=target_point,
                    label_bdt_tf=label_bdt_tf,
                    label_real_tf=label_real_tf,
                    standalone=True,
                    df_all_pythia=df_all_pythia,
                    save_df_path=save_df_path,
                    all_valid_dataframes=all_valid_dataframes,
                )
            else:
                 make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=target_point,
                    label_real_tf=label_real_tf,
                    label_bdt_tf=label_bdt_tf,
                    save_df_path=save_df_path,
                )

        fig.tight_layout()
        fig.savefig(
            f"{base_dir}/{label_bdt_tf}_Plot_by_point_with_band_{sel}_{weighted=}.png",
            dpi=300,
            bbox_inches="tight"
        )
        print(f"figure save at : {base_dir}/{label_bdt_tf}_Plot_by_mass_with_band_{sel}_{weighted=}.png")
        plt.show()
    elif "ZH" in sel:
        
        points = sorted(set(data_real_tf.keys()) | set(data_bdt_tf.keys()))
        if len(points) == 0:
            raise ValueError("Aucun point ZH trouvé.")

        ncols = 4
        nrows = math.ceil(len(points) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(24, 5 * nrows), squeeze=False)
        
        for i, target_point in enumerate(points):
            row = i // ncols
            col = i % ncols
            ax = axes[row, col]

            file_key = None

            # Identify which HEPData figure contains this ZH mass point.
            for key, fig_cfg in PLOT_CONFIG["ZH"]["file_map"].items():
                if target_point in fig_cfg["style_by_mass"]:
                    file_key = key
                    break

            if file_key is None:
                if target_point in [(200.0, 80.0), (400.0, 175.0)]:
                    continue
                else:
                    raise ValueError(f"Point ZH non trouvé dans PLOT_CONFIG: {target_point}")

            if standalone:
                make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=target_point,
                    label_bdt_tf=label_bdt_tf,
                    label_real_tf=label_real_tf,
                    file_key=file_key,
                    standalone=True,
                    df_all_pythia=df_all_pythia,
                    save_df_path=save_df_path,
                    all_valid_dataframes=all_valid_dataframes,
                )
            else:
                 make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=target_point,
                    label_real_tf=label_real_tf,
                    label_bdt_tf=label_bdt_tf,
                    file_key=file_key,
                    save_df_path=save_df_path,
                )

        fig.tight_layout()
        fig.savefig(
            f"{base_dir}/{label_bdt_tf}_Plot_by_point_with_band_{sel}_{weighted=}.png",
            dpi=300,
            bbox_inches="tight"
        )
        print(f"figure save at : {base_dir}/{label_bdt_tf}_Plot_by_mass_with_band_{sel}_{weighted=}.png")
        plt.show()

    elif "HSS" in sel:
        
        points = sorted(set(data_real_tf.keys()) | set(data_bdt_tf.keys()))
        if len(points) == 0:
            raise ValueError("Aucun point HSS trouvé.")

        ncols = 4
        nrows = math.ceil(len(points) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(24, 5 * nrows), squeeze=False)
        
        for i, target_point in enumerate(points):
            row = i // ncols
            col = i % ncols
            ax = axes[row, col]

            file_key = None

            # Identify which HEPData figure contains this HSS mass point.
            for key, fig_cfg in PLOT_CONFIG["HSS"]["file_map"].items():
                if target_point in fig_cfg["style_by_mass"]:
                    file_key = key
                    break

            if file_key is None:
                raise ValueError(f"Point HSS non trouvé dans PLOT_CONFIG: {target_point}")

            if standalone:
                make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=target_point,
                    label_bdt_tf=label_bdt_tf,
                    label_real_tf=label_real_tf,
                    file_key=file_key,
                    standalone=True,
                    df_all_pythia=df_all_pythia,
                    save_df_path=save_df_path,
                    all_valid_dataframes=all_valid_dataframes,
                )
            else:
                 make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=target_point,
                    label_real_tf=label_real_tf,
                    label_bdt_tf=label_bdt_tf,
                    file_key=file_key,
                    save_df_path=save_df_path,
                )

        fig.tight_layout()
        fig.savefig(
            f"{base_dir}/{label_bdt_tf}_Plot_by_point_with_band_{sel}_{weighted=}.png",
            dpi=300,
            bbox_inches="tight"
        )
        print(f"figure save at : {base_dir}/{label_bdt_tf}_Plot_by_mass_with_band_{sel}_{weighted=}.png")
        plt.show()
        
    elif "HChiChi" in sel:
        if standalone:
            points = sorted(
                set(data_real_tf.keys()) | set(data_bdt_tf.keys()),
                key=lambda x: (x[1], x[0])
            )
    
            if len(points) == 0:
                raise ValueError("Aucun point HChiChi trouvé.")
    
            ncols = 3
            nrows = math.ceil(len(points) / ncols)
            fig, axes = plt.subplots(nrows, ncols, figsize=(21, 5 * nrows), squeeze=False)
    
            for i, target_point in enumerate(points):
                row = i // ncols
                col = i % ncols
                ax = axes[row, col]
    
                file_key = target_point[1]
    
                make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=target_point,
                    label_bdt_tf=label_bdt_tf,
                    label_real_tf=label_real_tf,
                    file_key=file_key,
                    standalone=True,
                    df_all_pythia=df_all_pythia,
                    save_df_path=save_df_path,
                    all_valid_dataframes=all_valid_dataframes,
                )
        else:
            raise ValueError(f"HChiChi must have standalone=True")
        fig.tight_layout()
        fig.savefig(
            f"{base_dir}/{label_bdt_tf}_Plot_by_point_with_band_{sel}_{weighted=}.png",
            dpi=300,
            bbox_inches="tight"
        )
        print(f"figure save at : {base_dir}/{label_bdt_tf}_Plot_by_point_with_band_{sel}_{weighted=}.png")
        plt.show()
        
    else:
        masses = sorted(set(data_bdt_tf.keys()))

        if len(masses) == 0:
            raise ValueError("Aucune masse trouvée.")

        fig, axes = plt.subplots(1, len(masses), figsize=(6 * len(masses), 5), squeeze=False)
        axes = axes[0]

        for col, mass in enumerate(masses):
            ax = axes[col]

            if standalone:
                make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=mass,
                    label_bdt_tf=label_bdt_tf,
                    label_real_tf=label_real_tf,
                    standalone=True,
                    df_all_pythia=df_all_pythia,
                    save_df_path=save_df_path,
                    all_valid_dataframes=all_valid_dataframes,
                )
            else:
                 _ = make_fig_one_mass_with_band(
                    ax=ax,
                    data_real_tf=data_real_tf,
                    data_bdt_tf=data_bdt_tf,
                    sel=sel,
                    target_mass=mass,
                    label_real_tf=label_real_tf,
                    label_bdt_tf=label_bdt_tf,
                    save_df_path=save_df_path,
                )

        fig.tight_layout()
        fig.savefig(
            f"{base_dir}/{label_bdt_tf}_Plot_by_mass_with_band_{sel}_{weighted=}.png",
            dpi=300,
            bbox_inches="tight"
        )
        print(f"figure save at : {base_dir}/{label_bdt_tf}_Plot_by_mass_with_band_{sel}_{weighted=}.png")

        plt.show()

    if len(all_valid_dataframes) > 0:

        print(len(all_valid_dataframes))

        # Merge all physical points into one event-level table for the
        # applicability-boundary script.
        final_df = pd.concat(
            all_valid_dataframes,
            ignore_index=True
        )

        print(final_df)

        final_df.to_pickle(f"{save_df_path}.pkl")

        print(
            f"[SAVED] {save_df_path}.pkl "
            f"({len(final_df)} events)"
        )

def make_fig_one_mass_with_band(
    ax,
    data_real_tf=None,
    data_bdt_tf=None,
    sel=None,
    target_mass=None,
    label_real_tf="Real",
    label_bdt_tf="BDT",
    file_key=None,
    standalone=False,
    df_all_pythia=None,
    save_df_path=None,
    all_valid_dataframes=None,
):
    """
    Draw the complete comparison for one physical mass point.
    
    This function performs three main tasks:
    
    1. resolve benchmark-specific HEPData files, styles and labels;
    2. draw the ATLAS curve and optionally attach SuMo metrics to standalone
       events;
    3. overlay reference and BDT points, create the legend and set the title.
    
    Benchmark-specific mass handling
    --------------------------------
    ZALP
        ``target_mass`` is a scalar ALP mass.
    
    ZH and HSS
        ``target_mass`` is ``(mediator_mass, scalar_mass)``. ``file_key``
        selects the configured HEPData figure.
    
    HZZd
        ``target_mass`` is ``(m_H, m_Zd)``.
    
    HChiChi
        ``target_mass`` is ``(m_chi, channel)``. The scalar mass is used for
        HEPData/style lookup, while the channel determines the HEPData file.
    
    When ``df_all_pythia`` is supplied, the function calls
    ``make_atlas_figure_from_csv_byMass`` with the BDT points and event-level
    DataFrame. The returned augmented DataFrame is appended to
    ``all_valid_dataframes``.
    
    Parameters
    ----------
    ax:
        Matplotlib axis receiving the panel.
    
    data_real_tf, data_bdt_tf:
        Reference and BDT limit dictionaries.
    
    sel:
        Benchmark name.
    
    target_mass:
        Scalar or tuple identifying the physical mass point.
    
    label_real_tf, label_bdt_tf:
        Legend labels for reference and BDT points.
    
    file_key:
        Figure or channel selector.
    
    standalone:
        Indicate whether the points come from standalone generation.
    
    df_all_pythia:
        Optional event-level standalone DataFrame.
    
    save_df_path:
        Retained for compatibility with the parent workflow.
    
    all_valid_dataframes:
        Mutable list used to collect event-level DataFrames returned by the
        ATLAS comparison helper.
    
    Returns
    -------
    list or None
        The shared ``all_valid_dataframes`` list.
    """

    # Directory containing the HEPData CSV files.
    base_dir  = PipelineConfig.hepdata_dir 

    # Most benchmarks use the same key for HEPData lookup and styling.
    # HChiChi is the exception: its full key contains a decay channel,
    # while HEPData and styles use the scalar chi mass only.
    target_mass_csv = target_mass
    target_mass_style = target_mass

    if "ZALP" in sel:
        cfg = PLOT_CONFIG["ZALP"]

        file_name = "HEPData-ins2905251-v1-fig_15b"
        band_file_by_mass = cfg["band_file_by_mass"]
        Styles = cfg["styles"]
        mass_style = cfg["style_by_mass"]
        legend_title = r"$m_{a}$ GeV"
        x_axis_label = cfg["x_axis"]
        y_axis_label = cfg["y_axis"]
        csv_path = Path(f"{base_dir}/{file_name}.csv")

        point_style = mass_style


    elif "ZH" in sel:
        cfg = PLOT_CONFIG["ZH"]

        if isinstance(file_key, str):
            channel_key = file_key
        elif file_key == 1:
            channel_key = "fig17b"
        elif file_key == 2:
            channel_key = "fig17c"
        elif file_key == 3:
            channel_key = "fig17d"
        else:
            raise ValueError("Pour ZH, file_key doit valoir 'fig17b', 'fig17c', 'fig17d' ou 1, 2, 3.")

        channel_info = cfg["file_map"][channel_key]

        file_name = channel_info["file_name"]
        band_file_by_mass = channel_info["band_file_by_mass"]
        legend_title = channel_info["decay_label"]
        Styles = channel_info["styles"]
        mass_style = channel_info["style_by_mass"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = cfg["y_axis"]
        csv_path = Path(f"{base_dir}/{file_name}.csv")

        point_style = mass_style


    elif "HSS" in sel:
        cfg = PLOT_CONFIG["HSS"]

        if isinstance(file_key, str):
            channel_key = file_key
        elif file_key == 1:
            channel_key = "fig12b"
        elif file_key == 2:
            channel_key = "fig12c"
        elif file_key == 3:
            channel_key = "fig12d"
        else:
            raise ValueError("Pour HSS, file_key doit valoir 'fig12b', 'fig12c', 'fig12d' ou 1, 2, 3.")

        channel_info = cfg["file_map"][channel_key]

        file_name = channel_info["file_name"]
        band_file_by_mass = channel_info["band_file_by_mass"]
        legend_title = channel_info["decay_label"]
        Styles = channel_info["styles"]
        mass_style = channel_info["style_by_mass"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = channel_info["y_axis"]
        csv_path = Path(f"{base_dir}/{file_name}.csv")

        point_style = mass_style


    elif "HChiChi" in sel:
        cfg = PLOT_CONFIG["HChiChi"]

        if not isinstance(target_mass, tuple) or len(target_mass) != 2:
            raise ValueError(
                f"Pour HChiChi, target_mass doit être (mass, channel), reçu : {target_mass}"
            )

        print(target_mass)
        mass_only, channel_from_target = target_mass

        if isinstance(file_key, str):
            channel_key = file_key
        elif file_key == 1:
            channel_key = "tautaunu"
        elif file_key == 2:
            channel_key = "bb"
        elif file_key == 3:
            channel_key = "cbs"
        else:
            channel_key = channel_from_target

        channel_info = cfg["file_map"][channel_key]

        file_name = channel_info["file_name"]
        band_file_by_mass = channel_info["band_file_by_mass"]
        legend_title = channel_info["decay_label"]
        Styles = channel_info["styles"]
        mass_style = channel_info["style_by_mass"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = cfg["y_axis"]
        csv_path = Path(f"{base_dir}/{file_name}.csv")

        target_mass_csv = mass_only
        target_mass_style = mass_only

        point_style = mass_style


    elif "HZZd" in sel:
        cfg = PLOT_CONFIG["HZZd"]

        Styles = cfg["styles"]
        band_file_by_mass = cfg["band_file_by_mass"]
        mass_style = cfg["style_by_mass"]
        x_axis_label = cfg["x_axis"]
        y_axis_label = cfg["y_axis"]
        legend_title = r"$m_H$, $m_{Z_d}$ [GeV]"

        file_name = cfg["band_file_by_mass"][target_mass]
        csv_path = Path(f"{base_dir}/{file_name}.csv")

        point_style = mass_style

    else:
        raise ValueError(f"sel non reconnu : {sel}")

    # In standalone mode, ask the ATLAS renderer to attach point-level
    # limit metrics to the corresponding generated events.
    if df_all_pythia is not None:
        skip_valid_dataframe = (
            sel == "HSS"
            and target_mass in [(1000.0, 275.0), (1000.0, 475.0)]
        )

        valid_dataframe = make_atlas_figure_from_csv_byMass(
            ax=ax,
            csv_path=csv_path,
            file_name=file_name,
            band_file_by_mass=band_file_by_mass,
            Styles=Styles,
            legend_title=legend_title,
            x_axis_label=x_axis_label,
            y_axis_label=y_axis_label,
            mode="all",
            target_mass=target_mass_csv,
            sel=sel,
            sumo_points=None if skip_valid_dataframe else data_bdt_tf[target_mass],
            dataframe=None if skip_valid_dataframe else df_all_pythia
        )
        if valid_dataframe is not None:
            # The parent function later concatenates and serialises these sevent-level tables.
            all_valid_dataframes.append(valid_dataframe)
    else:
        valid_dataframe = None
        make_atlas_figure_from_csv_byMass(
            ax=ax,
            csv_path=csv_path,
            file_name=file_name,
            band_file_by_mass=band_file_by_mass,
            Styles=Styles,
            legend_title=legend_title,
            x_axis_label=x_axis_label,
            y_axis_label=y_axis_label,
            mode="all",
            target_mass=target_mass_csv,
            sel=sel,
            sumo_points=None,
            dataframe=None
        )

    # Overlay the reference and BDT limit points. HChiChi keeps a dedicated
    # branch for compatibility with its channel-dependent key structure.
    if sel == 'HChiChi' and not standalone:
        if data_real_tf is not None:
            overlay_estimated_points_no_bands(
                ax=ax,
                points=data_real_tf[target_mass],
                mass=target_mass_style,
                marker="s",
                label_observed=label_real_tf,
                draw_band_labels=False,
                draw_expected_label=False,
                style_by_mass=point_style,
                use_standard_sigma_colors=False
            )

        if data_bdt_tf is not None:
            overlay_estimated_points_with_bands(
                sel=sel,
                mode="BDT",
                ax=ax,
                points=data_bdt_tf[target_mass],
                mass=target_mass_style,
                marker="*",
                label_observed=label_bdt_tf,
                draw_band_labels=True,
                draw_expected_label=True,
                style_by_mass=point_style,
                use_standard_sigma_colors=True
            )
    else:
        if data_real_tf is not None and target_mass in data_real_tf:
            overlay_estimated_points_no_bands(
                ax=ax,
                points=data_real_tf[target_mass],
                mass=target_mass_style,
                marker="s",
                label_observed=label_real_tf,
                style_by_mass=point_style,
            )
    
        if data_bdt_tf is not None and target_mass in data_bdt_tf:
            overlay_estimated_points_with_bands(
                sel=sel,
                mode="BDT",
                ax=ax,
                points=data_bdt_tf[target_mass],
                mass=target_mass_style,
                marker="*",
                label_observed=label_bdt_tf,
                draw_band_labels=True,
                draw_expected_label=True,
                style_by_mass=point_style,
                use_standard_sigma_colors=True
            )

    # Deduplicate curve, band and point labels before drawing the legend.
    add_combined_legend_bymass(
        ax,
        legend_title
    )

    # Use benchmark-specific physics notation in each subplot title.
    if "HZZd" in sel:
        mH, mZd = target_mass
        ax.set_title(rf"$m_H={int(mH)}$ GeV, $m_{{Z_d}}={int(mZd)}$ GeV")
    elif sel in ['ZH', "HSS"]:
        mH, mS = target_mass
        ax.set_title(rf"$m_{{\phi}}={int(mH)}$ GeV, $m_S={int(mS)}$ GeV")
    elif "HChiChi" in sel:
        mass, channel = target_mass
        ax.set_title(rf"{legend_title}, $m_\chi={int(mass)}$ GeV")
    else:
        ax.set_title(f"m = {target_mass:g} GeV")

    return all_valid_dataframes
