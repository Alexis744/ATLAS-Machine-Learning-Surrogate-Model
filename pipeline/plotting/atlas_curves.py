from __future__ import annotations

"""
ATLAS HEPData rendering utilities for SuMo comparison plots.

This module contains the two central drawing functions used by the plotting
pipeline:

``make_atlas_figure_from_csv_multi``
    Draws every configured ATLAS mass curve on one axis. This is used for
    benchmark-level comparison figures containing several masses or channels.

``make_atlas_figure_from_csv_byMass``
    Draws the ATLAS curve and expected uncertainty bands for one physical mass
    point. In standalone mode, it can also attach the SuMo-versus-ATLAS limit
    metrics back to the corresponding event-level DataFrame.

The functions rely on helper modules for:

- HEPData CSV parsing and schema validation;
- mass-key parsing and comparison;
- benchmark-specific plot normalisation factors;
- plotting-style lookup;
- interpolation of SuMo points relative to the ATLAS one-sigma band.

All lifetime and limit axes are logarithmic. Consequently, non-finite and
non-positive points are removed before plotting.
"""

from pathlib import Path

import numpy as np

from plotting.applicability import get_sumo_points_inside_band
from plotting.benchmark_utils import (
    clean_label,
    get_plot_factor,
    get_required_style,
    parse_point,
    same_point,
)
from plotting.hepdata import (
    read_data_blocks,
    read_hepdata_expected_observed_with_bands,
    validate_hepdata_df,
)

# =============================================================================
# Multi-mass HEPData rendering
# =============================================================================

def make_atlas_figure_from_csv_multi(
    sel,
    ax,
    csv_path,
    file_name,
    Styles,
    band_file_by_mass,
    x_axis_label,
    y_axis_label,
    mode
):
    """
    Draw all configured ATLAS mass curves and expected bands on one axis.

    For every entry in ``band_file_by_mass``, the function:

    1. resolves the mass-specific HEPData CSV file;
    2. reads the expected and observed limit blocks;
    3. validates the standardised DataFrame schema;
    4. retrieves the mandatory mass-dependent plotting style;
    5. applies the benchmark-specific normalisation factor;
    6. removes values incompatible with logarithmic plotting;
    7. draws the two-sigma and one-sigma expected bands;
    8. draws the observed ATLAS limit curve.

    The first mass point provides the legend labels for the uncertainty bands,
    preventing duplicate ``±1σ`` and ``±2σ`` entries.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    ax:
        Matplotlib axis receiving the curves and uncertainty bands.

    csv_path:
        Main HEPData CSV path. Its parent directory is used to locate the
        mass-specific band files.

    file_name:
        Readable HEPData figure identifier displayed in the title.

    Styles:
        Mapping from mass keys to Matplotlib style dictionaries.

    band_file_by_mass:
        Mapping from each mass key to the corresponding expected/observed
        HEPData CSV filename without extension.

    x_axis_label, y_axis_label:
        Axis labels.

    mode:
        Additional title suffix describing the plotted mode, for example
        ``"Ntuple"`` or ``"Standalone"``.

    Raises
    ------
    NameError
        If the HEPData parser is unavailable.

    FileNotFoundError
        If a configured mass-specific CSV file does not exist.

    KeyError
        If a mass has no configured color.

    ValueError
        If no valid logarithmic plotting points remain after cleaning.
    """

    base_dir = csv_path.parent

    # Fail explicitly if the parser import was removed or shadowed.
    if not callable(globals().get("read_hepdata_expected_observed_with_bands")):
        raise NameError(
            "read_hepdata_expected_observed_with_bands is not defined or not imported. "
            "No fallback allowed."
        )

    # Draw one observed curve and uncertainty band per configured mass.
    for i, (mass_key, band_file_name) in enumerate(band_file_by_mass.items()):
        path = base_dir / f"{band_file_name}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing HEPData band CSV: {path}")

        # Parse the expected and observed blocks into one standardised table.
        df = read_hepdata_expected_observed_with_bands(path)
        validate_hepdata_df(df, path)

        # Retrieve a strict mass-dependent plotting style.
        style = get_required_style(Styles, mass_key, sel)
        color = style.get("color")

        if color is None:
            raise KeyError(
                f"No color defined in PLOT_CONFIG for sel={sel}, mass_key={mass_key}. "
                f"style={style}"
            )

        # Convert HEPData values to the correct value used by the SuMo output.
        factor = get_plot_factor(sel, mass_key)

        for col in [
            "expected",
            "observed",
            "plus_1sigma",
            "minus_1sigma",
            "plus_2sigma",
            "minus_2sigma",
        ]:
            df[col] = df[col].astype(float) / factor

        df["ctau"] = df["ctau"].astype(float)

        # Logarithmic axes require positive, finite coordinates.
        valid = (
            np.isfinite(df["ctau"])
            & np.isfinite(df["observed"])
            & np.isfinite(df["minus_1sigma"])
            & np.isfinite(df["plus_1sigma"])
            & np.isfinite(df["minus_2sigma"])
            & np.isfinite(df["plus_2sigma"])
            & (df["ctau"] > 0)
            & (df["observed"] > 0)
        )

        df = df.loc[valid].copy()

        if len(df) == 0:
            raise ValueError(f"No valid HEPData points after filtering for {path}")

        # Draw the outer two-sigma band first so the one-sigma band remains
        # visible on top.
        ax.fill_between(
            df["ctau"],
            df["minus_2sigma"],
            df["plus_2sigma"],
            color=color,
            alpha=0.10,
            label=r"$\pm 2\sigma$" if i == 0 else None,
        )

        ax.fill_between(
            df["ctau"],
            df["minus_1sigma"],
            df["plus_1sigma"],
            color=color,
            alpha=0.22,
            label=r"$\pm 1\sigma$" if i == 0 else None,
        )

        # The observed curve uses the full configured line style.
        ax.plot(
            df["ctau"],
            df["observed"],
            label=clean_label(str(mass_key), sel),
            **style,
        )

    # ------------------------------------------------------------------
    # Common axis formatting
    # ------------------------------------------------------------------
    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_title(file_name + "_" + mode)
    ax.set_xlabel(x_axis_label, fontsize=15)
    ax.set_ylabel(y_axis_label, fontsize=15)

    # ATLAS-style annotations are positioned in axis-relative coordinates.
    ax.text(
        0.06,
        0.22,
        r"$\it{\bf{ATLAS}}$ Internal",
        transform=ax.transAxes,
        fontsize=16,
    )

    ax.text(
        0.06,
        0.16,
        r"$\sqrt{s}=13$ TeV, 140 fb$^{-1}$",
        transform=ax.transAxes,
        fontsize=13,
    )

    ax.text(
        0.06,
        0.10,
        "Observed limit",
        transform=ax.transAxes,
        fontsize=13,
    )

    ax.tick_params(which="both", direction="in", top=True, right=True, size=6)

    # Benchmark-specific visible ranges reproduce the original ATLAS-style
    # comparison figures.
    if "ZALP" in sel:
        ax.set_ylim(1e-3, 1)
        ax.set_xlim(1e-4, 1e2)
    elif "HZZd" in sel:
        ax.set_ylim(1e-3, 10)
        ax.set_xlim(5e-4, 5e2)
    elif "HChiChi" in sel:
        ax.set_ylim(1e-3, 50)
        ax.set_xlim(5e-4, 5e2)
    else:
        ax.set_ylim(5e-5, 1)
        ax.set_xlim(5e-4, 5e2)

# =============================================================================
# Single-mass HEPData rendering and applicability-data extraction
# =============================================================================

def make_atlas_figure_from_csv_byMass(
    ax,
    csv_path,
    file_name,
    band_file_by_mass,
    Styles,
    legend_title,
    x_axis_label,
    y_axis_label,
    mode,
    target_mass,
    sel,
    force_black=False,
    black_linestyle="-",
    black_linewidth=2.5,
    sumo_points=None,
    dataframe=None
):
    """
    Draw the ATLAS curve and uncertainty bands for one target mass point.

    The function reads two related HEPData representations:

    - ``csv_path`` contains one or several observed-curve blocks;
    - ``band_file_by_mass[target_mass]`` identifies the CSV containing the
      expected median and uncertainty variations for the target mass.

    Only the observed block matching ``target_mass`` is drawn. Matching is
    performed through ``parse_point`` and ``same_point`` so that different
    filename and label conventions resolve to the same physical point.

    When ``sumo_points`` are supplied, the SuMo limits are compared with the
    interpolated ATLAS observed curve and one-sigma band. If ``dataframe`` is
    also supplied, the resulting point-level metrics are attached to the
    corresponding event-level rows using:

    - the source filename;
    - the proper decay length.

    Parameters
    ----------
    ax:
        Matplotlib axis receiving the ATLAS curve and uncertainty bands.

    csv_path:
        HEPData CSV containing observed-curve blocks.

    file_name:
        Readable HEPData figure name retained for interface consistency.

    band_file_by_mass:
        Mapping from mass keys to mass-specific uncertainty-band CSV names.

    Styles:
        Mapping from mass keys to Matplotlib style dictionaries.

    legend_title:
        Retained for the separate legend-building function.

    x_axis_label, y_axis_label:
        Axis labels.

    mode:
        Retained for compatibility with the wider plotting interface.

    target_mass:
        Scalar or tuple identifying the physical mass point to draw.

    sel:
        Signal benchmark name.

    force_black:
        If True, override the configured curve style with a black line.

    black_linestyle:
        Line style used when ``force_black`` is enabled.

    black_linewidth:
        Line width used when ``force_black`` is enabled.

    sumo_points:
        Optional SuMo limit points passed to
        ``get_sumo_points_inside_band``.

    dataframe:
        Optional event-level DataFrame to augment with SuMo/ATLAS metrics.

    Returns
    -------
    pandas.DataFrame or None
        Augmented event-level DataFrame when ``dataframe`` is supplied.
        Otherwise, the function returns ``None``.

    Raises
    ------
    KeyError
        If ``target_mass`` is absent from ``band_file_by_mass``.

    FileNotFoundError
        If the mass-specific HEPData CSV is missing.

    ValueError
        If no valid points remain after cleaning.
    """

    base_dir = csv_path.parent

    # Resolve the mass-specific expected/observed uncertainty-band file.
    band_file_name = band_file_by_mass[target_mass]

    path = base_dir / f"{band_file_name}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Missing HEPData band CSV: {path}")

    # Parse the expected median, observed limit and uncertainty boundaries.
    df = read_hepdata_expected_observed_with_bands(path)
    validate_hepdata_df(df, path)

    # Parse every observed curve stored in the main HEPData file.
    blocks = read_data_blocks(csv_path)

    # This collection will contain every SuMo point successfully compared with
    # the selected ATLAS curve.
    include_valid_sumo_points = []

    for label, xs, ys in blocks:
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)

        # ------------------------------------------------------------------
        # Resolve the physical mass associated with the observed block
        # ------------------------------------------------------------------
        point = parse_point(label, sel)

        # Some HEPData block labels do not expose the mass clearly. In that
        # case, attempt to infer it from the CSV filename.
        if point is None:
            point = parse_point(str(csv_path.stem), sel)

        # Last fallback: use the requested target mass.
        if point is None:
            point = target_mass

        # Ignore all blocks that do not correspond to the requested mass.
        if not same_point(point, target_mass, sel):
            print(f"[DEBUG] skip label={label} | extracted={point} | target={target_mass}")
            continue

        # Retrieve the mass-dependent line style and display label.
        style = get_required_style(Styles, point, sel)

        label_clean = clean_label(point, sel)

        # Optional black-line mode is useful when the ATLAS curve should be
        # visually separated from all mass-dependent SuMo colors.
        if force_black:
            style["color"] = "black"
            style["linestyle"] = black_linestyle
            style["linewidth"] = black_linewidth
            style.pop("marker", None)
            plot_label = "HEP Data"
        else:
            plot_label = label_clean

        # Convert both the observed curve and uncertainty bands to the correct value.
        factor = get_plot_factor(sel, point)
        ys = ys / factor

        print(f"uses factor of {factor} for the mass {label_clean}")

        for col in [
            "expected",
            "observed",
            "plus_1sigma",
            "minus_1sigma",
            "plus_2sigma",
            "minus_2sigma",
        ]:
            df[col] = df[col].astype(float) / factor

        df["ctau"] = df["ctau"].astype(float)

        # Remove every point incompatible with the logarithmic axes.
        valid = (
            np.isfinite(df["ctau"])
            & np.isfinite(df["observed"])
            & np.isfinite(df["minus_1sigma"])
            & np.isfinite(df["plus_1sigma"])
            & np.isfinite(df["minus_2sigma"])
            & np.isfinite(df["plus_2sigma"])
            & (df["ctau"] > 0)
            & (df["observed"] > 0)
        )

        df = df.loc[valid].copy()

        if len(df) == 0:
            raise ValueError(f"No valid HEPData points after filtering for {path}")

        # ------------------------------------------------------------------
        # Compare SuMo points with the ATLAS observed curve and 1-sigma band
        # ------------------------------------------------------------------
        if sumo_points is not None:
            include_valid_sumo_points = get_sumo_points_inside_band(
                df=df,
                atlas_x=xs,
                atlas_y=ys,
                sumo_points=sumo_points
            )

        # Draw the mass-specific ATLAS observed curve.
        ax.plot(xs, ys, label=plot_label, zorder=20, **style)

        # In forced-black mode, use grey uncertainty bands. Otherwise, use the
        # configured mass color.
        band_color = "grey" if force_black else style.get("color", "black")

        ax.fill_between(
            df["ctau"],
            df["minus_2sigma"],
            df["plus_2sigma"],
            color=band_color,
            alpha=0.10,
            label=r"$\pm 2\sigma$" #if i == 0 else None,
        )

        ax.fill_between(
            df["ctau"],
            df["minus_1sigma"],
            df["plus_1sigma"],
            color=band_color,
            alpha=0.22,
            label=r"$\pm 1\sigma$" #if i == 0 else None,
        )

        # An optional fixed ±30% envelope around the ATLAS observed curve was
        # previously tested here. It remains disabled because the current
        # applicability metric uses asymmetric one-sigma deviations.
        #
        # ax.fill_between(
        #     x_values,
        #     y_values * (1.0 - 0.3),
        #     y_values * (1.0 + 0.3),
        #     color=band_color,
        #     alpha=0.3,
        #     linewidth=0,
        #     zorder=8,
        #     label="±30%",
        # )

    # ------------------------------------------------------------------
    # Common axis formatting
    # ------------------------------------------------------------------
    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel(x_axis_label, fontsize=15)
    ax.set_ylabel(y_axis_label, fontsize=15)

    ax.text(
        0.06, 0.22,
        r"$\it{\bf{ATLAS}}$ Internal",
        transform=ax.transAxes,
        fontsize=16
    )
    ax.text(
        0.06, 0.16,
        r"$\sqrt{s}=13$ TeV, 140 fb$^{-1}$",
        transform=ax.transAxes,
        fontsize=13
    )
    ax.text(
        0.06, 0.10,
        "Observed limit",
        transform=ax.transAxes,
        fontsize=13
    )

    ax.tick_params(which='both', direction='in', top=True, right=True, size=6)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(1e-4, ymax)

    # ------------------------------------------------------------------
    # Attach point-level limit metrics to the event-level DataFrame
    # ------------------------------------------------------------------
    if dataframe is not None:

        all_checked_sumo_points = include_valid_sumo_points

        result_dataframe = dataframe.copy()

        # Keep only files for which SuMo/ATLAS comparison exists
        files_for_point = {
            str(p["file"])
            for p in all_checked_sumo_points
            if p.get("file", "") != ""
        }

        if len(files_for_point) > 0:
            result_dataframe = result_dataframe[
                result_dataframe["filename"].astype(str).isin(files_for_point)
            ].copy()

        # Initialize columns
        result_dataframe["limit_atlas"] = np.nan
        result_dataframe["limit_sumo"] = np.nan
        result_dataframe["ratio"] = np.nan
        result_dataframe["deviation_percent"] = np.nan

        n_matched_points = 0
        n_unmatched_points = 0

        # Fill every compared point, independently of whether its deviation is
        # small or large. This preserves valid, intermediate and invalid
        # regions for downstream applicability-boundary studies.
        for p in all_checked_sumo_points:

            filename = str(p["file"])
            ctau = float(p["ctau"])

            # Match event rows using both source filename and lifetime.
            #
            # A small relative tolerance protects against harmless
            # floating-point representation differences.
            mask = (
                (result_dataframe["filename"].astype(str) == filename)
                &
                (
                    np.isclose(
                        result_dataframe["ctau"].astype(float),
                        ctau,
                        rtol=1e-4,
                        atol=1e-12,
                    )
                )
            )

            if not mask.any():
                print(f"[WARNING] No match for filename={filename}, ctau={ctau}")
                n_unmatched_points += 1
                continue

            result_dataframe.loc[mask, "limit_atlas"] = p["limit_atlas"]
            result_dataframe.loc[mask, "limit_sumo"] = p["limit_sumo"]
            result_dataframe.loc[mask, "ratio"] = p["ratio"]
            result_dataframe.loc[mask, "deviation_sigma"] = p["deviation_sigma"]

            n_matched_points += 1

        print(f"[INFO] Matched SuMo points: {n_matched_points}")
        print(f"[INFO] Unmatched SuMo points: {n_unmatched_points}")

        # Rows without a SuMo/ATLAS comparison are intentionally retained.
        # They may be removed later with:
        #
        # result_dataframe = result_dataframe.dropna(
        #     subset=["deviation_sigma"]
        # ).copy()

        return result_dataframe

    else:
        print("[INFO] No dataframe provided.")

        return None