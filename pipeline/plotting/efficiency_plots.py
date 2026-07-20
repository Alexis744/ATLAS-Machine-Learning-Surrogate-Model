from __future__ import annotations

"""
Efficiency plotting utilities for the extended ZALP workflow.

This module compares event-selection efficiencies obtained from:

- the reference ROOT ntuples;
- the BDT surrogate model.

The efficiencies can be computed in two modes:

Weighted mode
    The selected weighted yield is divided by the total event weight.

Nominal mode
    The selected event count is divided by the total number of events.

For each requested signal region, the function creates several figures. Mass
points are split into groups of five so that the legends remain readable.

Marker conventions
------------------
Square marker
    Reference or ntuple efficiency.

Star marker
    BDT efficiency.

Filled marker
    VBF production mode.

Open marker
    Gluon-gluon-fusion production mode.
"""

from pathlib import Path
from typing import Iterator, Sequence, TypeVar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_fig_efficiency(
    df_yields: pd.DataFrame,
    save_dir: str | Path,
    sel: str = "ZALP+",
    regions: tuple[str, ...] = ("isSR", "isSB"),
    weighted: bool = True,
    figsize: tuple[float, float] = (9.0, 6.5),
    dpi: int = 200,
):
    """
    Plot reference-ntuple and BDT efficiencies for each requested region.

    For the extended ZALP workflow, the efficiency definition is:

    Weighted mode
        ``100 * selected_weighted_yield / total_weight``

    Nominal mode
        ``100 * selected_event_count / total_event``

    The function produces one or more figures per region. Mass points are
    grouped into chunks of five so that each legend remains readable.

    Parameters
    ----------
    df_yields:
        DataFrame containing one row per sample or mass-lifetime point.

        Required columns include:

        - ``mass``;
        - ``ctau``;
        - ``file``;
        - ``total_event``;
        - ``total_weight``;
        - ``signal_dict_real_weight``;
        - ``signal_dict_bdt_weight``;
        - ``signal_dict_real_nominal``;
        - ``signal_dict_bdt_nominal``.

        The ``signal_dict_*`` columns must contain dictionaries indexed by the
        region names passed through ``regions``.

    save_dir:
        Base output directory. Figures are saved inside an ``efficiency``
        subdirectory.

    sel:
        Selection name used in annotations and output filenames.

    regions:
        Region names to plot, for example ``("isSR", "isSB")``.

    weighted:
        If True, compute efficiencies from weighted yields. Otherwise, use
        nominal event counts.

    figsize:
        Matplotlib figure size in inches.

    dpi:
        Resolution used when saving each PNG file.

    Raises
    ------
    KeyError
        If one of the required DataFrame columns or region dictionary keys is
        missing.

    ValueError
        If no valid rows remain after numerical cleaning.

    Notes
    -----
    Production mode is inferred from the source filename:

    - filenames containing ``vbf`` are classified as VBF;
    - filenames containing ``ggh`` are classified as ggH;
    - all other filenames are marked as unknown and skipped.
    """

    # ------------------------------------------------------------------
    # Plot annotations
    # ------------------------------------------------------------------
    atlas_label = "ATLAS Internal"

    # The physical model displayed in the figure is ZALP even when the pipeline
    # selection name is written as "ZALP+".
    model_label = "Model: ZALP"
    selection_label = f"Selection: MSVx {', '.join(regions)}"

    # ------------------------------------------------------------------
    # Prepare the output directory
    # ------------------------------------------------------------------
    save_dir = Path(save_dir) / "efficiency"
    save_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Select weighted or nominal yield columns
    # ------------------------------------------------------------------
    if weighted:
        real_col = "signal_dict_real_weight"
        bdt_col = "signal_dict_bdt_weight"
        denom_col = "total_weight"
        mode_label = "weighted"
    else:
        real_col = "signal_dict_real_nominal"
        bdt_col = "signal_dict_bdt_nominal"
        denom_col = "total_event"
        mode_label = "nominal"

    df = df_yields.copy()

    # ------------------------------------------------------------------
    # Validate the input schema
    # ------------------------------------------------------------------
    numeric_cols = ["mass", "ctau", "total_event", "total_weight"]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[~np.isfinite(df[col]), col] = np.nan

    # A valid plotted point requires a mass, a lifetime and a positive
    # normalisation denominator.
    df = df.dropna(subset=["mass", "ctau", denom_col])

    df = df[df[denom_col] > 0].copy()

    if df.empty:
        raise ValueError(
            f"No valid rows after cleaning. Check mass, ctau and {denom_col}."
        )

    # Stable ascending mass order is used for plotting and file grouping.
    masses = sorted(df["mass"].dropna().unique())

    # ------------------------------------------------------------------
    # Build one set of figures per requested signal region
    # ------------------------------------------------------------------
    for region in regions:

        df_region = df.copy()

        # --------------------------------------------------------------
        # Compute reference and BDT efficiencies
        # --------------------------------------------------------------
        #
        # Each signal-dictionary cell stores a mapping such as:
        #
        #     {"isSR": yield_sr, "isSB": yield_sb}
        #
        # The selected regional yield is divided by the appropriate sample
        # normalisation and converted to percent.
        df_region["eff_real_pct"] = 100.0 * df_region[real_col].map(lambda d: float(d[region])) / df_region[denom_col]

        df_region["eff_bdt_pct"] = 100.0 * df_region[bdt_col].map(lambda d: float(d[region])) / df_region[denom_col]

        clean_cols = ["ctau", "eff_real_pct", "eff_bdt_pct"]

        # --------------------------------------------------------------
        # Clean calculated efficiencies
        # --------------------------------------------------------------
        for col in clean_cols:
            df_region[col] = pd.to_numeric(df_region[col], errors="coerce")
            df_region.loc[~np.isfinite(df_region[col]), col] = np.nan

        df_region = df_region.dropna(subset=clean_cols)

        if df_region.empty:
            print(f"[WARNING] No valid efficiency points for region={region}")
            continue

        # --------------------------------------------------------------
        # Split the mass range into readable groups
        # --------------------------------------------------------------
        for plot_idx, mass_chunk in enumerate(chunk_list(masses, 5), start=1):
            fig, ax = plt.subplots(figsize=figsize)

            df_chunk = df_region[df_region["mass"].isin(mass_chunk)].copy()

            has_any_point = False

            # Each mass receives one color from Matplotlib's default color
            # cycle within the current figure.
            for i, mass in enumerate(mass_chunk):

                df_mass = df_region[df_region["mass"] == mass].copy()
                df_mass = df_mass.sort_values("ctau")

                # ------------------------------------------------------
                # Infer production mode from the source filename
                # ------------------------------------------------------s
                def get_prod_mode(name):
                    """
                    Infer VBF or ggH production from a filename.

                    Unknown naming conventions are labelled ``"other"`` and
                    skipped later in the plotting loop.
                    """

                    name = str(name).lower()
                    if "vbf" in name:
                        return "VBF"
                    if "ggh" in name:
                        return "ggH"
                    return "other"

                df_mass["prod_mode"] = df_mass['file'].map(get_prod_mode)

                # Diagnostic output helps verify that filename parsing behaves
                # as expected for each sample.
                print(df_mass.columns)
                print(df_mass['file'])
                print(df_mass["prod_mode"])

                if df_mass.empty:
                    continue

                has_any_point = True

                color = f"C{i}"

                # Draw VBF and ggH points separately because their marker fill
                # convention is different.
                for prod_mode, df_prod in df_mass.groupby("prod_mode"):
                    if df_prod.empty:
                        continue

                    is_vbf = prod_mode == "VBF"
                    is_ggh = prod_mode == "ggH"

                    if not (is_vbf or is_ggh):
                        print(f"[WARNING] Unknown production mode for mass={mass}: {prod_mode}")
                        continue

                    # Filled markers distinguish VBF from open ggH markers.
                    facecolor = color if is_vbf else "none"

                    # Reference/ntuple efficiency: square marker.
                    ax.scatter(
                        df_prod["ctau"],
                        df_prod["eff_real_pct"],
                        marker="s",
                        s=90,
                        facecolors=facecolor,
                        edgecolors=color,
                        linewidths=1.3,
                        label=f"m={mass:g} GeV {prod_mode} ntuple",
                        zorder=3,
                    )

                    # BDT efficiency: star marker.
                    ax.scatter(
                        df_prod["ctau"],
                        df_prod["eff_bdt_pct"],
                        marker="*",
                        s=120,
                        facecolors=facecolor,
                        edgecolors=color,
                        linewidths=1.3,
                        label=f"m={mass:g} GeV {prod_mode} BDT",
                        zorder=4,
                    )

            # Avoid saving an empty figure when no VBF or ggH point was found.
            if not has_any_point:
                plt.close(fig)
                continue

            # --------------------------------------------------------------
            # Axis formatting and ATLAS-style annotations
            # --------------------------------------------------------------
            ax.set_xscale("log")

            ax.set_xlabel(rf"$c\tau$ [m]", fontsize=13)
            ax.set_ylabel("Efficiency [%]", fontsize=13)

            ax.set_title("")

            ax.text(
                0.05,
                0.93,
                atlas_label,
                transform=ax.transAxes,
                fontsize=14,
                fontweight="bold",
                ha="left",
                va="top",
            )

            ax.text(
                0.05,
                0.87,
                model_label,
                transform=ax.transAxes,
                fontsize=11,
                ha="left",
                va="top",
            )

            ax.text(
                0.05,
                0.81,
                f"Selection: MSVx {region}",
                transform=ax.transAxes,
                fontsize=11,
                ha="left",
                va="top",
            )

            ax.grid(True)

            ax.tick_params(
                axis="both",
                which="both",
                direction="in",
                top=True,
                right=True,
                labelsize=11,
            )

            ax.tick_params(which="major", length=6)
            ax.tick_params(which="minor", length=3)

            ax.legend(
                fontsize=8.5,
                ncol=2,
                frameon=False,
                loc="upper right",
            )

            # --------------------------------------------------------------
            # Set dynamic plot limits
            # --------------------------------------------------------------
            x = df_chunk["ctau"].to_numpy(dtype=float)

            y = np.concatenate([
                df_chunk["eff_real_pct"].to_numpy(dtype=float),
                df_chunk["eff_bdt_pct"].to_numpy(dtype=float),
            ])

            ax.set_xlim(x.min() * 0.7, x.max() * 1.3)
            ax.set_ylim(0.0, 1.75 * y.max())

            fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.98])

            out_path = save_dir / (
                f"{sel.replace('+', 'plus')}_efficiency_{region}_"
                f"{mode_label}_part{plot_idx}.png"
            )

            fig.savefig(out_path, dpi=dpi)
            plt.close(fig)

            print(f"[SAVED] {out_path}")

def chunk_list(values, chunk_size):
    """
    Yield consecutive fixed-size chunks from a sequence.

    Parameters
    ----------
    values:
        Input sequence or iterable of values.

    chunk_size:
        Maximum number of elements in each yielded chunk.

    Yields
    ------
    list
        Consecutive chunks preserving the original order.

    Raises
    ------
    ValueError
        If ``chunk_size`` is not strictly positive.

    Examples
    --------
    ``list(chunk_list([1, 2, 3, 4, 5], 2))`` returns
    ``[[1, 2], [3, 4], [5]]``.
    """

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be strictly positive."
        )

    values = list(values)

    for start_index in range(
        0,
        len(values),
        chunk_size,
    ):
        yield values[
            start_index : start_index + chunk_size
        ]