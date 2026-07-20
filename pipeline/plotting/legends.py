from __future__ import annotations

"""
Legend-building helpers for SuMo comparison plots.

The plotting workflow combines several visual elements on the same axis:

- ATLAS observed-limit curves;
- expected one- and two-sigma uncertainty bands;
- reference or ntuple-derived points;
- BDT-predicted points;
- optionally, highlighted subsets of selected points.

Matplotlib may therefore generate repeated legend labels when several curves
or bands share the same semantic meaning. The functions in this module first
deduplicate all existing legend entries, then apply a consistent legend layout.

Two levels are supported:

``add_combined_legend_simple``
    Used for benchmark-level panels containing several masses. Manual handles
    are added to explain the square reference marker and the star BDT marker.

``add_combined_legend_bymass``
    Used for one-mass-per-panel figures. All required marker and band labels are
    already attached by the plotting functions, so only deduplication and
    formatting are needed.
"""

from matplotlib.lines import Line2D

def add_combined_legend_simple(
        ax,
        legend_title,
        mode,
    ) -> None:
    """
    Build a deduplicated legend for a benchmark-level panel.

    Existing legend entries are collected directly from the Matplotlib axis.
    Repeated labels are removed while preserving the first corresponding
    handle.

    Two manual legend handles are then added:

    - an open square for the reference or ntuple points;
    - an open star for the BDT points.

    Manual handles are necessary because the scatter calls used elsewhere may
    intentionally omit labels to avoid creating one duplicate entry per mass.

    Parameters
    ----------
    ax:
        Matplotlib axis containing the ATLAS curves, uncertainty bands and
        overlaid SuMo points.

    legend_title:
        Title displayed above the legend, generally describing the mass point
        or decay channel represented by the curve colors.

    mode:
        Label used for the square reference marker, for example ``"Ntuple"`` or
        ``"Standalone"``.
    """

    # Collect every legend handle and label currently attached to the axis.
    #
    # These entries generally come from:
    # - observed ATLAS curves;
    # - one-sigma bands;
    # - two-sigma bands.
    hep_handles, hep_labels = ax.get_legend_handles_labels()

    # ------------------------------------------------------------------
    # Remove duplicate labels
    # ------------------------------------------------------------------
    #
    # A dictionary preserves insertion order in modern Python, so the first
    # handle associated with each label is retained.
    unique = {}
    for h, l in zip(hep_handles, hep_labels):
        if l and l not in unique:
            unique[l] = h

    hep_handles = list(unique.values())
    hep_labels = list(unique.keys())

    # ------------------------------------------------------------------
    # Build manual handles for the two SuMo point types
    # ------------------------------------------------------------------
    #
    # The handles use black outlines because the actual mass-dependent color
    # is already explained by the ATLAS curve entries in the same legend.
    style_handles = [
        Line2D(
            [0], [0],
            marker="s",
            color="black",
            linestyle="None",
            markerfacecolor="none",
            markersize=8,
            markeredgewidth=1.5,
            label=f"{mode}"
        ),
        Line2D(
            [0], [0],
            marker="*",
            color="black",
            linestyle="None",
            markerfacecolor="none",
            markersize=8,
            markeredgewidth=1.5,
            label="BDT"
        ),
    ]

    style_labels = [h.get_label() for h in style_handles]

    # Append the manual point-style explanation after the HEPData entries.
    all_handles = hep_handles + style_handles
    all_labels = hep_labels + style_labels

    # Apply a consistent two-column legend layout.
    ax.legend(
        all_handles,
        all_labels,
        loc="lower right",
        frameon=False,
        fontsize=10,
        title=legend_title,
        title_fontsize=11,
        ncol=2,
        columnspacing=1.6,
        handletextpad=0.8,
        borderpad=0.2
    )

def add_combined_legend_bymass(
    ax,
    legend_title
):
    """
    Deduplicate and draw the legend for a single-mass comparison panel.

    In the one-mass-per-panel workflow, the plotting functions already attach
    labels to:

    - the ATLAS observed curve;
    - the one- and two-sigma bands;
    - the reference points;
    - the BDT points;
    - any highlighted selected subset.

    This helper therefore does not create manual marker handles. It only
    removes duplicate labels and applies a consistent visual layout.

    Parameters
    ----------
    ax:
        Matplotlib axis containing the fully labelled plot elements.

    legend_title:
        Title displayed above the legend, usually describing the benchmark
        mass pair or decay channel.
    """

    # Retrieve every label already attached to the plotted artists.
    hep_handles, hep_labels = ax.get_legend_handles_labels()

    # Keep one handle per non-empty label while preserving plotting order.
    unique = {}
    for h, l in zip(hep_handles, hep_labels):
        if l and l not in unique:
            unique[l] = h

    hep_handles = list(unique.values())
    hep_labels = list(unique.keys())

    all_handles = hep_handles
    all_labels = hep_labels

    ax.legend(
            all_handles,
            all_labels,
            loc="lower right",
            frameon=False,
            fontsize=10,
            title=legend_title,
            title_fontsize=11,
            ncol=2,
            columnspacing=1.6,
            handletextpad=0.8,
            borderpad=0.2
        )