from __future__ import annotations

"""
Utilities for overlaying reference and BDT limit points on ATLAS plots.

This module contains three progressively richer plotting helpers:

``overlay_estimated_points``
    Draws simple tuple-based points grouped by mass.

``overlay_estimated_points_no_bands``
    Draws dictionary-based observed limits without expected uncertainty bands.
    This is typically used for reference or ntuple-derived points.

``overlay_estimated_points_with_bands``
    Prepares observed and expected BDT limit information, applies an
    A2-efficiency selection, reports the number of kept/removed points and
    highlights the selected subset.

The expected one- and two-sigma arrays are prepared in the third function,
although the corresponding uncertainty-band drawing calls are currently
commented out.
"""

import numpy as np

def overlay_estimated_points(
    ax,
    by_mass,
    marker="^",
    label="predict",
    size=90,
    style_by_mass=None
):
    """
    Overlay simple estimated limit points grouped by mass.

    The input dictionary is expected to map each mass value to a sequence of
    tuples or lists whose first two entries are:

    ``(ctau, observed_limit)``.

    Each mass is drawn using the color defined in ``style_by_mass``. Points are
    represented by open markers so that the underlying ATLAS curves remain
    visible.

    Parameters
    ----------
    ax:
        Matplotlib axis receiving the scatter points.

    by_mass:
        Dictionary mapping mass keys to point sequences.

    marker:
        Matplotlib marker used for all points.

    label:
        Reserved legend label. It is retained for interface compatibility, but
        the active scatter call does not currently attach it.

    size:
        Marker area passed to ``ax.scatter``.

    style_by_mass:
        Mapping from each mass key to a Matplotlib style dictionary. Only the
        ``color`` entry is used by this function.

    Notes
    -----
    Points whose mass has no configured style are skipped with a warning.

    The original code computes a possible enlarged y-axis maximum but does not
    apply it with ``ax.set_ylim``. This behaviour is preserved here.
    """

    # Default ZALP color scheme used when no explicit plotting configuration
    # is provided.
    if style_by_mass is None:
        style_by_mass = {
            0.1: dict(color="blue"),
            1.0: dict(color="cyan"),
            10.0: dict(color="lime"),
            40.0: dict(color="red"),
        }

    # Preserve the existing vertical range before adding the new points.
    ymin_old, ymax_old = ax.get_ylim()

    all_y = []

    # Sorting masses produces a stable and reproducible plotting order.
    for m in sorted(by_mass.keys()):
        if m not in style_by_mass:
            print(f"[WARNING] mass {m} not found in style_by_mass → points skipped")
            continue

        pts = by_mass[m]

        # Tuple-based representation:
        # point[0] = cτ, point[1] = observed limit.
        xs = np.array([p[0] for p in pts], float)
        ys = np.array([p[1] for p in pts], float)

        all_y.extend(ys)

        col = style_by_mass.get(m, {}).get("color", "black")

        ax.scatter(
            xs,
            ys,
            s=size,
            marker=marker,
            facecolors="none",
            edgecolors=col,
            linewidths=1.5,
            zorder=10
            # label=label
        )

    # Compute the vertical range that would include all overlaid points with a
    # 10% margin. The original implementation did not apply this value to the
    # axis, so it is intentionally kept as a diagnostic calculation only.
    if all_y:
        ymax_new = max(all_y)
        ymax = max(ymax_old, 1.1 * ymax_new)
    else:
        ymax = ymax_old

def overlay_estimated_points_no_bands(
    ax,
    points,
    mass,
    marker="^",
    label_observed=None,
    size=90,
    style_by_mass=None,
):
    """
    Overlay observed limit points without expected uncertainty bands.

    This helper is typically used for reference or ntuple-derived limits. Each
    point must be a dictionary containing:

    - ``ctau``;
    - ``observed``.

    Non-finite or non-positive values are removed before plotting, because the
    surrounding limit figures generally use logarithmic axes.

    Parameters
    ----------
    ax:
        Matplotlib axis receiving the points.

    points:
        Sequence of dictionaries containing observed limit information.

    mass:
        Mass key used to retrieve the plotting color.

    marker:
        Marker used for the observed points.

    label_observed:
        Legend label associated with the scatter collection.

    size:
        Marker area passed to ``ax.scatter``.

    style_by_mass:
        Mapping from mass keys to Matplotlib style dictionaries.
    """

    if style_by_mass is None:
        style_by_mass = {
            0.1: dict(color="blue"),
            1.0: dict(color="cyan"),
            10.0: dict(color="lime"),
            40.0: dict(color="red"),
        }

    # Without points or a configured style, nothing can be drawn safely.
    if mass not in style_by_mass or not points:
        return

    color = style_by_mass[mass].get("color", "black")

    # Extract the lifetime and observed limit from the dictionary format.
    x = np.array([p["ctau"] for p in points], dtype=float)
    y_obs = np.array([p["observed"] for p in points], dtype=float)

    # Logarithmic axes require finite, strictly positive coordinates.
    valid = (
        np.isfinite(x) & np.isfinite(y_obs) &
        (x > 0) & (y_obs > 0)
    )

    x, y_obs = [
        arr[valid] for arr in [x, y_obs]
    ]

    if len(x) == 0:
        return

    # Sort by lifetime so plotting order remains stable and can later support
    # connected curves if required.
    order = np.argsort(x)
    x, y_obs = [
        arr[order] for arr in [x, y_obs]
    ]

    ax.scatter(
        x, y_obs,
        s=size,
        marker=marker,
        facecolors="none",
        edgecolors=color,
        linewidths=1.7,
        zorder=10,
        label=label_observed
    )

def overlay_estimated_points_with_bands(
    sel,
    mode,
    ax,
    points,
    mass,
    marker="^",
    label_observed=None,
    draw_band_labels=False,
    draw_expected_label=False,
    size=90,
    style_by_mass=None,
    use_standard_sigma_colors=False,
):
    """
    Overlay BDT limit points and highlight those passing the A2-efficiency cut.

    Each point dictionary is expected to contain:

    - ``ctau``;
    - ``observed``;
    - ``expected_median``;
    - ``expected_minus_1sigma``;
    - ``expected_plus_1sigma``;
    - ``expected_minus_2sigma``;
    - ``expected_plus_2sigma``;
    - ``A2_eff_percent``.

    The current A2-efficiency threshold is:

    - 0.2 for HSS and HChiChi;
    - 0.5 for the other supported selections.

    Points satisfying ``A2_eff_percent >= threshold`` are considered kept.
    The function also evaluates a relaxed threshold lower by 0.1 and reports
    how many additional points would be recovered.

    The full BDT point set is drawn using the mass-dependent color. Points
    passing the efficiency cut are drawn a second time with a black outline,
    making the selected subset immediately visible.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    mode:
        Readable mode name retained for expected-band legend labels.
        The associated band drawing code is currently commented out.

    ax:
        Matplotlib axis receiving the points.

    points:
        Sequence of dictionaries containing observed and expected limits.

    mass:
        Mass key used to retrieve the plotting style.

    marker:
        Marker used for observed limit points.

    label_observed:
        Legend label for the complete point set.

    draw_band_labels:
        Controls the expected-band labels in the currently disabled
        ``fill_between`` calls.

    draw_expected_label:
        Controls the median-curve label in the currently disabled ``plot``
        call.

    size:
        Marker area passed to ``ax.scatter``.

    style_by_mass:
        Mapping from mass keys to Matplotlib style dictionaries.

    use_standard_sigma_colors:
        If True, prepares green and gold expected-band colors. Otherwise, the
        mass color is reused. These colors matter only if the commented band
        drawing calls are re-enabled.
    """

    if style_by_mass is None:
        style_by_mass = {
            0.1: dict(color="blue"),
            1.0: dict(color="cyan"),
            10.0: dict(color="lime"),
            40.0: dict(color="red"),
        }

    if mass not in style_by_mass or not points:
        return

    color = style_by_mass[mass].get("color", "black")

    # Prepare the expected-band appearance. The arrays and colors are retained
    # even though the actual fill_between calls are currently disabled.
    if use_standard_sigma_colors:
        color_band_1sigma = "limegreen"
        color_band_2sigma = "gold"
        alpha_1sigma = 0.5
        alpha_2sigma = 0.5
    else:
        color_band_1sigma = color
        color_band_2sigma = color
        alpha_1sigma = 0.22
        alpha_2sigma = 0.10

    # ------------------------------------------------------------------
    # A2-efficiency applicability filter
    # ------------------------------------------------------------------
    A2_eff = np.array(
        [p["A2_eff_percent"] for p in points],
        dtype=float,
    )

    # HSS and HChiChi use a stricter family-specific threshold.
    efficiency_threshold  = 0.2 if sel in ["HSS", "HChiChi"] else 0.5

    # Despite the historical variable name "increased_mask_eff", subtracting
    # 0.1 relaxes the threshold and therefore keeps more points.
    relaxed_efficiency_threshold  = efficiency_threshold - 0.1

    n_before = len(points)

    # Current selection: retain points at or above the threshold.
    valid_mask = A2_eff >= efficiency_threshold

    n_after = np.count_nonzero(valid_mask)
    n_removed = n_before - n_after

    # Hypothetical relaxed selection used only for diagnostics.
    valid_mask_increased = (
        np.isfinite(A2_eff)
        & (A2_eff >= relaxed_efficiency_threshold)
    )

    n_after_increased = np.count_nonzero(valid_mask_increased)
    n_additionally = n_after_increased - n_after

    print(
        f"[{sel}] A2 efficiency filtering:\n"
        f"  Current threshold       : {efficiency_threshold:.2f}\n"
        f"  Points before filtering : {n_before}\n"
        f"  Points after filtering  : {n_after}\n"
        f"  Points removed          : {n_removed}\n"
        f"  Threshold - 0.1         : {relaxed_efficiency_threshold:.2f}\n"
        f"  Points kept with -0.1   : {n_after_increased}\n"
        f"  Additionally points    : {n_additionally}"
    )

    # Build the subset that passes the current A2-efficiency requirement.
    points_mask = [
        point
        for point, is_valid in zip(points, valid_mask)
        if is_valid
    ]

    x_mask = np.array([p["ctau"] for p in points_mask], dtype=float)
    y_obs_mask = np.array([p["observed"] for p in points_mask], dtype=float)

    # ------------------------------------------------------------------
    # Extract the complete observed and expected limit arrays
    # ------------------------------------------------------------------
    x = np.array([p["ctau"] for p in points], dtype=float)
    y_obs = np.array([p["observed"] for p in points], dtype=float)
    y_med = np.array([p["expected_median"] for p in points], dtype=float)
    y_m1 = np.array([p["expected_minus_1sigma"] for p in points], dtype=float)
    y_p1 = np.array([p["expected_plus_1sigma"] for p in points], dtype=float)
    y_m2 = np.array([p["expected_minus_2sigma"] for p in points], dtype=float)
    y_p2 = np.array([p["expected_plus_2sigma"] for p in points], dtype=float)

    # Every value needed for the observed and expected limit representation
    # must be finite and strictly positive.
    valid = (
        np.isfinite(x) & np.isfinite(y_obs) & np.isfinite(y_med) &
        np.isfinite(y_m1) & np.isfinite(y_p1) &
        np.isfinite(y_m2) & np.isfinite(y_p2) &
        (x > 0) & (y_obs > 0) & (y_med > 0) &
        (y_m1 > 0) & (y_p1 > 0) & (y_m2 > 0) & (y_p2 > 0)
    )

    x, y_obs, y_med, y_m1, y_p1, y_m2, y_p2 = [
        arr[valid] for arr in [x, y_obs, y_med, y_m1, y_p1, y_m2, y_p2]
    ]

    if len(x) == 0:
        return

    # Sort all complete-point arrays by lifetime.
    order = np.argsort(x)

    x, y_obs, y_med, y_m1, y_p1, y_m2, y_p2 = [
        arr[order] for arr in [x, y_obs, y_med, y_m1, y_p1, y_m2, y_p2]
    ]

    # ------------------------------------------------------------------
    # Optional expected-limit visualisation
    # ------------------------------------------------------------------
    #
    # The following blocks are intentionally left commented out, matching the
    # original behaviour. They can be re-enabled to display:
    #
    # - the ±2σ expected regions;
    # - the ±1σ expected region;
    # - the expected median curve.
    #
    # ax.fill_between(
    #     x_values,
    #     y_minus_2sigma,
    #     y_minus_1sigma,
    #     color=color_band_2sigma,
    #     alpha=alpha_2sigma,
    #     zorder=2,
    #     label=(
    #         f"±2σ {mode}"
    #         if draw_band_labels
    #         else None
    #     ),
    # )
    #
    # ax.fill_between(
    #     x_values,
    #     y_plus_1sigma,
    #     y_plus_2sigma,
    #     color=color_band_2sigma,
    #     alpha=alpha_2sigma,
    #     zorder=2,
    # )
    #
    # ax.fill_between(
    #     x_values,
    #     y_minus_1sigma,
    #     y_plus_1sigma,
    #     color=color_band_1sigma,
    #     alpha=alpha_1sigma,
    #     zorder=3,
    #     label=(
    #         f"±1σ {mode}"
    #         if draw_band_labels
    #         else None
    #     ),
    # )
    #
    # ax.plot(
    #     x_values,
    #     y_median,
    #     color="black",
    #     linestyle=":",
    #     linewidth=1.6,
    #     zorder=4,
    #     label=(
    #         f"median {mode}"
    #         if draw_expected_label
    #         else None
    #     ),
    # )

    # Draw every valid BDT point using the mass-dependent color.
    ax.scatter(
        x, y_obs,
        s=size,
        marker=marker,
        facecolors="none",
        edgecolors=color,
        linewidths=1.7,
        zorder=10,
        label=label_observed
    )

    # Draw the efficiency-selected subset again with a black outline.
    #
    # This second scatter call acts as a visual mask: points passing the A2
    # efficiency requirement remain visible in the mass color underneath, but
    # receive an additional black border.
    ax.scatter(
        x_mask, y_obs_mask,
        s=size,
        marker=marker,
        facecolors="none",
        edgecolors="black",
        linewidths=1.7,
        zorder=10,
        label="Kept points"
    )