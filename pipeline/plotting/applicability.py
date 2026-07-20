from __future__ import annotations

"""
Utilities for comparing SuMo exclusion limits with the ATLAS uncertainty band.

The main function in this module evaluates each SuMo limit point against:

- the interpolated ATLAS observed-limit curve;
- the interpolated upper one-sigma boundary;
- the interpolated lower one-sigma boundary.

Because lifetime and limit values span several orders of magnitude, all
interpolations are performed in logarithmic space.

For each valid SuMo point, the function returns:

- the ATLAS observed limit at the same lifetime;
- the SuMo/ATLAS ratio;
- the signed deviation in asymmetric one-sigma units;
- the source filename when available.
"""

import numpy as np
import pandas as pd

def get_sumo_points_inside_band(
    df: pd.DataFrame,
    atlas_x,
    atlas_y,
    sumo_points,
) -> list[dict[str, float | str]]:
    """
    Compare SuMo limit points with the ATLAS observed curve and 1-sigma band.

    The function accepts several SuMo point formats:

    - ``(ctau, limit)``;
    - ``(ctau, limit, file)``;
    - dictionaries containing ``ctau`` and one of ``observed``, ``limit`` or
      ``sigma``, with an optional ``file`` entry.

    ATLAS observed limits and uncertainty-band boundaries are interpolated in
    ``log10(ctau)`` versus ``log10(limit)`` space. Logarithmic interpolation is
    used because both axes extend over several orders of magnitude.

    The signed deviation is computed with an asymmetric uncertainty:

    - for a SuMo limit above the ATLAS curve, the upper 1-sigma width is used;
    - for a SuMo limit below the ATLAS curve, the lower 1-sigma width is used.

    Consequently:

    - positive values indicate a SuMo overestimate;
    - negative values indicate a SuMo underestimate;
    - an absolute value below one indicates agreement within the interpolated
      1-sigma band.

    Parameters
    ----------
    df:
        Standardised HEPData DataFrame containing at least ``ctau``,
        ``plus_1sigma`` and ``minus_1sigma``.

    atlas_x:
        Lifetime coordinates of the ATLAS observed-limit curve.

    atlas_y:
        Observed ATLAS limit values corresponding to ``atlas_x``.

    sumo_points:
        Iterable of SuMo limit points in tuple/list or dictionary format.

    Returns
    -------
    list[dict[str, float | str]]
        One dictionary per valid SuMo point, containing:

        - ``ctau``;
        - ``limit_atlas``;
        - ``limit_sumo``;
        - ``ratio``;
        - ``deviation_sigma``;
        - ``file``.

    Notes
    -----
    Points outside the interpolation range are ignored because ``numpy.interp``
    is configured with ``NaN`` values on both sides.

    Non-finite or non-positive lifetime and limit values are also ignored,
    because logarithmic interpolation cannot be applied to them.
    """
    
    # ------------------------------------------------------------------
    # Clean and sort the ATLAS observed curve
    # ------------------------------------------------------------------
    atlas_x = np.asarray(atlas_x, dtype=float)
    atlas_y = np.asarray(atlas_y, dtype=float)

    # Logarithmic interpolation requires finite and strictly positive values.
    valid_atlas = (
        np.isfinite(atlas_x) &
        np.isfinite(atlas_y) &
        (atlas_x > 0) &
        (atlas_y > 0)
    )

    atlas_x = atlas_x[valid_atlas]
    atlas_y = atlas_y[valid_atlas]

    # "numpy.interp" expects increasing x coordinates.
    order = np.argsort(atlas_x)
    atlas_x = atlas_x[order]
    atlas_y = atlas_y[order]

    # ------------------------------------------------------------------
    # Clean and sort the asymmetric one-sigma curves
    # ------------------------------------------------------------------
    sigma_x = df["ctau"].to_numpy(dtype=float)
    plus_1sigma_curve = df["plus_1sigma"].to_numpy(dtype=float)
    minus_1sigma_curve = df["minus_1sigma"].to_numpy(dtype=float)

    valid_sigma = (
        np.isfinite(sigma_x)
        & np.isfinite(plus_1sigma_curve)
        & np.isfinite(minus_1sigma_curve)
        & (sigma_x > 0)
        & (plus_1sigma_curve > 0)
        & (minus_1sigma_curve > 0)
    )

    sigma_x = sigma_x[valid_sigma]
    plus_1sigma_curve = plus_1sigma_curve[valid_sigma]
    minus_1sigma_curve = minus_1sigma_curve[valid_sigma]

    sigma_order = np.argsort(sigma_x)

    sigma_x = sigma_x[sigma_order]
    plus_1sigma_curve = plus_1sigma_curve[sigma_order]
    minus_1sigma_curve = minus_1sigma_curve[sigma_order]

    suMo_points = []

    # ------------------------------------------------------------------
    # Readable diagnostic table
    # ------------------------------------------------------------------
    print("\n" + "=" * 90)
    print("SuMo points vs ATLAS band")
    print("=" * 90)
    print(f"{'ctau [m]':>12} | {'ATLAS':>12} | {'SuMo':>12} | {'ratio':>8} | {'dev [%]':>8} | file")
    print("-" * 90)

    # ------------------------------------------------------------------
    # Compare every SuMo point with the interpolated ATLAS curves
    # ------------------------------------------------------------------
    for p in sumo_points:
        if isinstance(p, dict):
            ctau = p.get("ctau")

            # Several historical names are accepted for the SuMo limit.
            limit_sumo = p.get("observed", p.get("limit", p.get("sigma")))
            file_name = p.get("file", "")
        
        # Support tuple/list representations:
        # (ctau, limit) or (ctau, limit, file).
        else:
            ctau = p[0]
            limit_sumo = p[1]
            file_name = p[2] if len(p) > 2 else ""

        ctau = float(ctau)
        limit_sumo = float(limit_sumo)

        # Ignore values incompatible with logarithmic interpolation.
        if not np.isfinite(ctau) or not np.isfinite(limit_sumo):
            continue
        if ctau <= 0 or limit_sumo <= 0:
            continue

        # ------------------------------------------------------------------
        # Interpolate the ATLAS observed limit
        # ------------------------------------------------------------------
        log_atlas_limit = np.interp(
            np.log10(ctau),
            np.log10(atlas_x),
            np.log10(atlas_y),
            left=np.nan,
            right=np.nan
        )

        # NaN indicates that the SuMo lifetime lies outside the ATLAS curve.
        if not np.isfinite(log_atlas_limit):
            continue

        limit_atlas = 10 ** log_atlas_limit

        # ------------------------------------------------------------------
        # Interpolate the upper and lower one-sigma boundaries
        # ------------------------------------------------------------------
        limit_plus_1sigma = 10 ** np.interp(
            np.log10(ctau),
            np.log10(sigma_x),
            np.log10(plus_1sigma_curve),
            left=np.nan,
            right=np.nan,
        )

        limit_minus_1sigma = 10 ** np.interp(
            np.log10(ctau),
            np.log10(sigma_x),
            np.log10(minus_1sigma_curve),
            left=np.nan,
            right=np.nan,
        )

        if not (
            np.isfinite(limit_plus_1sigma)
            and np.isfinite(limit_minus_1sigma)
        ):
            continue

        # Compute the asymmetric uncertainty widths around the ATLAS observed
        # limit.
        sigma_plus = limit_plus_1sigma - limit_atlas
        sigma_minus = limit_atlas - limit_minus_1sigma

        # Difference and multiplicative ratio between SuMo and ATLAS.
        delta = limit_sumo - limit_atlas
        ratio = limit_sumo / limit_atlas

        if delta > 0:
            deviation_sigma = delta / sigma_plus
        else:
            # "delta" remains negative, so overestimates produce a
            # negative sigma deviation.
            deviation_sigma = delta / sigma_minus

        point_info = {
            "ctau": ctau,
            "limit_atlas": limit_atlas,
            "limit_sumo": limit_sumo,
            "ratio": ratio,
            "deviation_sigma": deviation_sigma,
            "file": file_name,
        }

        suMo_points.append(point_info)

        print(
            f"{ctau:12.4g} | "
            f"{limit_atlas:12.4e} | "
            f"{limit_sumo:12.4e} | "
            f"{ratio:8.3f} | "
            f"{deviation_sigma:8.1f} | "
            f"{file_name}"
        )

    return suMo_points