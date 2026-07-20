from tools.mass_ctau import extract_mass_key
import pandas as pd
from typing import Any
import numpy as np 


def str2bool(value):
    """
    Convert a command-line string representation into a Boolean value.

    This helper is intended for use as the ``type`` argument of
    ``argparse.ArgumentParser.add_argument``.

    Parameters
    ----------
    value:
        Boolean value or string representation such as ``"true"``,
        ``"false"``, ``"1"`` or ``"0"``.

    Returns
    -------
    bool
        Parsed Boolean value.

    Raises
    ------
    argparse.ArgumentTypeError
        If the input cannot be interpreted as a Boolean value.
    """

    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "1"):
        return True
    elif value.lower() in ("no", "false", "f", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected (true/false)")

def build_points_real_and_bdt_with_bands(
    sel: str,
    ctau_map: dict[str, float],
    df_limits: pd.DataFrame,
    standalone: bool = False,
    ntuple: bool = False,
):
    """
    Build observed and expected limit points for both ATLAS and BDT results.

    This wrapper calls :func:`build_points_from_limits_with_bands` twice:
    once for the reference analysis limits and once for the surrogate-model
    limits.

    Parameters
    ----------
    sel:
        Signal benchmark or benchmark-family name.

    ctau_map:
        Mapping between sample filenames and proper decay lengths.

    df_limits:
        DataFrame containing observed and expected limit values.

    standalone:
        If True, read mass and lifetime information directly from df_limits
        instead of extracting them from the original sample filenames.

    Returns
    -------
    tuple[dict, dict]
        Points grouped by mass for the reference analysis and the BDT model.
    """
    by_mass_real = build_points_from_limits_with_bands(
        sel=sel,
        ctau_map=ctau_map,
        df_limits=df_limits,
        mode="real",
        standalone=standalone,
        ntuple=ntuple,
    )

    by_mass_bdt = build_points_from_limits_with_bands(
        sel=sel,
        ctau_map=ctau_map,
        df_limits=df_limits,
        mode="bdt",
        standalone=standalone,
        ntuple=ntuple,
    )

    return by_mass_real, by_mass_bdt

def build_points_real_and_bdt(
    sel: str,
    ctau_map: dict[str, float],
    df_limits: pd.DataFrame,
    standalone: bool = False,
):
    """
    Build observed limit points for the reference analysis and BDT model.

    In standalone mode, only the BDT limits are returned because no matching
    reference-analysis point is assumed to be available.

    Parameters
    ----------
    sel:
        Signal benchmark or benchmark-family name.

    ctau_map:
        Mapping between sample filenames and proper decay lengths.

    df_limits:
        DataFrame containing observed upper limits.

    standalone:
        If True, use mass and lifetime values already stored in df_limits.

    Returns
    -------
    dict or tuple[dict, dict]
        In standalone mode, return only BDT points grouped by mass.
        Otherwise, return reference-analysis and BDT points.
    """
    if standalone:
        return build_points_from_limits(
            sel=sel,
            ctau_map=ctau_map,
            df_limits=df_limits,
            mode="bdt",
            standalone=True,
        )

    by_mass_real = build_points_from_limits(
        sel=sel,
        ctau_map=ctau_map,
        df_limits=df_limits,
        mode="real",
    )

    by_mass_bdt = build_points_from_limits(
        sel=sel,
        ctau_map=ctau_map,
        df_limits=df_limits,
        mode="bdt",
    )

    return by_mass_real, by_mass_bdt

def build_points_from_limits_with_bands(
    sel: str,
    ctau_map: dict[str, float],
    df_limits: pd.DataFrame,
    mode: str,
    standalone: bool = False,
    ntuple: bool = False,
) -> dict[Any, list[dict[str, Any]]]:
    """
    Group observed and expected limit points by signal mass.

    Parameters
    ----------
    sel:
        Signal benchmark or benchmark-family name.

    ctau_map:
        Mapping between sample filenames and proper decay lengths.

    df_limits:
        DataFrame containing observed limits, expected median limits and the
        one- and two-standard-deviation expected bands.

    mode:
        Limit source. Must be ``"real"`` for the reference analysis or
        ``"bdt"`` for the surrogate model.

    standalone:
        If True, mass and lifetime information are read directly from
        df_limits. Otherwise, they are derived from the filename and ctau_map.

    Returns
    -------
    dict
        Mapping from a mass key to a list of limit-point dictionaries sorted
        by increasing proper decay length.

        For HChiChi standalone samples, the grouping key is
        ``(mass, channel)`` so that different decay channels remain separate.
    """

    print(df_limits.columns)
    print(df_limits.head())

    mode = mode.lower()

    if mode not in ["real", "bdt"]:
        raise ValueError("mode must be 'real' or 'bdt'")

    # Associate the generic output names used by the plotting code with the
    # source-specific columns stored in df_limits.
    column_map = {
        "observed": f"sigmaBR_observed_{mode}",
        "expected_median": f"sigmaBR_expected_median_{mode}",
        "expected_minus_1sigma": f"sigmaBR_expected_minus_1sigma_{mode}",
        "expected_plus_1sigma": f"sigmaBR_expected_plus_1sigma_{mode}",
        "expected_minus_2sigma": f"sigmaBR_expected_minus_2sigma_{mode}",
        "expected_plus_2sigma": f"sigmaBR_expected_plus_2sigma_{mode}",
    }

    # Fail early with a clear message if the limit table does not have the
    # schema expected by the plot.
    for key, col in column_map.items():
        if col not in df_limits.columns:
            raise KeyError(f"Missing column '{col}' in df_limits")

    by_mass = {}

    if standalone:
        for _, row in df_limits.iterrows():
            file_name = row["file"]    
            mass = row["mass_key"]

            # Prefer the lifetime already stored in the standalone DataFrame.
            # Fall back to ctau_map only when the column is absent or the value
            # is missing.
            ctau_value = row.get("ctau")

            if pd.isna(ctau_value):
                if file_name not in ctau_map:
                    continue
                ctau_value = ctau_map[file_name]

            ctau = float(ctau_value)
            channel = row.get("channel")

            # HChiChi contains physically distinct decay channels that must
            # not be merged into the same mass curve.
            if "HChiChi" in sel:
                key = (mass, channel)
            else:
                key = mass
                
            point = {
                "ctau": ctau,
                "A2_eff_percent": float(row["A2_eff_percent"]) if not ntuple else np.nan,
                "observed": float(row[column_map["observed"]]),
                "expected_median": float(row[column_map["expected_median"]]),
                "expected_minus_1sigma": float(row[column_map["expected_minus_1sigma"]]),
                "expected_plus_1sigma": float(row[column_map["expected_plus_1sigma"]]),
                "expected_minus_2sigma": float(row[column_map["expected_minus_2sigma"]]),
                "expected_plus_2sigma": float(row[column_map["expected_plus_2sigma"]]),
                "file": file_name,
                "channel": channel,
            }
    
            by_mass.setdefault(key, []).append(point)

    else:
        for _, row in df_limits.iterrows():
            file_name = row["file"]

            # Samples absent from the lifetime map cannot be positioned on the
            # ctau axis and are therefore skipped.
            if file_name not in ctau_map:
                continue
    
            mass = extract_mass(file_name, sel)
                
            ctau = float(ctau_map[file_name])
    
            point = {
                "ctau": ctau,
                "observed": float(row[column_map["observed"]]),
                "expected_median": float(row[column_map["expected_median"]]),
                "expected_minus_1sigma": float(row[column_map["expected_minus_1sigma"]]),
                "expected_plus_1sigma": float(row[column_map["expected_plus_1sigma"]]),
                "expected_minus_2sigma": float(row[column_map["expected_minus_2sigma"]]),
                "expected_plus_2sigma": float(row[column_map["expected_plus_2sigma"]]),
                "file": file_name,
            }
    
            by_mass.setdefault(mass, []).append(point)

    # Sorting each group ensures that plotting functions connect points in
    # increasing lifetime order.
    for mass in by_mass:
        by_mass[mass].sort(key=lambda p: p["ctau"])

    return by_mass

def build_points_from_limits(
    sel: str,
    ctau_map: dict[str, float],
    df_limits: pd.DataFrame,
    mode: str,
    standalone: bool = False,
) -> dict[Any, list[tuple[float, float, str]]]:
    """
    Group observed upper-limit points by signal mass.

    Parameters
    ----------
    sel:
        Signal benchmark or benchmark-family name.

    ctau_map:
        Mapping between sample filenames and proper decay lengths.

    df_limits:
        DataFrame containing filenames and observed upper limits.

    mode:
        Limit source. Must be ``"real"`` or ``"bdt"``.

    standalone:
        If True, read mass and lifetime directly from df_limits.

    Returns
    -------
    dict
        Mapping from mass to a list of ``(ctau, sigma, filename)`` tuples,
        sorted by increasing proper decay length.
    """

    mode = mode.lower()

    col = {"real": "sigmaBR_observed_real", "bdt": "sigmaBR_observed_bdt"}.get(mode)
    
    if col is None:
        raise ValueError("mode must be 'real' or 'bdt'")

    if col not in df_limits.columns:
        raise KeyError(f"Missing column '{col}' in df_limits")

    by_mass = {}
    if standalone:
        for _, row in df_limits.iterrows():
            fname = row["file"]    
            m = row["mass"] 
            ctau = row["ctau"] 
            sigma = float(row[col])
    
            by_mass.setdefault(m, []).append((ctau, sigma, fname))

    else:
        for _, row in df_limits.iterrows():
            fname = row["file"]
            if fname not in ctau_map:
                continue
    
            m = extract_mass_key(fname, sel)
            ctau = float(ctau_map[fname])
            sigma = float(row[col])
    
            by_mass.setdefault(m, []).append((ctau, sigma, fname))

    # Preserve the physical lifetime ordering expected by line plots.
    for m in by_mass:
        by_mass[m].sort(key=lambda t: t[0])

    return by_mass

def build_groups_from_standalone_df(
    df_all: pd.DataFrame,
) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    """
    Split a standalone event DataFrame into individual signal samples.

    Samples are always separated by filename, LLP mass and lifetime. Mediator
    mass and decay channel are included only when the corresponding columns
    exist and contain at least one non-missing value.

    Parameters
    ----------
    df_all:
        Event-level standalone DataFrame containing sample metadata.

    Returns
    -------
    list
        List of ``(metadata, dataframe)`` pairs. The metadata dictionary
        contains the grouping values associated with each sample.
    """

    group_cols = ["filename", "m_llp", "ctau"]

    # Include optional metadata only when it carries useful information.
    if "m_mediator" in df_all.columns and not df_all["m_mediator"].isna().all():
        group_cols.append("m_mediator")

    if "channel" in df_all.columns and not df_all["channel"].isna().all():
        group_cols.append("channel")

    groups = []

    # dropna=False preserves samples whose optional mediator mass or channel
    # is missing. sort=False retains the order in which samples appear in the
    # original DataFrame.
    for keys, df_group in df_all.groupby(group_cols, dropna=False, sort=False):

        # pandas returns a scalar key when grouping by one column and a tuple
        # for multiple columns. This function always uses at least three
        # columns, but normalising the value keeps the code robust.
        if not isinstance(keys, tuple):
            keys = (keys,)
            
        col = dict(zip(group_cols, keys))
        groups.append((col, df_group.copy()))

    return groups
