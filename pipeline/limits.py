from __future__ import annotations

from pathlib import Path
from typing import Any

import pickle

import numpy as np
import pandas as pd

from tools.abcd_pyhf import ABCD

from tools.samples import get_scale_factor, get_uncertainty

# -------------------------------------------------------------------------
# Observed event yields used in the ABCD function.
#
# The analysis is split into two detector regions:
#   - region 1: barrel-like MSVertex category
#   - region 2: endcap-like MSVertex category
#
# For each detector region, the ABCD plane contains:
#   A: signal region
#   B, C, D: control regions
#
# These observed yields are used for Z-associated benchmarks:
#   ZALP, ZH, HZZd
# -------------------------------------------------------------------------
OBSERVED_YIELDS: dict[str, int] = {
    "A1": 0,
    "B1": 3,
    "C1": 4,
    "D1": 2,
    "A2": 4,
    "B2": 4,
    "C2": 19,
    "D2": 31,
}

# -------------------------------------------------------------------------
# Observed event yields used for ggH-like benchmarks:
#   HSS, HChiChi
#
# These benchmarks use a different set of observed ABCD yields.
# -------------------------------------------------------------------------
OBSERVED_YIELDS_ggX: dict[str, int] = {
    "A1": 245,
    "B1": 1136,
    "C1": 249,
    "D1": 1176,
    "A2": 31,
    "B2": 1072,
    "C2": 570,
    "D2": 13190,
}

def compute_limits(
    sel: str,
    df_res: pd.DataFrame,
    df_res_file: str | Path,
    limits_pkl: str | Path,
    limits_txt: str | Path,
    lumi_pb: float,
    should_erase: bool = False,
    weighted: bool = False,
    standalone: bool = False,
) -> pd.DataFrame:
    """
    Compute observed and expected exclusion limits from a yield dataframe.

    This function loops over all samples contained in df_res. For each row,
    it computes the pyhf/ABCD upper limit using either:
      - the truth/REAL yields,
      - the BDT/SuMo-predicted yields,
      - or only the BDT yields in standalone mode.

    The result is saved as:
      - a pickle dataframe, for fast reloading,
      - a text log, for human inspection.

    Parameters
    ----------
    sel : str
        Signal benchmark name, for example "ZALP", "ZH", "HZZd",
        "HSS", or "HChiChi".

    df_res : pandas.DataFrame
        DataFrame produced by the yield-computation step.
        Each row corresponds to one sample or one standalone point.

    df_res_file : str or Path
        Path to the input yield dataframe. Used only for logging.

    limits_pkl : str or Path
        Output pickle file containing the final limits dataframe.

    limits_txt : str or Path
        Output text file containing a readable summary of the computation.

    lumi_pb : float
        Integrated luminosity in pb^-1.

    should_erase : bool, default=False
        If False and limits_pkl already exists, load the cached result.
        If True, recompute the limits even if the cache exists.

    weighted : bool, default=False
        If True, use weighted yields and derive the reference cross section
        from the total event weight.

    standalone : bool, default=False
        If True, compute only the BDT/SuMo limit.
        This is used for standalone generated samples where no REAL
        reconstruction-level yield is available.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing observed and expected sigma x BR limits.
    """

    # Convert paths to Path objects to simplify path handling.
    limits_pkl = Path(limits_pkl)
    limits_txt = Path(limits_txt)

    # ------------------------------------------------------------------
    # Cache loading
    # ------------------------------------------------------------------
    # If limits have already been computed and recomputation is not forced,
    # reload the cached dataframe instead of running pyhf again.
    if limits_pkl.exists() and not should_erase:
        mode = "with weight" if weighted else "without weight"
        print(f"Loading results limits {mode} from {limits_pkl}")
        with limits_pkl.open("rb") as file:
            return pickle.load(file)

    # List of dictionaries. Each dictionary will become one output row.
    limits_rows = []

    # Make sure that the directory for the log file exists.
    limits_txt.parent.mkdir(parents=True, exist_ok=True)

    with limits_txt.open("w", encoding="utf-8") as log_file:

        def log(*args, **kwargs):
            """
            Print messages both to stdout and to the text log file.
            """
            print(*args, **kwargs)
            print(*args, **kwargs, file=log_file)

        # General metadata written at the beginning of the log file.
        log(f"Input df_res: {df_res_file}")
        log(f"Entries: {len(df_res)}")
        log(f"Mode: {'standalone BDT' if standalone else 'REAL and BDT efficiencies'}")
        log(f"Weighted mode: {weighted}")
        log("")

        # Loop over all samples / mass points / lifetime points.
        for _, row in df_res.iterrows():
            limit_row = compute_single_limit_row(
                sel=sel,
                row=row,
                lumi_pb=lumi_pb,
                weighted=weighted,
                standalone=standalone,
                log=log,
            )

            limits_rows.append(limit_row)

    # Convert the list of output rows into a dataframe.
    df_limits = pd.DataFrame(limits_rows)

    # Save the computed limits for later reuse.
    limits_pkl.parent.mkdir(parents=True, exist_ok=True)

    with limits_pkl.open("wb") as file:
        pickle.dump(df_limits, file)

    print(f"\nSaved limits DF: {limits_pkl}")
    print(f"Saved log:       {limits_txt}")

    return df_limits

def compute_single_limit_row(
    sel: str,
    row: pd.Series,
    lumi_pb: float,
    weighted: bool,
    standalone: bool,
    log,
) -> dict[str, Any]:
    """
    Compute the limit information for one input row.

    One row usually corresponds to one ROOT sample or one standalone point.
    This function:
      1. extracts the sample metadata,
      2. resolves normalization and signal-yield dictionaries,
      3. computes REAL limits when available,
      4. computes BDT/SuMo limits,
      5. formats the output row,
      6. writes a readable summary to the log.

    Returns
    -------
    dict[str, Any]
        Dictionary containing all limit values for this sample.
    """

    # Input ROOT filename or sample identifier.
    root_name = row["file"]

    # Final-state LLP mass, stored as a scalar in the dataframe.
    mass = float(row["mass"])

    # mass_key can be either:
    #   - a scalar mass, for benchmarks such as ZALP or HChiChi,
    #   - a tuple, for benchmarks with two masses such as (m_phi, m_S).
    mass_key = row.get("mass_key", mass)

    # Resolve:
    #   - total normalization,
    #   - reference sigma x BR,
    #   - possible scale factor,
    #   - REAL signal yields,
    #   - BDT/SuMo signal yields.
    total_norm, sigma_br_ref, factor, signal_dict_real, signal_dict_bdt = resolve_limit_inputs(
        sel=sel,
        row=row,
        root_name=root_name,
        mass_key=mass_key,
        lumi_pb=lumi_pb,
        weighted=weighted,
        standalone=standalone,
    )

    A2_eff_percent = signal_dict_bdt['A2'] / (sigma_br_ref * lumi_pb) * 100

    real_limits = None

    # Compute the limit from truth/reconstruction-level REAL yields.
    # This is skipped in standalone mode.
    if not standalone:
        log("======== Mode: REAL computation... ==============")
        real_limits = compute_limit(
            signal_dict_real,
            root_name,
            row,
            sigma_br_ref,
            sel,
        )

    # Compute the limit from BDT/SuMo-predicted yields.
    log("======== Mode: BDT computation... ==============")
    bdt_limits = compute_limit(
        signal_dict_bdt,
        root_name,
        row,
        sigma_br_ref,
        sel,
    )

    # Build the dataframe row containing REAL and BDT limit values.
    row_out = build_limit_output_row(
        row=row,
        root_name=root_name,
        mass=mass,
        mass_key=mass_key,
        standalone=standalone,
        real_limits=real_limits,
        bdt_limits=bdt_limits,
    )

    row_out['A2_eff_percent'] = A2_eff_percent

    # Print a readable summary for this sample.
    log_limit_summary(
        log=log,
        root_name=root_name,
        mass=mass,
        mass_key=mass_key,
        total_norm=total_norm,
        sigma_br_ref=sigma_br_ref,
        factor=factor,
        standalone=standalone,
        row=row,
        real_limits=real_limits,
        bdt_limits=bdt_limits,
    )

    return row_out

def resolve_limit_inputs(
    sel: str,
    row: pd.Series,
    root_name: str,
    mass_key: Any,
    lumi_pb: float,
    weighted: bool,
    standalone: bool,
):
    """
    Resolve normalization and signal-yield dictionaries for limit computation.

    This function handles the difference between:
      - weighted yields,
      - nominal event-count yields,
      - standalone samples,
      - benchmark-specific normalization corrections.

    Returns
    -------
    tuple
        total_norm, sigma_br_ref, factor, signal_dict_real, signal_dict_bdt
    """
    if weighted:
        # In weighted mode, the total signal normalization is the sum of weights.
        total_norm = float(row["total_weight"])

        # Reference sigma x BR before applying the pyhf signal-strength limit.
        sigma_br_ref = total_norm / lumi_pb

        # Default correction factor.
        factor = 1.0

        # HZZd has benchmark-specific scale factors for some mass points.
        # These factors correct the signal yield normalization before entering
        # the ABCD limit computation.
        if sel == "HZZd" and mass_key not in [
            (125.0, 5.0),
            (250.0, 50.0),
            (400.0, 200.0),
            (600.0, 150.0),
            (600.0, 400.0),
        ]:
            factor = get_scale_factor(root_name, sig_type="HZZd")

        # Avoid silent division by zero.
        if factor == 0:
            raise ValueError(f"factor=0 for file {root_name}")

        # REAL weighted signal yields, corrected by the scale factor.
        # In standalone mode, no REAL yield is available.
        signal_dict_real = None if standalone else {
            key: value / factor
            for key, value in row["signal_dict_real_weight"].items()
        }

        # BDT/SuMo weighted signal yields, corrected by the same scale factor.
        signal_dict_bdt = {
            key: value / factor
            for key, value in row["signal_dict_bdt_weight"].items()
        }

    else:
        # In unweighted mode, the reference normalization is the raw number
        # of generated events divided by luminosity.
        total_norm = float(row["total_event"])
        sigma_br_ref = total_norm / lumi_pb
        factor = 1.0

        # Use nominal, unweighted signal-yield dictionaries.
        signal_dict_real = None if standalone else row["signal_dict_real_nominal"]
        signal_dict_bdt = row["signal_dict_bdt_nominal"]

    return total_norm, sigma_br_ref, factor, signal_dict_real, signal_dict_bdt

def build_limit_output_row(
    row: pd.Series,
    root_name: str,
    mass: float,
    mass_key: Any,
    standalone: bool,
    real_limits: dict[str, float] | None,
    bdt_limits: dict[str, float],
) -> dict[str, Any]:
    """
    Build one output row for the final limits dataframe.

    The output always contains BDT/SuMo limits.
    REAL limits are added when available. In standalone mode, REAL limits are
    filled with zeros because standalone samples only provide BDT/SuMo yields.
    """

    # BDT/SuMo limit values are always available.
    row_out = {
        "file": root_name,
        "mass": mass,
        "mass_key": mass_key,
        "channel": row["channel"],
        "sigmaBR_observed_bdt": bdt_limits["sigmaBR_observed"],
        "sigmaBR_expected_minus_2sigma_bdt": bdt_limits["sigmaBR_expected_minus_2sigma"],
        "sigmaBR_expected_minus_1sigma_bdt": bdt_limits["sigmaBR_expected_minus_1sigma"],
        "sigmaBR_expected_median_bdt": bdt_limits["sigmaBR_expected_median"],
        "sigmaBR_expected_plus_1sigma_bdt": bdt_limits["sigmaBR_expected_plus_1sigma"],
        "sigmaBR_expected_plus_2sigma_bdt": bdt_limits["sigmaBR_expected_plus_2sigma"],
    }

    if standalone:
        # Standalone scans include an explicit ctau value.
        # No REAL limit is computed in this mode, so REAL columns are set to 0.
        row_out.update({
            "ctau": row["ctau"],
            "sigmaBR_observed_real": 0,
            "sigmaBR_expected_minus_2sigma_real": 0,
            "sigmaBR_expected_minus_1sigma_real": 0,
            "sigmaBR_expected_median_real": 0,
            "sigmaBR_expected_plus_1sigma_real": 0,
            "sigmaBR_expected_plus_2sigma_real": 0,
        })
    else:
        # Standard mode: store the REAL limits computed from true/nominal yields.
        row_out.update({
            "sigmaBR_observed_real": real_limits["sigmaBR_observed"],
            "sigmaBR_expected_minus_2sigma_real": real_limits["sigmaBR_expected_minus_2sigma"],
            "sigmaBR_expected_minus_1sigma_real": real_limits["sigmaBR_expected_minus_1sigma"],
            "sigmaBR_expected_median_real": real_limits["sigmaBR_expected_median"],
            "sigmaBR_expected_plus_1sigma_real": real_limits["sigmaBR_expected_plus_1sigma"],
            "sigmaBR_expected_plus_2sigma_real": real_limits["sigmaBR_expected_plus_2sigma"],
        })

    # For two-mass benchmarks, store the mediator mass separately.
    # Example:
    #   mass_key = (m_phi, m_S)
    if isinstance(mass_key, tuple) and len(mass_key) == 2:
        row_out["mediator_mass"] = float(mass_key[0])

    return row_out

def log_limit_summary(
    log,
    root_name: str,
    mass: float,
    mass_key: Any,
    total_norm: float,
    sigma_br_ref: float,
    factor: float,
    standalone: bool,
    row: pd.Series,
    real_limits: dict[str, float] | None,
    bdt_limits: dict[str, float],
) -> None:
    """
    Print a readable summary of the limit computation for one sample.
    """

    log("-------------- Results from file -------------------")
    log(f"File: {root_name}")
    log(f"mass = {mass:g}")
    log(f"mass_key = {mass_key}")

    # Standalone rows contain a lifetime point.
    if standalone:
        log(f"ctau = {row['ctau']}")

    # Normalization information.
    log(f"n_event = {total_norm}")
    log(f"sigma_BR_ref = {sigma_br_ref:.6g}")
    log(f"factor = {factor}")

    # pyhf signal-strength limit before conversion to sigma x BR.
    if not standalone:
        log(f"mu_real = {real_limits['mu_limit_observed']}")

    log(f"mu_bdt = {bdt_limits['mu_limit_observed']}")

    # Print REAL limits when available.
    if not standalone:
        log("REAL:")
        log_limit_values(log, real_limits)

    # Print BDT/SuMo limits.
    log("BDT:")
    log_limit_values(log, bdt_limits)

    log("--------------------------------------------------")

def log_limit_values(
    log,
    limits: dict[str, float],
) -> None:
    """
    Print standard observed and expected limit values.

    The expected values correspond to the usual -2σ, -1σ, median,
    +1σ, and +2σ expected limit band.
    """
    log(f"  observed = {limits['sigmaBR_observed']:.6g}")
    log(f"  expected -2σ = {limits['sigmaBR_expected_minus_2sigma']:.6g}")
    log(f"  expected -1σ = {limits['sigmaBR_expected_minus_1sigma']:.6g}")
    log(f"  expected median = {limits['sigmaBR_expected_median']:.6g}")
    log(f"  expected +1σ = {limits['sigmaBR_expected_plus_1sigma']:.6g}")
    log(f"  expected +2σ = {limits['sigmaBR_expected_plus_2sigma']:.6g}")

def convert_mu_to_sigmaBR(
    mu_value: float,
    sigma_br_ref: float,
    sel: str,
) -> float:
    """
    Convert a pyhf signal-strength limit into a sigma x BR limit.

    pyhf returns a limit on the signal-strength modifier mu.
    The physical limit is obtained by multiplying mu by the reference
    sigma x BR normalization used to build the signal template.

    For Z-associated benchmarks, the result is divided by BR(Z -> ll),
    because the generated samples include the leptonic Z decay.
    """

    # Z-associated benchmarks include the Z -> ll branching ratio.
    # Divide by BR(Z -> ll) = 0.0673 to express the limit before that decay.
    if sel in ["ZALP", "ZH", "HZZd"]:
        return mu_value * sigma_br_ref / 0.0673

    # ggH-like benchmarks do not require the Z leptonic branching correction.
    if sel in ["HChiChi", "HSS"]:
        return mu_value * sigma_br_ref

    raise ValueError(f"Unknown selection: {sel}")

def compute_limit(
    sig_dict: dict[str, float],
    file_name: str,
    row: pd.Series,
    sigma_br_ref: float,
    sel: str,
) -> dict[str, float]:
    """
    Compute observed and expected sigma x BR limits from one signal-yield dictionary.

    The input signal dictionary must contain yields in the eight ABCD bins:
        A1, B1, C1, D1, A2, B2, C2, D2

    The ABCD class builds the pyhf likelihood and returns:
      - the observed upper limit on mu,
      - the expected limit band on mu.

    These mu limits are then converted into physical sigma x BR limits.
    """

    # Fixed order of ABCD bins expected by the likelihood builder.
    order = ["A1", "B1", "C1", "D1", "A2", "B2", "C2", "D2"]

    # Select the appropriate observed-yield dictionary depending on the
    # production family.
    if sel in ["HChiChi", "HSS"]:
        obs_repacked = {
            key: float(OBSERVED_YIELDS_ggX[key])
            for key in order
        }
    else:
        obs_repacked = {
            key: float(OBSERVED_YIELDS[key])
            for key in order
        }

    print("obs_repacked:", obs_repacked)

    # Repack signal yields in the same bin order as the observed yields.
    sig_repacked = {
        key: float(sig_dict[key])
        for key in order
    }

    # Protect the pyhf fit against exactly zero or extremely large signal yields.
    #
    # Very small values can lead to numerical instabilities or meaningless
    # likelihood scans. Very large values can also destabilize the scan.
    min_signal = 1e-4
    max_signal = 5e4

    sig_repacked = {
        key: min(max(value, min_signal), max_signal)
        for key, value in sig_repacked.items()
    }

    print("obs =", obs_repacked)
    print("signal_dict =", sig_repacked)
    print("=================================")

    # ------------------------------------------------------------------
    # Systematic uncertainties
    # ------------------------------------------------------------------
    # For ggH-like benchmarks, fixed uncertainties are used:
    #   - no signal uncertainty,
    #   - 20% background uncertainty in both detector regions.
    #
    # For Z-associated benchmarks, signal uncertainties are retrieved from
    # the sample metadata.
    # ------------------------------------------------------------------
    if sel in ["HChiChi", "HSS"]:
        signal_uncertainty = np.array([0.0, 0.0])
        background_uncertainty = np.array([0.2, 0.2])
    else:
        signal_uncertainty = np.array(
            list(get_uncertainty(file_name).values())
        )
        background_uncertainty = np.array([0.0, 0.0])

    print("signal_uncertainty =", signal_uncertainty)
    print("background_uncertainty =", background_uncertainty)

    # Build the ABCD pyhf model.
    abcd = ABCD(
        obs_repacked,
        sig_repacked,
        signal_uncertainty,
        background_uncertainty,
    )

    # ------------------------------------------------------------------
    # POI scan range
    # ------------------------------------------------------------------
    # If the predicted signal in A2 is smaller than the observed A2 yield,
    # the upper limit is expected at larger mu values.
    #
    # Otherwise, scan lower mu values to avoid wasting scan points.
    # ------------------------------------------------------------------
    if sig_repacked["A2"] < obs_repacked["A2"]:
        poi_values = np.logspace(-1, 5, base=10, num=100)
    else:
        poi_values = np.logspace(-5, 1, base=10, num=100)

    # Compute the observed and expected upper limits on the signal-strength mu.
    mu_limit_observed, mu_limit_expected_band = abcd.upper_limit(poi_values)

    # Convert numpy scalars to regular Python floats for clean serialization.
    mu_limit_observed = float(mu_limit_observed)
    mu_limit_expected_band = [float(value) for value in mu_limit_expected_band]

    print("mu_limit_observed =", mu_limit_observed)

    # ------------------------------------------------------------------
    # Paper-specific normalization conversions
    # ------------------------------------------------------------------
    # For HSS at mH=125, the published limit is expressed relative to the
    # gluon-fusion Higgs production cross section.
    #
    # For ZH at mH=125, the published limit requires the corresponding
    # production normalization correction.
    # ------------------------------------------------------------------
    if sel == "HSS" and ("mH125" in file_name or "ggH125" in file_name):
        sigma_br_ref /= 48.61

    if sel == "ZH" and "mH125" in file_name:
        sigma_br_ref /= 0.089

    print("sigma_br_ref =", sigma_br_ref)

    # Expected limit band returned by pyhf:
    #   [-2σ, -1σ, median, +1σ, +2σ]
    (
        mu_limit_expected_minus_2sigma,
        mu_limit_expected_minus_1sigma,
        mu_limit_expected_median,
        mu_limit_expected_plus_1sigma,
        mu_limit_expected_plus_2sigma,
    ) = mu_limit_expected_band

    # Convert all mu limits into sigma x BR limits.
    return {
        "mu_limit_observed": mu_limit_observed,
        "sigmaBR_observed": convert_mu_to_sigmaBR(
            mu_limit_observed,
            sigma_br_ref,
            sel,
        ),
        "sigmaBR_expected_minus_2sigma": convert_mu_to_sigmaBR(
            mu_limit_expected_minus_2sigma,
            sigma_br_ref,
            sel,
        ),
        "sigmaBR_expected_minus_1sigma": convert_mu_to_sigmaBR(
            mu_limit_expected_minus_1sigma,
            sigma_br_ref,
            sel,
        ),
        "sigmaBR_expected_median": convert_mu_to_sigmaBR(
            mu_limit_expected_median,
            sigma_br_ref,
            sel,
        ),
        "sigmaBR_expected_plus_1sigma": convert_mu_to_sigmaBR(
            mu_limit_expected_plus_1sigma,
            sigma_br_ref,
            sel,
        ),
        "sigmaBR_expected_plus_2sigma": convert_mu_to_sigmaBR(
            mu_limit_expected_plus_2sigma,
            sigma_br_ref,
            sel,
        ),
    }

def load_limits(limits_pkl: str | Path) -> pd.DataFrame:
    """
    Load a limits dataframe from a pickle file.

    Parameters
    ----------
    limits_pkl : str or Path
        Path to the limits pickle file.

    Returns
    -------
    pandas.DataFrame
        Loaded limits dataframe.

    Raises
    ------
    FileNotFoundError
        If the requested pickle file does not exist.
    """
    limits_pkl = Path(limits_pkl)

    if not limits_pkl.exists():
        raise FileNotFoundError(f"Limits file not found: {limits_pkl}")

    print(f"Loading limits from {limits_pkl}")

    with limits_pkl.open("rb") as file:
        return pickle.load(file)