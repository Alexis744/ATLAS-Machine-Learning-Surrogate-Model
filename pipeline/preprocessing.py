from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

def preprocess_df(
    df: pd.DataFrame,
    input_file: str | Path,
    llp_mass: float,
    standalone: bool = False,
    eta_neg: bool = False,
    extend_zalp: bool = False,
) -> pd.DataFrame:
    """
    Preprocess an event-level dataframe before training or inference.

    This function applies the common preprocessing conventions used by the
    SuMo/MSVertex pipeline:

    - convert distances from mm to m for official ntuples,
    - convert momenta from MeV to GeV for official ntuples,
    - compute LLP transverse energy,
    - optionally take absolute eta values,
    - apply benchmark-specific patches.

    Parameters
    ----------
    df : pandas.DataFrame
        Input event-level dataframe.

    input_file : str or Path
        Source ROOT file path or file name. The signal model is inferred from
        this string.

    llp_mass : float
        LLP mass in GeV. Used to compute:
            ET = sqrt(pT^2 + m^2)

    standalone : bool, default=False
        If True, assume standalone-generated samples are already expressed in
        the expected units.
        If False, convert official ntuple variables from MeV/mm to GeV/m.

    eta_neg : bool, default=False
        If False, use abs(eta).
        If True, keep signed eta values.

    extend_zalp : bool, default=False
        If True, apply the dedicated preprocessing for the extended ZALP
        ntuple format.

    Returns
    -------
    pandas.DataFrame
        Preprocessed dataframe.
    """

    df = df.copy()

    # Normalize the input file name to lower case for robust model detection.
    input_file = str(input_file)
    input_name = input_file.lower()

    # Extended ZALP ntuples have a different branch structure, so they bypass
    # the standard llp1/llp2 preprocessing.
    if extend_zalp:
        return apply_zalp_extend_patches(df)

    # Apply preprocessing common to all standard MSVertex samples for LLP1.
    preprocess_llp1(
        df=df,
        llp_mass=llp_mass,
        standalone=standalone,
        eta_neg=eta_neg,
    )

    # Dispatch to the benchmark specific patch function.
    if "zalp" in input_name or "alp" in input_name:
        return apply_zalp_patches(df, standalone=standalone, eta_neg=eta_neg)

    if "hzzd" in input_name:
        return apply_hzzd_patches(df, standalone=standalone, eta_neg=eta_neg)

    if "zh" in input_name:
        return apply_zh_patches(
            df=df,
            llp_mass=llp_mass,
            standalone=standalone,
            eta_neg=eta_neg,
        )

    if "hss" in input_name or "ggh" in input_name:
        return apply_hss_patches(
            df=df,
            llp_mass=llp_mass,
            standalone=standalone,
            eta_neg=eta_neg,
        )

    if "hchichi" in input_name or "mchi" in input_name:
        return apply_hchichi_patches(
            df=df,
            llp_mass=llp_mass,
            standalone=standalone,
            eta_neg=eta_neg,
        )

    raise ValueError(f"Cannot infer signal model from input file: {input_file}")

def preprocess_llp1(
    df: pd.DataFrame,
    llp_mass: float,
    standalone: bool = False,
    eta_neg: bool = False,
) -> None:
    """
    Apply common preprocessing to the first LLP in place.

    The function modifies df directly.

    Parameters
    ----------
    df : pandas.DataFrame
        Event-level dataframe.

    llp_mass : float
        LLP mass in GeV, used to compute transverse energy.

    standalone : bool, default=False
        If False, convert official ntuple units:
            pT  : MeV -> GeV
            Lxy : mm  -> m
            Lz  : mm  -> m

        If True, assume standalone inputs are already in the expected units.

    eta_neg : bool, default=False
        If False, replace eta by abs(eta).
        If True, keep signed eta.
    """
    if not standalone:
        # Official ntuples store pT in MeV and decay positions in mm.
        df["llp1_pT"] /= 1000.0
        df["llp1_Lxy"] /= 1000.0
        df["llp1_Lz"] = np.abs(df["llp1_Lz"] / 1000.0)
    else:
        # Standalone samples are assumed to already use meters.
        df["llp1_Lz"] = np.abs(df["llp1_Lz"])

    # Compute transverse energy using pT and the LLP mass.
    df["llp1_ET"] = np.sqrt(df["llp1_pT"] ** 2 + llp_mass**2)

    # By default, use the absolute pseudorapidity convention.
    if not eta_neg:
        df["llp1_eta"] = np.abs(df["llp1_eta"])

def preprocess_llp2(
    df: pd.DataFrame,
    llp_mass: float,
    standalone: bool = False,
    eta_neg: bool = False,
) -> None:
    """
    Apply common preprocessing to the second LLP in place.

    The function modifies df directly.

    Parameters
    ----------
    df : pandas.DataFrame
        Event-level dataframe.

    llp_mass : float
        LLP mass in GeV, used to compute transverse energy.

    standalone : bool, default=False
        If False, convert official ntuple units:
            pT  : MeV -> GeV
            Lxy : mm  -> m
            Lz  : mm  -> m

        If True, assume standalone inputs are already in the expected units.

    eta_neg : bool, default=False
        If False, replace eta by abs(eta).
        If True, keep signed eta.
    """
    if not standalone:
        # Official ntuples store pT in MeV and decay positions in mm.
        df["llp2_pT"] /= 1000.0
        df["llp2_Lxy"] /= 1000.0
        df["llp2_Lz"] = np.abs(df["llp2_Lz"] / 1000.0)
    else:
        # Standalone samples are assumed to already use meters.
        df["llp2_Lz"] = np.abs(df["llp2_Lz"])

    # Compute transverse energy using pT and the LLP mass.
    df["llp2_ET"] = np.sqrt(df["llp2_pT"] ** 2 + llp_mass**2)

    # By default, use the absolute pseudorapidity convention.
    if not eta_neg:
        df["llp2_eta"] = np.abs(df["llp2_eta"])
    
def apply_zalp_patches(
    df: pd.DataFrame,
    standalone: bool = False,
    eta_neg: bool = False,
) -> pd.DataFrame:
    """
    Apply ZALP-specific preprocessing.

    ZALP contains a single ALP candidate in the ntuples. For compatibility
    with the common two-LLP feature structure, LLP1 variables are copied into
    LLP2 variables.

    The ALP is assumed to decay into gluons, so the child PDG ID is set to 21.
    """

    # Use absolute Z pseudorapidity unless signed eta is explicitly requested.
    if not eta_neg:
        df['Z_eta'] = np.abs(df['Z_eta'])

    # Official ntuples store Z pT in MeV.
    if not standalone:
        df['Z_pt'] /= 1000
        
    # ALP -> gg convention.
    df['llp1_child_pdgId'] = 21
    df['llp2_child_pdgId'] = 21
    
    # Mirror LLP1 into LLP2 so that ZALP matches the common feature format.
    copy_llp1_to_llp2(df, variables=["pT", "ET", "Lxy", "Lz", "eta"])

    return df

def apply_zalp_extend_patches(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply preprocessing for the extended ZALP ntuple format.

    This format uses truth-level ALP and dilepton branch names instead of the
    standard llp1/llp2 MSVertex naming convention.
    """

    # Use absolute pseudorapidity convention.
    df['truth_alp_eta'] = np.abs(df['truth_alp_eta'])
    df['dilepton_eta_NOSYS'] = np.abs(df['dilepton_eta_NOSYS'])

    # Convert truth decay positions from mm to m.
    df['truth_alp_Lxy'] = df['truth_alp_Lxy'] / 1000
    df['truth_alp_decayVtxZ'] = np.abs(df['truth_alp_decayVtxZ']) / 1000
    
    # ALP -> gg convention.
    # df['truth_alp_pdgId'] = 21

    return df

def apply_zh_patches(
    df: pd.DataFrame,
    llp_mass: float,
    standalone: bool = False,
    eta_neg: bool = False,
) -> pd.DataFrame:
    """
    Apply ZH-specific preprocessing.

    ZH contains a Z boson and two LLPs. LLP1 has already been processed by
    preprocess_df(), so this function only needs to handle Z variables and LLP2.
    """

    # Use absolute eta convention unless signed eta is requested.
    if not eta_neg:
        df['Z_eta'] = np.abs(df['Z_eta'])
        df['llp2_eta'] = np.abs(df['llp2_eta'])

    # Official ntuples store Z pT in MeV.
    if not standalone:
        df['Z_pt'] /= 1000

    # Use absolute PDG IDs to remove charge/sign convention differences.
    df['llp1_child_pdgId'] = np.abs(df['llp1_child_pdgId'])
    df['llp2_child_pdgId'] = np.abs(df['llp2_child_pdgId'])
    
    # Apply common LLP2 preprocessing.
    #
    # eta_neg=True is passed here because llp2_eta has already been handled
    # just above according to the requested eta convention.
    preprocess_llp2(
        df=df,
        llp_mass=llp_mass,
        standalone=standalone,
        eta_neg=True,
    )

    return df

def apply_hzzd_patches(
    df: pd.DataFrame,
    standalone: bool = False,
    eta_neg: bool = False,
) -> pd.DataFrame:
    """
    Apply HZZd-specific preprocessing.

    HZZd effectively provides one displaced object in the selected topology.
    For compatibility with the common two-LLP feature structure, LLP1 variables
    are copied into LLP2 variables.
    """

    # Use absolute Z pseudorapidity unless signed eta is requested.
    if not eta_neg:
        df['Z_eta'] = np.abs(df['Z_eta'])

    # Official ntuples store Z pT in MeV.
    if not standalone:
        df['Z_pt'] /= 1000

    # Use absolute PDG ID convention.
    df['llp1_child_pdgId'] = np.abs(df['llp1_child_pdgId'])

    # Mirror the LLP1 decay-product ID into LLP2.
    df['llp2_child_pdgId'] = df['llp1_child_pdgId']
    
    # Mirror LLP1 kinematics into LLP2.
    copy_llp1_to_llp2(df, variables=["pT", "ET", "Lxy", "Lz", "eta"])

    return df
  
def apply_hss_patches(
    df: pd.DataFrame,
    llp_mass: float,
    standalone: bool = False,
    eta_neg: bool = False,
) -> pd.DataFrame:
    """
    Apply HSS-specific preprocessing.

    HSS contains two LLPs. LLP1 has already been processed by preprocess_df(),
    so this function preprocesses LLP2 and standardizes decay-product PDG IDs.
    """

    # Use absolute PDG IDs to remove charge/sign convention differences.
    df["llp1_child_pdgId"] = np.abs(df["llp1_child_pdgId"])
    df["llp2_child_pdgId"] = np.abs(df["llp2_child_pdgId"])

    # Apply common LLP2 preprocessing.
    preprocess_llp2(
        df=df,
        llp_mass=llp_mass,
        standalone=standalone,
        eta_neg=eta_neg,
    )

    return df
  
def apply_hchichi_patches(
    df: pd.DataFrame,
    llp_mass: float,
    standalone: bool = False,
    eta_neg: bool = False,
) -> pd.DataFrame:
    """
    Apply HChiChi-specific preprocessing.

    HChiChi contains two neutral long-lived particles. LLP1 has already been
    processed by preprocess_df(), so this function preprocesses LLP2 and
    standardizes decay-product PDG IDs.
    """

    # Use absolute PDG IDs to remove charge/sign convention differences.
    df["llp1_child_pdgId"] = np.abs(df["llp1_child_pdgId"])
    df["llp2_child_pdgId"] = np.abs(df["llp2_child_pdgId"])

    # Apply common LLP2 preprocessing.
    preprocess_llp2(
        df=df,
        llp_mass=llp_mass,
        standalone=standalone,
        eta_neg=eta_neg,
    )

    return df

def add_channel_features(
    df: pd.DataFrame,
    input_file: str | Path,
) -> pd.DataFrame:
    """
    Add channel-identification features for HSS and HChiChi samples.

    For HSS, the channel is simply set to "hss".

    For HChiChi, the decay channel is inferred from the input file name:
        - tau-related names -> "ttnu",
        - cbs              -> "cbs",
        - bb/bbbb/bbbar    -> "bb".

    Parameters
    ----------
    df : pandas.DataFrame
        Event-level dataframe.

    input_file : str or Path
        Source ROOT file path or file name.

    Returns
    -------
    pandas.DataFrame
        Dataframe with a `channel` column.
    """

    df = df.copy()

    input_name = str(input_file).lower()

    # Default value for benchmarks without a dedicated channel label.
    df["channel"] = "none"

    # HSS has no additional decay-channel split in this convention.
    if "hss" in input_name:
        df["channel"] = "hss"
        return df

    # Infer the HChiChi decay channel from the file name.
    if "hchichi" in input_name or "mchi" in input_name:
        if "ttnu" in input_name or "tautau" in input_name or "tau" in input_name:
            df["channel"] = "ttnu"

        elif "cbs" in input_name:
            df["channel"] = "cbs"

        elif "bbbar" in input_name or "bbbb" in input_name or "bb" in input_name:
            df["channel"] = "bb"

        else:
            print(f"[WARNING] Unknown HChiChi channel for file: {input_file}")

    return df

def add_mass_features(
    df: pd.DataFrame,
    llp_mass: float,
    mediator_mass: float,
) -> pd.DataFrame:
    """
    Add mass features to the event-level dataframe.

    These columns allow the classifier to learn explicit dependence on the
    LLP mass and, when available, on the mediator mass.

    Parameters
    ----------
    df : pandas.DataFrame
        Event-level dataframe.

    llp_mass : float
        LLP mass in GeV.

    mediator_mass : float
        Mediator mass in GeV.
        Use np.nan when no mediator mass is defined.

    Returns
    -------
    pandas.DataFrame
        Dataframe with added `mass` and `m_mediator` columns.
    """

    df = df.copy()

    # Add mass information as ML input features.
    df["mass"] = llp_mass
    df["m_mediator"] = mediator_mass

    return df

def copy_llp1_to_llp2(
    df: pd.DataFrame,
    variables: list[str],
) -> None:
    """
    Copy LLP1 variables into LLP2 variables in place.

    This is used for benchmarks with only one explicit LLP-like displaced
    object in the ntuple, while the common ML feature list expects both LLP1
    and LLP2 columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Event-level dataframe.

    variables : list[str]
        List of variable suffixes to copy.
        Example:
            ["pT", "ET", "Lxy", "Lz", "eta"]
    """

    for variable in variables:
        source = f"llp1_{variable}"
        target = f"llp2_{variable}"

        # Fail explicitly if the source column is missing.
        if source not in df.columns:
            raise KeyError(f"Missing column required for LLP copy: {source}")

        df[target] = df[source]