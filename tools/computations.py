from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pickle
import os

import awkward as ak
import numpy as np
import pandas as pd
import uproot as upr
from collections import defaultdict

from tools.mass_ctau import extract_llp_mass, extract_mass_key, extract_ctau_from_filename
from pipeline.preprocessing import (
    preprocess_df,
    add_channel_features,
    add_mass_features,
)

def compute_dataframe(
    sel: str,
    inputFiles: Sequence[str | Path],
    feature_list: Sequence[str],
    dataframes_path: str | Path,
    shouldErase: bool = False,
    hide_mass: bool = False,
    hide_mass_sample: Sequence[float] | None = None,
    hide_sample: str | None = None,
) -> list[pd.DataFrame]:
    """
    Build or load the event-level DataFrames used for SuMo training.

    Each ROOT file is read from its ``extrapTree`` tree. The function then:

    1. assigns the NoSel/A/B/C/D multiclass target;
    2. extracts LLP and mediator masses;
    3. applies the common preprocessing and feature engineering;
    4. adds benchmark and decay-channel metadata;
    5. optionally removes hidden samples or hidden LLP masses;
    6. retains only the columns required by the classifier and evaluation;
    7. caches the resulting list of DataFrames.

    Parameters
    ----------
    sel:
        Signal benchmark or benchmark-family name.

    inputFiles:
        Sequence of official ROOT ntuple paths.

    feature_list:
        Ordered classifier input features.

    dataframes_path:
        Pickle path used to cache the processed DataFrame list.

    shouldErase:
        If True, ignore the cache and rebuild all DataFrames.

    hide_mass:
        Enable hidden-sample and hidden-mass filtering.

    hide_mass_sample:
        LLP masses to exclude when ``hide_mass`` is enabled.

    hide_sample:
        Filename substring identifying a benchmark sample to exclude.

    Returns
    -------
    list[pandas.DataFrame]
        One processed DataFrame per accepted ROOT file.
    """

    # Reuse the cached DataFrames unless a full rebuild was requested.
    if os.path.exists(dataframes_path) and not shouldErase:
        print(f"Loading dfs from {dataframes_path} ...")
        with open(dataframes_path, "rb") as f:
            dfs = pickle.load(f)
        return dfs

    dataframes  = []

    for inputFile in inputFiles:
        print('adding input file', inputFile)

        # Hidden-sample studies remove complete benchmark files before ROOT
        # loading and preprocessing.
        if hide_mass:
            if str(hide_sample).lower() in str(inputFile).lower():
                print(f"[INFO] Skipping hidden sample: {hide_sample}")
                continue

        # Official MSVertex samples store event information in extrapTree.
        df = upr.open(inputFile)["extrapTree"].arrays(library="pd")

        # ------------------------------------------------------------------
        # Build the five-class target
        # ------------------------------------------------------------------

        # Class 0 corresponds to events outside all ABCD regions.
        # Classes 1-4 correspond respectively to regions A-D.
        df['class'] = np.zeros(len(df)) # not in A, B, C, D
        df.loc[df['RegionA']>0, 'class']= 1 # in A
        df.loc[df['RegionB']>0, 'class']= 2  # in B
        df.loc[df['RegionC']>0, 'class']= 3  # in C
        df.loc[df['RegionD']>0, 'class']= 4  # in D
        print(sum(df['RegionA']>0), sum(df['class']==1))
        print(sum(df['RegionB']>0), sum(df['class']==2))
        print(sum(df['RegionC']>0), sum(df['class']==3))
        print(sum(df['RegionD']>0), sum(df['class']==4))
        

        # ------------------------------------------------------------------
        # Resolve mass metadata
        # ------------------------------------------------------------------
        mS = extract_llp_mass(inputFile)
        print (f"Mass = {mS} GeV")

        mass_key = extract_mass_key(inputFile)

        if isinstance(mass_key, tuple):
            mediator_mass = mass_key[0]
            llp_mass = mass_key[1]
        else:
            mediator_mass = np.nan
            llp_mass = mass_key

        # ------------------------------------------------------------------
        # Common feature engineering
        # ------------------------------------------------------------------
        df = preprocess_df(df, inputFile, llp_mass)
        df = add_channel_features(df, inputFile)
        df = add_mass_features(df, llp_mass, mediator_mass)

        # Infer the benchmark name from the filename. The explicit ``sel``
        # argument is used as a fallback when the name is ambiguous.
        selection = infer_selection_from_name(inputFile, fallback=sel)

        df["selection"] = selection

        # Hidden-mass studies remove all samples whose LLP mass matches one of
        # the requested values.
        if hide_mass and hide_mass_sample is not None:
            print("hide_mass_sample = ", hide_mass_sample)
            print("mS = ", mS)

            if any(np.isclose(float(mS), float(x)) for x in hide_mass_sample):
                print(f"[INFO] Skipping hidden mass sample: {mS} GeV")
                continue

        # ------------------------------------------------------------------
        # Yield and detector-region diagnostics
        # ------------------------------------------------------------------
        total_weight = df["event_weight"].sum()
        print(f"Total weight: {total_weight}")

        
        # Barrel and endcap masks reproduce the detector acceptance used by
        # the MSVertex analysis.
        barrel_mask = (df["llp1_eta"].abs() < 0.7) & (df["llp1_Lxy"].between(3, 8))   
        endcap_mask = (
        (df["llp1_eta"].abs().between(1.3, 2.5)) &
        (df["llp1_Lz"].abs().between(5, 15)) &
        (df["llp1_Lxy"] < 10))
        
        # Print nominal and weighted Region-A counts in the two detector
        # sections. These checks are useful for validating the masks and units.
        print("Total events in Region A:", sum(df["RegionA"] == 1))
        
        n_events = df.loc[(df["RegionA"] == 1) & barrel_mask, "RegionA"].sum()
        print("Events in Region A AND barrel", n_events)
        
        n_events = df.loc[(df["RegionA"] == 1) & endcap_mask, "RegionA"].sum()
        print("Events in Region A AND endcap", n_events)

        print("Total weight in Region A:", df.loc[df["RegionA"] == 1, "event_weight"].sum())
        print("Weighted events in Region A (barrel):", df.loc[(df["RegionA"] == 1) & barrel_mask, "event_weight"].sum())
        print("Weighted events in Region A (endcap):", df.loc[(df["RegionA"] == 1) & endcap_mask, "event_weight"].sum())
        
        # ------------------------------------------------------------------
        # Retain the model and evaluation columns
        # ------------------------------------------------------------------
        required_columns = list(feature_list) + [
            "class",
            "event_weight",
            "channel",
            "selection",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            # Keep the full DataFrame for backwards compatibility with the
            # original pipeline, while making the schema problem visible.
            print(
                f"{input_file} missing columns: {missing_columns}"
            )
            dataframes.append(df)
            continue

        # Preserve the exact training feature order.
        df = df[required_columns].copy()
        dataframes.append(df)
     
    # Fail explicitly when every input sample was filtered or invalid.
    if not dataframes:
        raise ValueError(
            "No DataFrame was produced from the supplied input files."
        )

    # Build once as a consistency check that all retained DataFrames can be
    # concatenated. The combined object is not returned by this function.
    pd.concat(dataframes, ignore_index=True)

    # Create the cache directory before serialising the processed samples.
    dataframes_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with dataframes_path.open("wb") as file:
        pickle.dump(dataframes, file)

    print(f"[OK] dfs saved -> {dataframes_path}")

    return dataframes

def compute_dataframe_zalp_plus(
    sel: str,
    inputFiles: Sequence[str | Path],
    feature_list: Sequence[str],
    dataframes_path: str | Path,
    shouldErase: bool = False,
) -> list[pd.DataFrame]:
    """
    Build or load model-ready DataFrames for the extended ZALP+ analysis.

    Extended ZALP files use the ``reco`` tree and the ``isSR_NOSYS`` /
    ``isSB_NOSYS`` labels. Files sharing the same LLP mass and lifetime are
    concatenated into a single physical sample before being returned.

    Parameters
    ----------
    sel:
        Signal selection name.

    inputFiles:
        Sequence of extended ZALP ROOT file paths.

    feature_list:
        Ordered classifier input features.

    dataframes_path:
        Pickle path used to cache the grouped DataFrames.

    shouldErase:
        If True, ignore the cache and rebuild the DataFrames.

    Returns
    -------
    list[pandas.DataFrame]
        One grouped DataFrame per unique mass-lifetime point.
    """

    # Reuse the cached grouped DataFrames unless a rebuild was requested.
    if os.path.exists(dataframes_path) and not shouldErase:
        print(f"Loading dfs from {dataframes_path} ...")
        with open(dataframes_path, "rb") as f:
            dfs = pickle.load(f)
        return dfs

    # Multiple ROOT files can correspond to the same physical mass-lifetime
    # point. Store them temporarily under a common key.
    grouped_dfs = defaultdict(list)

    for inputFile in inputFiles:
        print("adding input file", inputFile)

        # Extended ZALP samples store event information in the reco tree.
        df = upr.open(inputFile)["reco"].arrays(library="pd")

        # ------------------------------------------------------------------
        # Build the SR/SB target
        # ------------------------------------------------------------------

        # Class 0 corresponds to events outside both regions.
        # Class 1 is the signal region and class 2 is the sideband.
        df["class"] = np.zeros(len(df), dtype=int)

        df.loc[df["isSR_NOSYS"] > 0, "class"] = 1
        df.loc[df["isSB_NOSYS"] > 0, "class"] = 2

        print(sum(df["isSR_NOSYS"] > 0), sum(df["class"] == 1))
        print(sum(df["isSB_NOSYS"] > 0), sum(df["class"] == 2))

        # ------------------------------------------------------------------
        # Convert one-element awkward-array branches to scalars
        # ------------------------------------------------------------------
        for feature in feature_list:
            print(feature)
            df[feature] = awkward_to_scalar(df[feature])

        df["truth_alp_m"] = awkward_to_scalar(df["truth_alp_m"])
        df["truth_alp_properLifetime"] = awkward_to_scalar(df["truth_alp_properLifetime"])

        # ------------------------------------------------------------------
        # Resolve mass and lifetime metadata
        # ------------------------------------------------------------------
        mass_values = pd.Series(df["truth_alp_m"]).dropna().unique()
        ctau_values = pd.Series(df["truth_alp_properLifetime"]).dropna().unique()

        # A single ROOT file is expected to contain exactly one LLP mass.
        if len(mass_values) != 1:
            raise ValueError(
                f"Expected one unique truth_alp_m in {inputFile}, got {mass_values[:10]}"
            )

        # The nominal cτ used for grouping is encoded in the filename.
        ctau = extract_ctau_from_filename(inputFile)

        # Convert the ROOT mass branch from MeV to GeV.
        llp_mass = float(mass_values[0]) / 1000.0

        # Rounded keys avoid grouping failures due to floating-point noise.
        mass_key = round(llp_mass, 4)
        ctau_key = round(ctau, 4)

        print(f"Mass = {llp_mass} GeV")
        print(f"ctau = {ctau}")

        mediator_mass = np.nan

        # ------------------------------------------------------------------
        # Build transverse decay length
        # ------------------------------------------------------------------
        df["truth_alp_decayVtxX"] = awkward_to_scalar(df["truth_alp_decayVtxX"])
        df["truth_alp_decayVtxY"] = awkward_to_scalar(df["truth_alp_decayVtxY"])

        df["truth_alp_Lxy"] = np.sqrt(
            df["truth_alp_decayVtxX"]**2 + df["truth_alp_decayVtxY"]**2
        )

        print(df["truth_alp_Lxy"].head())

        # ------------------------------------------------------------------
        # Common preprocessing
        # ------------------------------------------------------------------
        df = preprocess_df(
            df,
            inputFile,
            llp_mass,
            extend_zalp=True,
        )

        # Store physical metadata required by grouping and downstream plots.
        df["selection"] = sel
        df["mass"] = llp_mass
        df["ctau"] = ctau

        total_weight = df["weight_total_NOSYS"].sum()
        print(f"Total weight: {total_weight}")

        print("Total events in isSR_NOSYS:", sum(df["isSR_NOSYS"] == 1))


        # ------------------------------------------------------------------
        # Retain useful training and evaluation columns
        # ------------------------------------------------------------------
        cols_to_keep = list(feature_list) + [
            "class",
            "weight_total_NOSYS",
            "truth_alp_Lxy",
            "selection",
            "mass",
            "ctau",
        ]

        missing = [c for c in cols_to_keep if c not in df.columns]
        if missing:
            raise KeyError(f"Missing columns in {inputFile}: {missing}")

        df = df[cols_to_keep].copy()

        # Keep each file under its physical mass-lifetime key until the final
        # concatenation step.
        grouped_dfs[(mass_key, ctau_key)].append(df)


    # ----------------------------------------------------------------------
    # Concatenate files representing the same mass-lifetime point
    # ----------------------------------------------------------------------
    dfs = []

    for (mass_key, ctau_key), df_list in grouped_dfs.items():
        df_group = pd.concat(df_list, ignore_index=True)

        print(
            f"[GROUPED] mass={mass_key} GeV | ctau={ctau_key} | "
            f"n_files={len(df_list)} | n_events={len(df_group)} | "
            f"total_weight={df_group['weight_total_NOSYS'].sum()}"
        )

        dfs.append(df_group)

    os.makedirs(os.path.dirname(dataframes_path), exist_ok=True)

    with open(dataframes_path, "wb") as f:
        pickle.dump(dfs, f)

    print(f"[OK] dfs saved -> {dataframes_path}")

    return dfs

def infer_selection_from_name(
    file_path: str | Path,
    fallback: str | None = None,
) -> str:
    """
    Infer the benchmark name from a ROOT file path.

    Parameters
    ----------
    file_path:
        ROOT path or filename containing benchmark-specific tokens.

    fallback:
        Value returned when no known token is found.

    Returns
    -------
    str
        One of ``ZALP``, ``ZH``, ``HZZd``, ``HSS`` or ``HChiChi``.

    Raises
    ------
    ValueError
        If no benchmark can be inferred and no fallback was supplied.
    """

    name = str(file_path).lower()

    if "hchichi" in name or "mchi" in name:
        return "HChiChi"

    if "hzzd" in name:
        return "HZZd"

    if "zalp" in name or "alp" in name:
        return "ZALP"

    if "hss" in name or "mh" in name and "ms" in name:
        return "HSS"

    if "zh" in name:
        return "ZH"

    if fallback is not None:
        return fallback

    raise ValueError(f"Cannot infer selection from file: {file_path}")

def weighted_prob_fraction(
    proba: np.ndarray,
    weights: np.ndarray,
    mask: np.ndarray,
    class_idx: int,
    total_weight: float,
) -> float:
    """
    Compute the weighted probability fraction for one class.

    Each selected event contributes its event weight multiplied by the
    classifier probability assigned to ``class_idx``. The sum is normalised by
    the total sample weight.

    Parameters
    ----------
    proba:
        Probability array with shape ``(n_events, n_classes)``.

    weights:
        Event-weight array with shape ``(n_events,)``.

    mask:
        Boolean mask selecting the events included in the calculation.

    class_idx:
        Class-probability column to evaluate.

    total_weight:
        Sum of the event weights for the full sample.

    Returns
    -------
    float
        Weighted probability fraction normalised by ``total_weight``.

    Raises
    ------
    ValueError
        If ``total_weight`` is not positive.
    """

    if total_weight <= 0:
        raise ValueError(f"total_weight must be positive, got {total_weight}")

    return float((weights[mask] * proba[mask, class_idx]).sum() / total_weight)
    # return float((weights[mask] * proba[mask, :, class_idx]).sum() / total_weight)

def awkward_to_scalar(series):
    """
    Convert one-element awkward-array entries into scalar floating values.

    ROOT branches may be represented as event-level arrays such as ``[x]``.
    This helper converts:

    - ``[x]`` into ``x``;
    - an empty list into ``NaN``;
    - an already scalar pandas column into numeric values.

    Parameters
    ----------
    series:
        pandas Series backed either by an awkward array or scalar values.

    Returns
    -------
    pandas.Series
        Float64 Series aligned with the original index.
    """

    # Ordinary pandas columns do not expose the awkward extension-array data.
    if not hasattr(series.array, "_data"):
        return pd.to_numeric(series, errors="coerce")

    # Access the underlying awkward array, keep the first element of each
    # event-level list and replace missing entries with NaN.
    arr = series.array._data      
    arr = ak.firsts(arr)       
    arr = ak.fill_none(arr, np.nan) 
    
    return pd.Series(ak.to_numpy(arr), index=series.index, dtype="float64")