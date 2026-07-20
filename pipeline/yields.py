from __future__ import annotations

"""
Yield computation utilities for the MSVertex surrogate-model analysis.

This module evaluates a trained classifier on official ntuples, standalone
samples, or extended ZALP samples. It computes reference and BDT yields,
produces detailed validation logs, and caches the resulting DataFrame.

The nominal BDT yield is obtained by summing the predicted probability of each
analysis region over all events. Hard-count yields based on the most probable
class are retained only as a diagnostic quantity.
"""

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import uproot4 as up
import os
import pickle


from tools.detector_masks import build_detector_masks_one_particle
from tools.mass_ctau import extract_mass_key, compute_mean_ctau, extract_ctau_from_filename
from pipeline.preprocessing import (
    preprocess_df,
    add_channel_features,
    add_mass_features,
)

from tools.computations import weighted_prob_fraction, awkward_to_scalar

REGION_EFFICIENCY = {
    "barrel": 0.73,
    "endcap": 0.91,
}

CLASS_ID = {
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
}

CLASS_ID_zalp = {
    "isSR_NOSYS": 1,
    "isSB_NOSYS": 2,
}

def compute_yields(
    sel,
    inputFiles,
    scaler,
    featureList,
    df_res_file,
    txt_log_path,
    classifier=None,
    shouldErase=False,
    standalone=False,
    ctau_map=None,
    train_data=None,
    zalp_extend=False,
):
    """
    Compute signal yields for all requested samples.

    The function supports two input configurations:

    1. Ntuple mode:
       ``inputFiles`` is a sequence of ROOT file paths. Each file is opened,
       converted into a pandas DataFrame and processed independently.

    2. Standalone mode:
       ``inputFiles`` is a single event-level DataFrame containing several
       generated signal points. Events are first grouped according to their
       sample metadata before each group is processed independently.

    Previously computed results can be loaded from a pickle cache to avoid
    repeating ROOT reading, preprocessing and classifier inference.

    Parameters
    ----------
    sel:
        Signal benchmark or benchmark-family name.

    inputFiles:
        Sequence of ROOT file paths in ntuple mode, or a complete standalone
        event DataFrame when ``standalone`` is True.

    scaler:
        Fitted scaler used to reproduce the feature preprocessing applied
        during classifier training.

    featureList:
        Ordered list of model-input features.

    df_res_file:
        Path of the pickle file used to save or reload the resulting yield
        DataFrame.

    txt_log_path:
        Path of the text file receiving detailed processing and yield logs.

    classifier:
        Trained classifier exposing a ``predict_proba`` method.

    shouldErase:
        If True, ignore any existing cached result and recompute all yields.

    standalone:
        If True, process grouped samples from a standalone DataFrame instead
        of reading individual ROOT files.

    ctau_map:
        Optional mapping used by standalone debug and lifetime-matching logic.

    train_data:
        Optional training information passed to ``process_yields``. This
        argument is retained for compatibility with the wider pipeline.

    zalp_extend:
        If True, enable the extended ZALP input format and combine files
        corresponding to the same mass and lifetime point.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing one row per processed sample. In extended ZALP
        mode, rows sharing the same mass and lifetime are combined.
    """

    results = []
    
    # Reuse a previously computed yield DataFrame unless an explicit
    # recomputation was requested.
    if os.path.exists(df_res_file) and not shouldErase:
        print(f"Loading results dataframe from {df_res_file}")

        with open(df_res_file, "rb") as f:
            df_res = pickle.load(f)
        return df_res
    
    else:
        # Open one log file for the complete yield-computation run.
        # The local logger writes each message both to the terminal and to disk.
        with open(txt_log_path, "w", encoding="utf-8") as logf:
            def log(*args, **kwargs):
                """Print a message to standard output and to the run log."""
                print(*args, **kwargs)
                print(*args, **kwargs, file=logf)

            # ================================================================
            # Standalone mode
            # ================================================================
            #
            # inputFiles is an event-level DataFrame containing several physical
            # samples. Events are grouped by filename, mass, lifetime and optional
            # sample metadata before being processed independently.
            if standalone:
                log("Running compute_yields in standalone mode")
                grouped_samples = build_groups_from_standalone_df(inputFiles)
            
                for meta, df_group in grouped_samples:
                    sample_label = str(meta.get("filename", "unknown_sample"))
            
                    row = process_yields(
                        sel=sel,
                        df=df_group,
                        sample_label=sample_label,
                        scaler=scaler,
                        featureList=featureList,
                        classifier=classifier,
                        input_ref=None,
                        meta=meta,
                        log=log,
                        standalone=True,
                        ctau_map=ctau_map,
                        train_data=train_data, 
                        zalp_extend=zalp_extend,
                    )

                    # A None result means that the sample was skipped because it
                    # could not be processed safely.
                    if row is not None:
                        results.append(row)
    
            # ================================================================
            # Official ntuple mode
            # ================================================================
            #
            # inputFiles is a sequence of ROOT paths. Each file corresponds to one
            # sample and is opened and evaluated independently.
            else:
                for inputFile in inputFiles:
                    log(f"\nprepare input file {Path(inputFile).name}")

                    # Standard MSVertex ntuples use extrapTree, while 
                    # extended ZALP files use reco.
                    try:
                        df = up.open(inputFile)["extrapTree"].arrays(library="pd")
                    except:
                        df = up.open(inputFile)["reco"].arrays(library="pd")
    
                    row = process_yields(
                        sel=sel,
                        df=df,
                        sample_label=Path(inputFile).name,
                        scaler=scaler,
                        featureList=featureList,
                        classifier=classifier,
                        input_ref=inputFile,
                        meta=None,
                        log=log,
                        train_data=train_data, 
                        zalp_extend=zalp_extend,
                    )
                    if row is not None:
                        results.append(row)
    
        # Convert sample-level dictionaries into the common result DataFrame used
        # by the limit computation pipeline.
        df_res = pd.DataFrame(results)

        # Extended ZALP samples can be split across several ROOT files for the same
        # physical mass-lifetime point. Their yields are therefore summed here.
        if zalp_extend:
            df_res = reduce_yields_by_mass_ctau(df_res)
    
        # Cache the result
        with open(df_res_file, "wb") as f:
            pickle.dump(df_res, f)
    
        print(f"\nSaved: {df_res_file}")
        print(f"Log saved: {txt_log_path}")
    
        return df_res

def process_yields(
    sel,
    df,
    sample_label,
    scaler,
    featureList,
    classifier=None,
    input_ref=None,
    meta=None,
    log=None,
    standalone=False,
    ctau_map=None,
    train_data=None,
    zalp_extend=False,
):
    """
    Process one signal sample and compute all available yield definitions.

    The function performs the complete sample-level inference workflow:

    1. Clean the input DataFrame.
    2. Resolve the sample mass, lifetime and decay channel.
    3. Build detector-region masks.
    4. Apply the training preprocessing and classifier.
    5. Compute BDT, truth-level and weighted yields.
    6. Return one serialisable result dictionary.

    Three input configurations are supported:

    - standard ntuple mode;
    - standalone generated samples;
    - extended ZALP ntuples.

    Parameters
    ----------
    sel:
        Signal benchmark or benchmark-family name.

    df:
        Event-level DataFrame for one physical sample.

    sample_label:
        Readable sample identifier, generally the input filename.

    scaler:
        Fitted scaler used during model training.

    featureList:
        Ordered list of classifier input features.

    classifier:
        Trained classifier exposing a ``predict_proba`` method.

    input_ref:
        Original input path in ntuple mode. It is used to extract sample
        metadata such as the mass and proper decay length.

    meta:
        Optional metadata dictionary associated with a standalone sample.

    log:
        Logging callable. Defaults to the built-in ``print`` function.

    standalone:
        If True, interpret ``df`` as a grouped standalone sample.

    ctau_map:
        Optional lifetime map used by the standalone debug-selection logic.

    train_data:
        Reserved compatibility argument passed by the wider pipeline.

    zalp_extend:
        If True, use the extended ZALP schema and its SR/SB classes.

    Returns
    -------
    dict or None
        Dictionary containing sample metadata and computed yields.

        ``None`` is returned when the sample cannot be processed safely, for
        example because a required weight column is missing, no events remain
        after cleaning or the total event weight is not positive.
    """

    if log is None:
        log = print

    df = df.copy()

    # ============================================================
    # Basic cleaning
    # ============================================================

    # Standard ntuples require event_weight to compute weighted yields.
    # Standalone and extended ZALP samples use different conventions.
    if "event_weight" not in df.columns and not standalone and not zalp_extend:
        log(f"[WARNING] Missing 'event_weight' for {sample_label}, sample skipped")
        return None

    # Remove events with undefined nominal weights in the standard ntuple configuration.
    if not standalone and not zalp_extend:
        df = df[~np.isnan(df["event_weight"])].copy()

    # Stop before preprocessing when no valid event remains.
    if df.empty:
        log(f"[WARNING] Empty dataframe after cleaning for {sample_label}, sample skipped")
        return None

    # ============================================================
    # Mass / cτ / channel metadata
    # ============================================================

    # Resolve both the plotting/grouping mass key and the physical LLP mass.
    # Depending on the benchmark, mass_key can be either a scalar LLP mass or
    # a tuple containing the mediator and LLP masses.
    mass_key, m_llp = resolve_sample_mass(
        sel=sel,
        df=df,
        input_ref=input_ref,
        standalone=standalone,
        sample_label=sample_label,
        log=log,
    )

    total_event = len(df)

    # Standalone samples are evaluated as unweighted generated events.
    if standalone:
        total_weight = 0.0
        weights = None

    # Extended ZALP ntuples use the total nominal event-weight branch.
    elif zalp_extend:
        weights = df["weight_total_NOSYS"].to_numpy(dtype=float)
        total_weight = float(np.sum(weights))

        if total_weight <= 0:
            log(f"[WARNING] total_weight = 0 for {sample_label}, sample skipped")
            return None

    # Standard MSVertex ntuples use event_weight.
    else:
        weights = df["event_weight"].to_numpy(dtype=float)
        total_weight = float(np.sum(weights))

        if total_weight <= 0:
            log(f"[WARNING] total_weight = 0 for {sample_label}, sample skipped")
            return None

    # Resolve the proper decay length from the relevant source.
    if zalp_extend:
        ctau = extract_ctau_from_filename(input_ref)
    else:
        ctau = resolve_sample_ctau(
            df=df,
            input_ref=input_ref,
            m_llp=m_llp,
            standalone=standalone,
        )

    # Resolve the physical decay channel when the benchmark provides one.
    channel = resolve_sample_channel(
        sel=sel,
        df=df,
        sample_label=sample_label,
        standalone=standalone,
    )

    # ============================================================
    # Detector masks
    # ============================================================

    if not zalp_extend:
        # Select events whose LLP decay position lies in the barrel or endcap
        # detector regions used by the MSVertex analysis.
        barrel_mask, endcap_mask = build_detector_masks_one_particle(df, standalone=standalone)
    else:
        # Extended ZALP uses SR/SB classes directly and does not split yields
        # into barrel and endcap regions.
        barrel_mask, endcap_mask = True, True

        # Some ROOT branches are stored as one-element awkward arrays.
        # Convert them to scalars before building derived variables.
        for feature in featureList:
            try:
                df[feature] = awkward_to_scalar(df[feature])
            except:
                # Preserve columns that are already scalar or incompatible
                # with the conversion helper.
                continue

        df["truth_alp_decayVtxX"] = awkward_to_scalar(df["truth_alp_decayVtxX"])
        df["truth_alp_decayVtxY"] = awkward_to_scalar(df["truth_alp_decayVtxY"])

        # Build the transverse decay length required by the ZALP feature set.
        df["truth_alp_Lxy"] = np.sqrt(
          df["truth_alp_decayVtxX"]**2 + df["truth_alp_decayVtxY"]**2
        )

    # Select whether detailed debugging should be printed for this sample.
    should_print_df = should_print_debug_sample(
        standalone=standalone,
        df=df,
        mass_key=mass_key,
        ctau_map=ctau_map,
    )

    # Standard ntuple samples are always printed for detailed comparison with
    # the reference yields.
    if not standalone:
        should_print_df = True

    # ============================================================
    # Preprocessing + prediction
    # ============================================================

    # Apply the same feature engineering and unit conversions used during
    # training.
    df_proc = preprocess_df(
        df=df,
        input_file=str(input_ref or sample_label),
        llp_mass=m_llp,
        standalone=standalone,
        extend_zalp=zalp_extend,
    )

    # Add explicit mass features. For single-mass samples, mediator_mass is
    # undefined and represented by NaN.
    mediator_mass = mass_key[0] if isinstance(mass_key, tuple) else np.nan
    df_proc = add_mass_features(df_proc, m_llp, mediator_mass)

    # Preserve the exact training feature order before applying the scaler.
    X = scaler.transform(df_proc[featureList].values)

    # Predict one probability per analysis class and per event.
    proba_final = classifier.predict_proba(X)

    # ============================================================
    # BDT yields
    # ============================================================

    # Nominal BDT yields are obtained by summing class probabilities over all
    # selected events. Each event can therefore contribute fractionally to
    # several regions.
    signal_dict_bdt_nominal = compute_bdt_nominal_yields(
        proba=proba_final,
        barrel_mask=barrel_mask,
        endcap_mask=endcap_mask,
        zalp_extend=zalp_extend,
    )

    # Hard-count yields assign each event exclusively to the class with the
    # highest predicted probability. They are retained for diagnostic checks.
    signal_dict_bdt_hardcount = compute_bdt_hardcount_yields(
        proba=proba_final,
        barrel_mask=barrel_mask,
        endcap_mask=endcap_mask,
        zalp_extend=zalp_extend,
    )

    # ============================================================
    # REAL yields, only in ntuple mode
    # ============================================================

    if not standalone:
        # Compute reference weighted yields from the original analysis labels.
        signal_dict_real_weight = compute_real_weighted_yields(
            df=df,
            barrel_mask=barrel_mask,
            endcap_mask=endcap_mask,
            zalp_extend=zalp_extend,
        )

        # Compute unweighted reference event counts from the truth labels.
        signal_dict_real_nominal = compute_real_nominal_yields(
            df=df,
            barrel_mask=barrel_mask,
            endcap_mask=endcap_mask,
            zalp_extend=zalp_extend,
        )

        # Apply event weights to the classifier probabilities.
        signal_dict_bdt_weight = compute_bdt_weighted_yields(
            proba=proba_final,
            weights=weights,
            total_weight=total_weight,
            barrel_mask=barrel_mask,
            endcap_mask=endcap_mask,
            zalp_extend=zalp_extend,
        )

        # Use the appropriate summary format.
        if zalp_extend:
            log_yield_summary_zalp(
                log=log,
                mass_key=mass_key,
                m_llp=m_llp,
                total_event=total_event,
                total_weight=total_weight,
                real_nominal=signal_dict_real_nominal,
                bdt_nominal=signal_dict_bdt_nominal,
                real_weight=signal_dict_real_weight,
                bdt_weight=signal_dict_bdt_weight,
            )

        else:
            log_yield_summary(
                log=log,
                mass_key=mass_key,
                m_llp=m_llp,
                total_event=total_event,
                total_weight=total_weight,
                real_nominal=signal_dict_real_nominal,
                bdt_nominal=signal_dict_bdt_nominal,
                real_weight=signal_dict_real_weight,
                bdt_weight=signal_dict_bdt_weight,
            )

    else:
        # Standalone samples do not contain official region labels or event
        # weights, so only nominal BDT yields can be computed.
        signal_dict_real_weight = None
        signal_dict_real_nominal = None
        signal_dict_bdt_weight = None

        if should_print_df:
            log("=================== BDT =========================")
            log("\nsignal dict bdt hardcount:")
            for key, value in signal_dict_bdt_hardcount.items():
                log(f"  {key}: {value:.2f}")

            log("\nsignal dict bdt nominal:")
            for key, value in signal_dict_bdt_nominal.items():
                log(f"  {key}: {value:.2f}")
            log("=================================================")

    # ============================================================
    # Debug block
    # ============================================================

    # Print detailed predictions only for the standard ABCD-region workflow.
    # The ZALP extension uses a separate SR/SB summary.
    if should_print_df and not zalp_extend:
        print_debug_prediction_summary(
            m_llp=m_llp,
            ctau=ctau,
            df_proc=df_proc,
            feature_list=featureList,
            barrel_mask=barrel_mask,
            endcap_mask=endcap_mask,
            proba_final=proba_final,
            signal_dict_bdt_nominal=signal_dict_bdt_nominal,
        )

    # ============================================================
    # Output row
    # ============================================================

    # Store all sample-level information in a serialisable dictionary. This
    # dictionary becomes one row of the final yield DataFrame.
    row = {
        "file": sample_label,
        "mass": m_llp,
        "mass_key": mass_key,
        "ctau": ctau,
        "channel": channel,
        "total_event": total_event,
        "total_weight": total_weight,
        "base_event_weight": weights if weights is not None else 0,
        "signal_dict_real_weight": signal_dict_real_weight,
        "signal_dict_real_nominal": signal_dict_real_nominal,
        "signal_dict_bdt_weight": signal_dict_bdt_weight,
        "signal_dict_bdt_nominal": signal_dict_bdt_nominal,
    }

    # Preserve any additional grouping metadata attached to standalone samples.
    if meta is not None:
        row.update(meta)

    return row

def build_groups_from_standalone_df(df_all):
    """
    Split a standalone event DataFrame into individual physical samples.

    Events are always grouped by:

    - source filename;
    - LLP mass;
    - proper decay length.

    The mediator mass and decay channel are added to the grouping key only
    when the corresponding columns exist and contain at least one non-missing
    value. This prevents physically distinct samples from being merged while
    keeping the grouping logic compatible with benchmarks that do not define
    these optional metadata fields.

    Parameters
    ----------
    df_all:
        Event-level standalone DataFrame containing sample metadata.

    Returns
    -------
    list
        List of ``(metadata, dataframe)`` pairs.

        ``metadata`` is a dictionary containing the grouping values for one
        physical sample, and ``dataframe`` contains a copy of the events
        belonging to that sample.
    """

    group_cols = ["filename", "m_llp", "ctau"]

    # Include the mediator mass only when it is available. Some benchmarks
    # define only the LLP mass, so an entirely empty column should not become
    # part of the grouping key.
    if "m_mediator" in df_all.columns and not df_all["m_mediator"].isna().all():
        group_cols.append("m_mediator")

    # Keep different decay channels separate when channel information exists.
    # This is required for HChiChi samples.
    if "channel" in df_all.columns and not df_all["channel"].isna().all():
        group_cols.append("channel")

    groups = []

    # dropna=False preserves samples whose optional metadata is missing.
    # sort=False retains the original order in which samples appear.
    for keys, df_group in df_all.groupby(group_cols, dropna=False, sort=False):

        # With several grouping columns, pandas returns the group values as a
        # tuple. Map each value back to its column name to build readable
        # sample metadata.
        col = dict(zip(group_cols, keys))

        groups.append((col, df_group.copy()))

    return groups

def resolve_sample_mass(
    sel: str,
    df: pd.DataFrame,
    input_ref: str | Path | None,
    standalone: bool,
    sample_label: str,
    log: Callable[..., None],
) -> tuple[float | tuple[float, float], float]:
    """
    Resolve the sample mass identifier and the physical LLP mass.

    The source of the mass information depends on the active input mode:

    - In standalone mode, masses are read directly from DataFrame columns.
    - In ntuple mode, masses are extracted from the input filename.

    The returned ``mass_key`` is used to group and label signal points. It can
    be either:

    - a scalar LLP mass for single-mass benchmarks;
    - a ``(mediator_mass, llp_mass)`` tuple for benchmarks that depend on two
      independent masses.

    Parameters
    ----------
    sel:
        Signal benchmark or benchmark-family name. It determines how masses
        are parsed from ntuple filenames.

    df:
        Event-level DataFrame associated with one physical sample.

    input_ref:
        Original ntuple path. Required only when ``standalone`` is False.

    standalone:
        If True, read mass metadata directly from ``df``.

    sample_label:
        Readable sample identifier used in warning and error messages.

    log:
        Logging callable used to report missing metadata.

    Returns
    -------
    tuple
        ``(mass_key, m_llp)``, where ``mass_key`` is either a scalar LLP mass
        or a ``(mediator_mass, llp_mass)`` tuple, and ``m_llp`` is always the
        LLP mass as a float.

    Raises
    ------
    ValueError
        If the LLP mass is missing in standalone mode, or if ``input_ref`` is
        not provided in ntuple mode.
    """

    # ============================================================
    # Standalone mode
    # ============================================================

    if standalone:
        # Every standalone sample must provide the physical LLP mass.
        if "m_llp" not in df.columns:
            log(f"[WARNING] Missing 'm_llp' for {sample_label}, sample skipped")
            raise ValueError(f"Missing 'm_llp' for standalone sample {sample_label}")

        # All rows in df are expected to belong to the same grouped sample,
        # so the first row is sufficient to recover the shared mass metadata.
        m_llp = float(df["m_llp"].iloc[0])

        # Some benchmarks depend on both a mediator mass and an LLP mass.
        # Preserve both values in the grouping key when mediator information
        # is available.
        if "m_mediator" in df.columns and not pd.isna(df["m_mediator"].iloc[0]):
            mediator_mass = float(df["m_mediator"].iloc[0])
            mass_key = (mediator_mass, m_llp)
        
        # Benchmarks without a mediator mass are grouped directly by LLP mass.
        else:
            mass_key = m_llp

        return mass_key, m_llp

    # ============================================================
    # Ntuple mode
    # ============================================================

    # Filename-based mass extraction requires the original input path.
    if input_ref is None:
        raise ValueError("input_ref is required in ntuple mode")

    # Parse the benchmark-specific mass information from the ntuple filename.
    mass_key = extract_mass_key(input_ref, sel=sel)

    # For two-mass benchmarks, the second tuple element corresponds to the
    # physical LLP mass.
    if isinstance(mass_key, tuple):
        return mass_key, float(mass_key[1])

    # For single-mass benchmarks, the grouping key is already the LLP mass.
    return mass_key, float(mass_key)

def resolve_sample_ctau(
    df: pd.DataFrame,
    input_ref: str | Path | None,
    m_llp: float,
    standalone: bool,
) -> float:
    """
    Resolve the proper decay length of one signal sample.

    The lifetime source depends on the active input mode:

    - In standalone mode, ``ctau`` is read directly from the sample DataFrame.
    - In ntuple mode, the mean proper decay length is computed from the
      original input file.

    Parameters
    ----------
    df:
        Event-level DataFrame associated with one physical sample.

    input_ref:
        Original ntuple path. Required only when ``standalone`` is False.

    m_llp:
        Physical LLP mass. This argument is currently retained for interface
        consistency with the wider pipeline, although it is not used directly
        in this function.

    standalone:
        If True, read the lifetime from the ``ctau`` DataFrame column.

    Returns
    -------
    float
        Proper decay length of the sample. ``numpy.nan`` is returned when the
        standalone DataFrame does not contain a ``ctau`` column.

    Raises
    ------
    ValueError
        If ``input_ref`` is missing in ntuple mode.
    """

    # ============================================================
    # Standalone mode
    # ============================================================

    if standalone:
        # All rows are expected to belong to the same grouped physical sample,
        # so the first row contains the shared lifetime metadata.
        if "ctau" in df.columns:
            return float(df["ctau"].iloc[0])

        return np.nan

    # ============================================================
    # Ntuple mode
    # ============================================================

    # Filename or event-based lifetime extraction requires the original
    # ntuple path.
    if input_ref is None:
        raise ValueError("input_ref is required to compute cτ in ntuple mode")

    # Compute the representative proper decay length using the dedicated
    # benchmark-independent helper.
    return compute_mean_ctau(input_ref)

def resolve_sample_channel(
    sel: str,
    df: pd.DataFrame,
    sample_label: str,
    standalone: bool,
) -> str | float:
    """
    Resolve the physical decay channel associated with one sample.

    Channel information is obtained differently depending on the input mode:

    - In standalone mode, the channel is read directly from the DataFrame.
    - In ntuple mode, only HChiChi samples require channel identification, so
      the channel is inferred from the sample filename.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    df:
        Event-level DataFrame corresponding to one physical sample.

    sample_label:
        Readable sample identifier, generally the input filename.

    standalone:
        If True, read the channel directly from the DataFrame.

    Returns
    -------
    str or float
        Decay-channel label when available. ``numpy.nan`` is returned for
        benchmarks without channel information.
    """

    # Standalone samples already carry their metadata in dedicated columns.
    if standalone:
        if "channel" in df.columns:
            return df["channel"].iloc[0]
        return np.nan

    # Only HChiChi contains several decay channels that must be distinguished.
    if sel != "HChiChi":
        return np.nan

    # Infer the HChiChi channel from the sample filename.
    return channel_from_name(sample_label)

def channel_from_name(sample_label: str):
    """
    Infer an HChiChi decay channel from a sample filename.

    The matching is intentionally based on lowercase filename tokens so that
    different naming conventions remain supported.

    Parameters
    ----------
    sample_label:
        Sample filename or another string containing the channel identifier.

    Returns
    -------
    str or None
        One of ``"tautaunu"``, ``"bb"`` or ``"cbs"``. ``None`` is returned
        when no supported channel token is found.
    """

    if not isinstance(sample_label, str):
        return None

    label = sample_label.lower()

    # Tau-channel files may use either "tau" or the shortened "ttnu" token.
    if "tau" in label or "ttnu" in label:
        return "tautaunu"

    # Bottom-quark samples may appear as either "bb" or "bbnu".
    elif "bb" in label or "bbnu" in label:
        return "bb"
    
    # Charm-bottom-strange final state.
    elif "cbs" in label:
        return "cbs"

    return None

def compute_bdt_nominal_yields(
    proba: np.ndarray,
    barrel_mask: pd.Series,
    endcap_mask: pd.Series,
    zalp_extend=False,
) -> dict[str, float]:
    """
    Compute nominal BDT yields from soft class probabilities.

    Each event contributes fractionally to every predicted class. The yield in
    one analysis region is therefore the sum of the corresponding predicted
    probabilities over all selected events.

    In the standard MSVertex configuration, class probabilities are summed
    independently in the barrel and endcap detector regions, then multiplied
    by the associated reconstruction efficiencies.

    In extended ZALP mode, the output contains only signal-region and
    sideband yields and no barrel/endcap efficiency correction is applied.

    Parameters
    ----------
    proba:
        Array with shape ``(n_events, n_classes)`` returned by
        ``classifier.predict_proba``.

    barrel_mask:
        Boolean mask selecting barrel events.

    endcap_mask:
        Boolean mask selecting endcap events.

    zalp_extend:
        If True, use the two-region extended ZALP convention.

    Returns
    -------
    dict[str, float]
        Nominal soft-probability yields for all relevant analysis regions.
    """

    if zalp_extend:
        return {
            "isSR": float(proba[:, 1].sum()),
            "isSB": float(proba[:, 2].sum()),
        }

    else:
        # Restrict the event-probability array to the detector region in which the
        # LLP decay is reconstructed.
        barrel = proba[barrel_mask]
        endcap = proba[endcap_mask]

        return {
            "A1": float(barrel[:, 1].sum()) * REGION_EFFICIENCY["barrel"],
            "B1": float(barrel[:, 2].sum()) * REGION_EFFICIENCY["barrel"],
            "C1": float(barrel[:, 3].sum()) * REGION_EFFICIENCY["barrel"],
            "D1": float(barrel[:, 4].sum()) * REGION_EFFICIENCY["barrel"],

            "A2": float(endcap[:, 1].sum()) * REGION_EFFICIENCY["endcap"],
            "B2": float(endcap[:, 2].sum()) * REGION_EFFICIENCY["endcap"],
            "C2": float(endcap[:, 3].sum()) * REGION_EFFICIENCY["endcap"],
            "D2": float(endcap[:, 4].sum()) * REGION_EFFICIENCY["endcap"],
        }

def compute_bdt_hardcount_yields(
    proba: np.ndarray,
    barrel_mask: pd.Series,
    endcap_mask: pd.Series,
    zalp_extend=False,
) -> dict[str, float]:
    """
    Compute diagnostic BDT yields from hard class assignments.

    Each event is assigned exclusively to the class with the largest predicted
    probability. These hard-count yields are mainly used for diagnostic
    comparisons with the nominal soft-probability yields.

    Parameters
    ----------
    proba:
        Array with shape ``(n_events, n_classes)`` containing the predicted
        class probabilities.

    barrel_mask:
        Boolean mask selecting barrel events.

    endcap_mask:
        Boolean mask selecting endcap events.

    zalp_extend:
        If True, use the extended ZALP signal-region/sideband convention.

    Returns
    -------
    dict[str, float]
        Hard-count yields for all relevant analysis regions.
    """

    # Convert the probability vector of each event into one exclusive class.
    pred_class = np.argmax(proba, axis=1)

    if zalp_extend:
        return {
            "isSR": float(((pred_class == 1)).sum()),
            "isSB": float(((pred_class == 2)).sum()),
        }
    else:
        return {
            "A1": float(((pred_class == 1) & barrel_mask).sum()) * REGION_EFFICIENCY["barrel"],
            "B1": float(((pred_class == 2) & barrel_mask).sum()) * REGION_EFFICIENCY["barrel"],
            "C1": float(((pred_class == 3) & barrel_mask).sum()) * REGION_EFFICIENCY["barrel"],
            "D1": float(((pred_class == 4) & barrel_mask).sum()) * REGION_EFFICIENCY["barrel"],

            "A2": float(((pred_class == 1) & endcap_mask).sum()) * REGION_EFFICIENCY["endcap"],
            "B2": float(((pred_class == 2) & endcap_mask).sum()) * REGION_EFFICIENCY["endcap"],
            "C2": float(((pred_class == 3) & endcap_mask).sum()) * REGION_EFFICIENCY["endcap"],
            "D2": float(((pred_class == 4) & endcap_mask).sum()) * REGION_EFFICIENCY["endcap"],
        }

def compute_bdt_weighted_yields(
    proba: np.ndarray,
    weights: np.ndarray,
    total_weight: float,
    barrel_mask: pd.Series,
    endcap_mask: pd.Series,
    zalp_extend=False,
) -> dict[str, float]:
    """
    Compute event-weighted BDT yields in each analysis region.

    The helper ``weighted_prob_fraction`` evaluates the weighted fraction of
    events assigned probabilistically to a given class. Multiplying this
    fraction by ``total_weight`` recovers the corresponding weighted yield.

    Detector efficiencies are applied only in the standard MSVertex
    barrel/endcap configuration.

    Parameters
    ----------
    proba:
        Predicted class-probability array.

    weights:
        Per-event nominal weights.

    total_weight:
        Sum of the event weights for the complete sample.

    barrel_mask:
        Boolean mask selecting barrel events.

    endcap_mask:
        Boolean mask selecting endcap events.

    zalp_extend:
        If True, use the extended ZALP signal-region/sideband convention.

    Returns
    -------
    dict[str, float]
        Weighted BDT yields for all analysis regions.
    """

    yields = {}

    if zalp_extend:
        for region_name, class_idx in CLASS_ID_zalp.items():
            # No detector-region efficiency is applied in the extended ZALP
            # workflow.
            yields[f"{region_name}"] = (
                weighted_prob_fraction(
                    proba=proba,
                    weights=weights,
                    mask=barrel_mask,
                    class_idx=class_idx,
                    total_weight=total_weight,
                )
                * total_weight
            )
    else:
        # Standard MSVertex mode: compute one weighted yield per ABCD class and
        # detector region.
        for region_name, class_idx in CLASS_ID.items():
            yields[f"{region_name}1"] = (
                weighted_prob_fraction(
                    proba=proba,
                    weights=weights,
                    mask=barrel_mask,
                    class_idx=class_idx,
                    total_weight=total_weight,
                )
                * total_weight
                * REGION_EFFICIENCY["barrel"]
            )

            yields[f"{region_name}2"] = (
                weighted_prob_fraction(
                    proba=proba,
                    weights=weights,
                    mask=endcap_mask,
                    class_idx=class_idx,
                    total_weight=total_weight,
                )
                * total_weight
                * REGION_EFFICIENCY["endcap"]
            )

    return yields

def compute_real_nominal_yields(
    df: pd.DataFrame,
    barrel_mask: pd.Series,
    endcap_mask: pd.Series,
    zalp_extend=False,
) -> dict[str, float]:
    """
    Compute unweighted reference yields from official region labels.

    In the standard MSVertex configuration, events are counted from the
    RegionA, RegionB, RegionC and RegionD truth columns after applying the
    barrel or endcap mask.

    In extended ZALP mode, events are counted directly from the SR and SB
    labels.

    Parameters
    ----------
    df:
        Event-level DataFrame containing the official analysis labels.

    barrel_mask:
        Boolean mask selecting barrel events.

    endcap_mask:
        Boolean mask selecting endcap events.

    zalp_extend:
        If True, use the extended ZALP SR/SB label convention.

    Returns
    -------
    dict[str, float]
        Nominal reference event yields.
    """

    if zalp_extend:
        return {
            "isSR": float(((df["isSR_NOSYS"] == 1)).sum()),
            "isSB": float(((df["isSB_NOSYS"] == 1)).sum()),
        }
    else:
        return {
            "A1": float(((df["RegionA"] == 1) & barrel_mask).sum()) * REGION_EFFICIENCY["barrel"],
            "B1": float(((df["RegionB"] == 1) & barrel_mask).sum()) * REGION_EFFICIENCY["barrel"],
            "C1": float(((df["RegionC"] == 1) & barrel_mask).sum()) * REGION_EFFICIENCY["barrel"],
            "D1": float(((df["RegionD"] == 1) & barrel_mask).sum()) * REGION_EFFICIENCY["barrel"],

            "A2": float(((df["RegionA"] == 1) & endcap_mask).sum()) * REGION_EFFICIENCY["endcap"],
            "B2": float(((df["RegionB"] == 1) & endcap_mask).sum()) * REGION_EFFICIENCY["endcap"],
            "C2": float(((df["RegionC"] == 1) & endcap_mask).sum()) * REGION_EFFICIENCY["endcap"],
            "D2": float(((df["RegionD"] == 1) & endcap_mask).sum()) * REGION_EFFICIENCY["endcap"],
        }

def compute_real_weighted_yields(
    df: pd.DataFrame,
    barrel_mask: pd.Series,
    endcap_mask: pd.Series,
    zalp_extend=False,
) -> dict[str, float]:
    """
    Compute weighted reference yields from official analysis labels.

    The appropriate nominal event-weight column depends on the active schema:

    - ``event_weight`` for standard MSVertex ntuples;
    - ``weight_total_NOSYS`` for extended ZALP ntuples.

    Parameters
    ----------
    df:
        Event-level DataFrame containing official region labels and event
        weights.

    barrel_mask:
        Boolean mask selecting barrel events.

    endcap_mask:
        Boolean mask selecting endcap events.

    zalp_extend:
        If True, use the extended ZALP SR/SB label and weight convention.

    Returns
    -------
    dict[str, float]
        Weighted reference yields for all analysis regions.
    """

    if zalp_extend:
        weight = "weight_total_NOSYS"

        return {
            "isSR": df.loc[(df["isSR_NOSYS"] == 1), weight].sum(),
            "isSB": df.loc[(df["isSB_NOSYS"] == 1), weight].sum(),
        }

    else:
        weight = "event_weight"

        return {
            "A1": df.loc[(df["RegionA"] == 1) & barrel_mask, weight].sum() * REGION_EFFICIENCY["barrel"],
            "B1": df.loc[(df["RegionB"] == 1) & barrel_mask, weight].sum() * REGION_EFFICIENCY["barrel"],
            "C1": df.loc[(df["RegionC"] == 1) & barrel_mask, weight].sum() * REGION_EFFICIENCY["barrel"],
            "D1": df.loc[(df["RegionD"] == 1) & barrel_mask, weight].sum() * REGION_EFFICIENCY["barrel"],

            "A2": df.loc[(df["RegionA"] == 1) & endcap_mask, weight].sum() * REGION_EFFICIENCY["endcap"],
            "B2": df.loc[(df["RegionB"] == 1) & endcap_mask, weight].sum() * REGION_EFFICIENCY["endcap"],
            "C2": df.loc[(df["RegionC"] == 1) & endcap_mask, weight].sum() * REGION_EFFICIENCY["endcap"],
            "D2": df.loc[(df["RegionD"] == 1) & endcap_mask, weight].sum() * REGION_EFFICIENCY["endcap"],
        }

def should_print_debug_sample(
    standalone: bool,
    df: pd.DataFrame,
    mass_key: Any,
    ctau_map: dict[Any, list[float]] | None,
    tolerance: float = 0.5,
) -> bool:
    """
    Decide whether a standalone sample should receive detailed debug output.

    The sample is selected when at least one event-level lifetime is close to a
    reference lifetime associated with the same mass key. Closeness is defined
    through a relative difference smaller than ``tolerance``.

    Parameters
    ----------
    standalone:
        Debug matching is enabled only for standalone samples.

    df:
        Event-level DataFrame containing a ``ctau`` column.

    mass_key:
        Scalar or tuple identifying the current signal-mass point.

    ctau_map:
        Mapping from mass keys to reference lifetime values.

    tolerance:
        Maximum accepted relative lifetime difference.

    Returns
    -------
    bool
        True when the sample matches at least one reference lifetime.
    """

    # Debug matching is only for standalone samples with lifetime
    # information and an available reference map.
    if not standalone or ctau_map is None or "ctau" not in df.columns:
        return False

    ref_ctaus = ctau_map.get(mass_key, [])

    if len(ref_ctaus) == 0:
        return False

    # For every event, retain the smallest relative distance to any reference
    # lifetime associated with the same mass point.
    rel_diff = np.min(
        [np.abs(df["ctau"] - ref_ctau) / ref_ctau for ref_ctau in ref_ctaus],
        axis=0,
    )

    return bool((rel_diff < tolerance).any())

def print_debug_prediction_summary(
    m_llp: float,
    ctau: float,
    df_proc: pd.DataFrame,
    feature_list: list[str],
    barrel_mask: pd.Series,
    endcap_mask: pd.Series,
    proba_final: np.ndarray,
    signal_dict_bdt_nominal: dict[str, float],
) -> None:
    """
    Print detailed preprocessing and prediction diagnostics for one sample.

    The output is intended to verify:

    - the final feature values passed to the classifier;
    - the number of barrel and endcap events;
    - the normalisation of the class-probability vectors;
    - the consistency between the raw class-A probability sum and the
      efficiency-corrected A1+A2 yield.

    Parameters
    ----------
    m_llp:
        Physical LLP mass.

    ctau:
        Proper decay length of the sample.

    df_proc:
        Fully preprocessed event-level DataFrame.

    feature_list:
        Ordered classifier input features.

    barrel_mask:
        Boolean mask selecting barrel events.

    endcap_mask:
        Boolean mask selecting endcap events.

    proba_final:
        Predicted class probabilities for all events.

    signal_dict_bdt_nominal:
        Nominal BDT yields computed from the probability sums.
    """

    print(f"[MATCH] mass={m_llp}, ctau={ctau}")
    print("df preprocess =")
    print(df_proc[feature_list])

    # Report how many events enter each detector-region yield calculation.
    print("barrel sum =", int(barrel_mask.sum()))
    print("endcap sum =", int(endcap_mask.sum()))

    # A correctly configured multiclass classifier should return probability
    # vectors whose entries sum to approximately one for each event.
    if len(proba_final) > 0:
        print("mean sum proba =", proba_final.sum(axis=1).mean())

    print(f"proba_final =")
    print(proba_final)

    # Diagnostic comparison before and after detector-mask and efficiency
    # corrections.
    print("A region without mask =", proba_final[:, 1].sum())
    print(
        "BDT A1 + A2 =",
        signal_dict_bdt_nominal["A1"] + signal_dict_bdt_nominal["A2"],
    )

def log_yield_summary(
    log: Callable[..., None],
    mass_key: Any,
    m_llp: float,
    total_event: int,
    total_weight: float,
    real_nominal: dict[str, float],
    bdt_nominal: dict[str, float],
    real_weight: dict[str, float],
    bdt_weight: dict[str, float],
) -> None:
    """
    Log a readable comparison between reference and BDT yields.

    The summary includes both nominal event counts and event-weighted yields
    for the four ABCD regions in the barrel and endcap detector sections.

    Parameters
    ----------
    log:
        Logging callable used to write messages to the terminal and/or a file.

    mass_key:
        Scalar or tuple identifying the physical signal mass point.

    m_llp:
        Physical LLP mass.

    total_event:
        Number of events available in the sample after cleaning.

    total_weight:
        Sum of the nominal event weights.

    real_nominal:
        Unweighted reference yields derived from the official region labels.

    bdt_nominal:
        Unweighted BDT yields obtained by summing predicted probabilities.

    real_weight:
        Event-weighted reference yields.

    bdt_weight:
        Event-weighted BDT yields.
    """

    # ============================================================
    # Full dictionaries
    # ============================================================

    # Print the weighted reference yields first.
    log("=================== REAL =========================")
    log("signal dict real weight:")
    for key, value in real_weight.items():
        log(f"  {key}: {value:.4f}")

    # Print the corresponding unweighted reference event counts.
    log("\nsignal dict real nominal:")
    for key, value in real_nominal.items():
        log(f"  {key}: {value:.2f}")

    # Print the weighted and nominal BDT predictions in the same format.
    log("=================== BDT =========================")
    log("signal dict bdt weight:")
    for key, value in bdt_weight.items():
        log(f"  {key}: {value:.4f}")

    log("\nsignal dict bdt nominal:")
    for key, value in bdt_nominal.items():
        log(f"  {key}: {value:.2f}")

    # ============================================================
    # Sample metadata
    # ============================================================

    log("=================================================")
    log(f"mass_key={mass_key}")
    log(f"mass={m_llp}")
    log(f"total_w={total_weight:.4f}")
    log(f"Ntot={total_event}")

    # ============================================================
    # Compact barrel/endcap comparison
    # ============================================================

    # Region suffix "1" corresponds to the barrel detector section.
    log(
        "REAL counts barrel: "
        f"A={real_nominal['A1']:.4f} "
        f"B={real_nominal['B1']:.4f} "
        f"C={real_nominal['C1']:.4f} "
        f"D={real_nominal['D1']:.4f}"
    )

    # Region suffix "2" corresponds to the endcap detector section.
    log(
        "REAL counts endcap: "
        f"A={real_nominal['A2']:.4f} "
        f"B={real_nominal['B2']:.4f} "
        f"C={real_nominal['C2']:.4f} "
        f"D={real_nominal['D2']:.4f}"
    )

    # Print the equivalent BDT probability-sum yields for direct comparison.
    log(
        "BDT counts barrel: "
        f"A={bdt_nominal['A1']:.4f} "
        f"B={bdt_nominal['B1']:.4f} "
        f"C={bdt_nominal['C1']:.4f} "
        f"D={bdt_nominal['D1']:.4f}"
    )

    log(
        "BDT counts endcap: "
        f"A={bdt_nominal['A2']:.4f} "
        f"B={bdt_nominal['B2']:.4f} "
        f"C={bdt_nominal['C2']:.4f} "
        f"D={bdt_nominal['D2']:.4f}"
    )

    log("--------------------------------------------------")

def log_yield_summary_zalp(
    log: Callable[..., None],
    mass_key: Any,
    m_llp: float,
    total_event: int,
    total_weight: float,
    real_nominal: dict[str, float],
    bdt_nominal: dict[str, float],
    real_weight: dict[str, float],
    bdt_weight: dict[str, float],
) -> None:
    """
    Log a compact reference-versus-BDT summary for extended ZALP samples.

    Extended ZALP samples use two regions instead of the standard ABCD split:

    - ``isSR`` for the signal region;
    - ``isSB`` for the sideband.

    The helper accepts both short keys such as ``isSR`` and ROOT-style keys
    such as ``isSR_NOSYS``.

    Parameters
    ----------
    log:
        Logging callable used to write messages.

    mass_key:
        Scalar or tuple identifying the signal mass point.

    m_llp:
        Physical LLP mass.

    total_event:
        Number of events in the sample.

    total_weight:
        Sum of nominal event weights.

    real_nominal, bdt_nominal:
        Unweighted reference and BDT yields.

    real_weight, bdt_weight:
        Event-weighted reference and BDT yields.
    """

    def get(d, *keys, default=0.0):
        """
        Return the first available key from a yield dictionary.

        This keeps the logger compatible with both shortened region names and
        ROOT branch-style names ending in ``_NOSYS``.
        """
        for key in keys:
            if key in d:
                return float(d[key])
        return float(default)

    # Resolve all supported key variants before printing the summary.
    real_sr_nom = get(real_nominal, "isSR", "isSR_NOSYS")
    real_sb_nom = get(real_nominal, "isSB", "isSB_NOSYS")

    bdt_sr_nom = get(bdt_nominal, "isSR", "isSR_NOSYS")
    bdt_sb_nom = get(bdt_nominal, "isSB", "isSB_NOSYS")

    real_sr_w = get(real_weight, "isSR", "isSR_NOSYS")
    real_sb_w = get(real_weight, "isSB", "isSB_NOSYS")

    bdt_sr_w = get(bdt_weight, "isSR", "isSR_NOSYS")
    bdt_sb_w = get(bdt_weight, "isSB", "isSB_NOSYS")

    log("==============================================================")
    log(f"mass_key={mass_key}")
    log(f"mass={m_llp}")
    log(f"total_w={total_weight:.6f}")
    log(f"Ntot={total_event}")

    # Weighted yields provide the physically normalised comparison.
    log(
        "REAL weighted: "
        f"isSR={real_sr_w:.6f} "
        f"isSB={real_sb_w:.6f}"
    )

    log(
        "BDT weighted:  "
        f"isSR={bdt_sr_w:.6f} "
        f"isSB={bdt_sb_w:.6f}"
    )

    # Nominal yields are useful for checking the raw event-level behaviour.
    log(
        "REAL nominal:  "
        f"isSR={real_sr_nom:.2f} "
        f"isSB={real_sb_nom:.2f}"
    )

    log(
        "BDT nominal:   "
        f"isSR={bdt_sr_nom:.2f} "
        f"isSB={bdt_sb_nom:.2f}"
    )

    log("--------------------------------------------------------------")

def reduce_yields_by_mass_ctau(df_res):
    """
    Merge file-level yield rows sharing the same mass and lifetime.

    Extended ZALP signal points may be distributed across several ROOT files.
    This function groups those files by ``mass`` and ``ctau``, then sums all
    event counts, total weights and region-yield dictionaries.

    Parameters
    ----------
    df_res:
        File-level result DataFrame produced by the yield computation.

    Returns
    -------
    pandas.DataFrame
        One combined row per unique ``(mass, ctau)`` signal point.
    """

    reduced_rows = []

    # Each group corresponds to one physical mass-lifetime point.
    for (mass, ctau), group in df_res.groupby(["mass", "ctau"], sort=False):
        row = {}

        # Preserve all source filenames associated with the combined point.
        row["file"] = group["file"]

        # The extended ZALP workflow uses the LLP mass itself as mass_key.
        row["mass"] = mass
        row["mass_key"] = mass
        row["ctau"] = ctau

        # Sum scalar sample-level normalisations.
        row["total_event"] = group["total_event"].sum()
        row["total_weight"] = group["total_weight"].sum()

        # Sum the value of each analysis region independently across files.
        row["signal_dict_real_weight"] = sum_dicts(group["signal_dict_real_weight"])
        row["signal_dict_real_nominal"] = sum_dicts(group["signal_dict_real_nominal"])
        row["signal_dict_bdt_weight"] = sum_dicts(group["signal_dict_bdt_weight"])
        row["signal_dict_bdt_nominal"] = sum_dicts(group["signal_dict_bdt_nominal"])

        # Keep track of how many input files contributed to this point.
        row["n_files"] = len(group)

        print(
            f"Combined {len(group)} file(s) for "
            f"mass={mass}, ctau={ctau}"
        )

        reduced_rows.append(row)

    return pd.DataFrame(reduced_rows)

def sum_dicts(series):
    """
    Sum a sequence of dictionaries key by key.

    Missing keys are treated as zero, allowing dictionaries with partially
    different region sets to be combined safely.

    Parameters
    ----------
    series:
        Iterable of dictionaries containing numerical yield values.

    Returns
    -------
    dict
        Dictionary containing the accumulated value for each key.
    """
    out = {}

    for d in series:
        for key, value in d.items():
            out[key] = out.get(key, 0.0) + float(value)

    return out
    
def load_yields(yields_pkl):
    """
    Load a cached yield DataFrame from a pickle file.

    Parameters
    ----------
    yields_pkl:
        Path to the cached yield file.

    Returns
    -------
    pandas.DataFrame or None
        Loaded yield DataFrame when the file exists. ``None`` is returned when
        no cached file is available.
    """

    if os.path.exists(yields_pkl):
        print(f"Loading results yields for {yields_pkl}...")

        with open(yields_pkl, "rb") as f:
            df_yields = pickle.load(f)

        return df_yields
    
    return None