from __future__ import annotations

import os
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

# Make local package imports work when this file is executed directly.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tools.lhe_parser import EventFile as lhe_event
from tools import hepmc_parser as hepmc
from tools import computation_hep as cmfp

# -----------------------------------------------------------------------------
# Model-specific particle-ID configuration.
#
# These values reproduce the conventions used by the existing HEPMC/LHE parsing
# helpers in tools.computation_hep.
# -----------------------------------------------------------------------------
MODEL_IDS: dict[str, dict[str, Any]] = {
    "ZALP": {
        "id_incoming": 9000005,
        "id_outcoming": 21,
        "other_id_incoming": 23,
        "first_id_outcoming": 13,
        "first_anti_id_outcoming": -13,
        "second_id_outcoming": 11,
        "second_anti_id_outcoming": -11,
        "llp_id": 9000005,
    },
    "ZH": {
        "id_incoming": 25,
        "id_outcoming": 35,
        "other_id_incoming": 23,
        "first_id_outcoming": 13,
        "first_anti_id_outcoming": -13,
        "second_id_outcoming": 11,
        "second_anti_id_outcoming": -11,
        "llp_id": 35,
    },
    "HZZd": {
        "id_incoming": 25,
        "id_outcoming": 1023,
        "other_id_incoming": 23,
        "first_id_outcoming": None,
        "first_anti_id_outcoming": None,
        "second_id_outcoming": None,
        "second_anti_id_outcoming": None,
        "llp_id": 1023,
    },
    "HSS": {
        "id_incoming": 25,
        "id_outcoming": 35,
        "other_id_incoming": 23,
        "first_id_outcoming": 13,
        "first_anti_id_outcoming": -13,
        "second_id_outcoming": 11,
        "second_anti_id_outcoming": -11,
        "llp_id": 35,
    },
    "HChiChi": {
        "id_incoming": 9000005,
        "id_outcoming": 21,
        "other_id_incoming": 23,
        "first_id_outcoming": 13,
        "first_anti_id_outcoming": -13,
        "second_id_outcoming": 11,
        "second_anti_id_outcoming": -11,
        "llp_id": 3000001,
    },
}


Z_ASSOCIATED_SELECTIONS = {"ZALP", "ZH", "HZZd"}
SINGLE_LLP_SELECTIONS = {"ZALP", "HZZd"}

def build_inputfiles(
    sel: str,
    OutDir: str | Path | None = None,
) -> dict[str, dict[str, str]]:
    """
    Build the dictionary of standalone input files.

    Parameters
    ----------
    sel : str
        Signal selection, for example "ZALP", "ZH", "HZZd", "HSS", or
        "HChiChi".

    OutDir : str or Path, optional
        Directory containing the standalone generation folders. If omitted,
        the default EOS standalone directory is used.

    Returns
    -------
    dict[str, dict[str, str]]
        Mapping from generation-folder name to available input files.
    """
    OutDir = Path(OutDir)

    if OutDir is None:
        OutDir = f"/eos/user/a/abhaddad/MSVtx_Standalone/{sel}"
    
    if not OutDir.exists():
        raise FileNotFoundError(f"Standalone directory not found: {OutDir}")

    inputfiles = {}

    for folder in os.listdir(OutDir):
        folder_path = os.path.join(OutDir, folder)
        if not os.path.isdir(folder_path):
            continue

        hepmc_file = f"{folder_path}/Events/run_01/tag_1_pythia8_events.hepmc.gz"
        lhe_file   = f"{folder_path}/Events/run_01/unweighted_events.lhe.gz"

        if not (os.path.exists(hepmc_file) and os.path.exists(lhe_file)):
            continue
        
        inputfiles[folder] = {
            "hepmc": hepmc_file,
            "lhe": lhe_file,
        }
    
    return inputfiles

def parse_masses(folder_name, sel):
    """
    Extract mass information from a standalone generation folder name.

    Returns
    -------
    float or tuple or None
        - ZALP:    mALP
        - HChiChi: (mChi, channel)
        - HSS/ZH/HZZd: (mediator_mass, LLP_mass)
        - None if the folder name does not match the expected pattern.
    """

    patterns = {
        "HSS": r"^Script_ggH(\d+)_S(\d+)_gg$",
        "ZH": r"^Script_ZH(\d+)_S(\d+)_Z$",
        "ZALP": r"^Script_mALP([\d.]+)_Z$",
        "HChiChi": r"^Script_mChi(\d+)_(Tau|cbs|bb)$",
        "HZZd": r"^Script_mHZZd_(\d+)_(\d+)_Z$",
    }

    pattern = patterns.get(sel)
    if pattern is None:
        raise ValueError(f"Unknown sample: {sel}")

    match = re.match(pattern, folder_name)
    if match is None:
        return None

    if sel in {"HSS", "ZH", "HZZd"}:
        return float(match.group(1)), float(match.group(2))

    if sel == "ZALP":
        return float(match.group(1))

    if sel == "HChiChi":
        return float(match.group(1)), match.group(2)

    raise ValueError(f"Unsupported selection: {sel}")

def resolve_sample_metadata(sel: str, folder_name: str, masses: Any) -> dict[str, Any]:
    """
    Convert parsed masses into standardized dataframe metadata.

    The output metadata is written to every generated event row.
    """
    if sel in {"HSS", "ZH", "HZZd"}:
        mass_mediator, mass_llp = masses
        channel = np.nan

    elif sel == "ZALP":
        mass_mediator = np.nan
        mass_llp = masses
        channel = np.nan

    elif sel == "HChiChi":
        mass_llp, channel_raw = masses
        mass_mediator = np.nan

        if "tau" in channel_raw.lower() or "tau" in folder_name.lower():
            channel = "tautaunu"
        elif "bb" in channel_raw.lower() or "bb" in folder_name.lower():
            channel = "bb"
        elif "cbs" in channel_raw.lower() or "cbs" in folder_name.lower():
            channel = "cbs"
        else:
            channel = channel_raw

    else:
        raise ValueError(f"Unsupported selection: {sel}")

    return {
        "mass_mediator": mass_mediator,
        "mass_llp": mass_llp,
        "channel": channel,
    }

def get_tau_grid(
    masses: Any,
    ctau_min: float,
    ctau_max: float,
    nb_ctau: int,
    ctau_map: dict[Any, np.ndarray] | None,
) -> np.ndarray:
    """
    Return the cTau grid used to resample decay lengths.

    If ctau_map is provided, it takes priority over the default geometric scan.
    """

    if ctau_map is not None:
        if masses not in ctau_map:
            raise KeyError(f"No ctau_map entry found for masses={masses}")
        return np.asarray(ctau_map[masses], dtype=float)

    return np.geomspace(ctau_min, ctau_max, nb_ctau)

def compute_event_features(px1, py1, pz1, E1, px2, py2, pz2, E2, px_Z, py_Z, pz_Z):
    """
    Compute transverse energies for the two LLPs and optional Z kinematics.

    The parser already returns momenta in GeV. The Z variables are returned as
    NaN arrays when no Z boson is available for the given benchmark.
    """
    ET1 = np.sqrt(E1**2 - pz1**2)
    ET2 = np.sqrt(E2**2 - pz2**2)

    Z_pT = np.sqrt(px_Z**2 + py_Z**2)

    p_Z = np.sqrt(px_Z**2 + py_Z**2 + pz_Z**2)
    Z_eta = np.arctanh(pz_Z / p_Z)

    return ET1, ET2, Z_pT, Z_eta

def align_optional_z_arrays(Z_pT, Z_eta, n_events: int, folder_name: str):
    """
    Make Z arrays match the number of LLP events.

    Some parsing configurations can produce fewer Z entries than LLP entries.
    Missing Z values are padded with NaN so dataframe construction still works.
    """
    Z_pT = np.asarray(Z_pT, dtype=float)
    Z_eta = np.asarray(Z_eta, dtype=float)

    if len(Z_pT) == n_events:
        return Z_pT, Z_eta

    print(
        f"[WARNING] Length mismatch in {folder_name}: "
        f"Z={len(Z_pT)} vs LLP={n_events}"
    )

    if len(Z_pT) < n_events:
        missing = n_events - len(Z_pT)
        Z_pT = np.concatenate([Z_pT, np.full(missing, np.nan)])
        Z_eta = np.concatenate([Z_eta, np.full(missing, np.nan)])
    else:
        Z_pT = Z_pT[:n_events]
        Z_eta = Z_eta[:n_events]

    return Z_pT, Z_eta

def parse_pythia_sample(sel: str, hepmc_path: str, folder_name: str) -> dict[str, Any]:
    """
    Parse one Pythia/HEPMC standalone sample and return kinematic arrays.
    """
    ids = MODEL_IDS[sel]
    events = hepmc.HEPMC_EventFile(hepmc_path)

    (
        px_TOT,
        py_TOT,
        pz_TOT,
        E_TOT,
        mass_TOT,
        pdg_TOT,
        px_Z,
        py_Z,
        pz_Z,
    ) = cmfp.parsing_hepmc(
        sel,
        events,
        ids["id_incoming"],
        ids["id_outcoming"],
        ids["other_id_incoming"],
        ids["first_id_outcoming"],
        ids["first_anti_id_outcoming"],
        ids["second_id_outcoming"],
        ids["second_anti_id_outcoming"],
    )

    px_tot, py_tot, pz_tot, E_tot, mass_tot, pdg_tot = cmfp.conversion_one_list(
        px_TOT,
        py_TOT,
        pz_TOT,
        E_TOT,
        mass_TOT,
        pdg_TOT,
    )

    if sel in SINGLE_LLP_SELECTIONS:
        # ZALP and HZZd effectively provide one LLP-like displaced object for
        # this parsing step. The object is mirrored into LLP2 for compatibility
        # with the common two-LLP dataframe structure.
        px_DH1 = np.asarray(px_tot)
        py_DH1 = np.asarray(py_tot)
        pz_DH1 = np.asarray(pz_tot)
        E_DH1 = np.asarray(E_tot)
        mass_DH1 = np.asarray(mass_tot)
        pdg_DH1 = np.asarray(pdg_tot)

        px_DH2 = px_DH1
        py_DH2 = py_DH1
        pz_DH2 = pz_DH1
        E_DH2 = E_DH1
        mass_DH2 = mass_DH1
        pdg_DH2 = pdg_DH1

        px_Z, py_Z, pz_Z, _, _, _ = cmfp.conversion_one_list(
            px_Z,
            py_Z,
            pz_Z,
            E_TOT,
            mass_TOT,
            pdg_TOT,
        )
        px_Z = np.asarray(px_Z)
        py_Z = np.asarray(py_Z)
        pz_Z = np.asarray(pz_Z)

    else:
        (
            px_DH1,
            px_DH2,
            py_DH1,
            py_DH2,
            pz_DH1,
            pz_DH2,
            pdg_DH1,
            pdg_DH2,
            E_DH1,
            E_DH2,
            mass_DH1,
            mass_DH2,
        ) = cmfp.recover(px_tot, py_tot, pz_tot, E_tot, mass_tot, pdg_tot)

        if sel == "ZH":
            px_Z, py_Z, pz_Z, _, _, _ = cmfp.conversion_one_list(
                px_Z,
                py_Z,
                pz_Z,
                E_TOT,
                mass_TOT,
                pdg_TOT,
            )
            px_Z = np.asarray(px_Z)
            py_Z = np.asarray(py_Z)
            pz_Z = np.asarray(pz_Z)
        else:
            px_Z = py_Z = pz_Z = None

    return {
        "px1": np.asarray(px_DH1),
        "py1": np.asarray(py_DH1),
        "pz1": np.asarray(pz_DH1),
        "E1": np.asarray(E_DH1),
        "mass1": np.asarray(mass_DH1),
        "pdg1": np.asarray(pdg_DH1),
        "px2": np.asarray(px_DH2),
        "py2": np.asarray(py_DH2),
        "pz2": np.asarray(pz_DH2),
        "E2": np.asarray(E_DH2),
        "mass2": np.asarray(mass_DH2),
        "pdg2": np.asarray(pdg_DH2),
        "px_Z": px_Z,
        "py_Z": py_Z,
        "pz_Z": pz_Z,
    }


def parse_mg_sample(sel: str, lhe_path: str, folder_name: str) -> dict[str, Any]:
    """
    Parse one MadGraph/LHE standalone sample and return kinematic arrays.
    """
    ids = MODEL_IDS[sel]

    try:
        mg_events = lhe_event(lhe_path)
    except OSError as exc:
        raise OSError(f"Cannot read LHE file: {lhe_path}") from exc

    px, py, pz, pdg, E, MASS, px_Z, py_Z, pz_Z = cmfp.parsing_LHE(
        mg_events,
        ids["llp_id"],
        ids["other_id_incoming"],
    )

    if sel in Z_ASSOCIATED_SELECTIONS:
        # Preserve the convention used in the original MG block:
        # ZALP, HZZd and ZH are read as one LLP-like object and mirrored into
        # LLP2 for the common dataframe structure.
        px_DH1 = np.asarray(px)
        py_DH1 = np.asarray(py)
        pz_DH1 = np.asarray(pz)
        E_DH1 = np.asarray(E)
        mass_DH1 = np.asarray(MASS)
        pdg_DH1 = np.asarray(pdg)

        px_DH2 = px_DH1
        py_DH2 = py_DH1
        pz_DH2 = pz_DH1
        E_DH2 = E_DH1
        mass_DH2 = mass_DH1
        pdg_DH2 = pdg_DH1

        px_Z = np.asarray(px_Z)
        py_Z = np.asarray(py_Z)
        pz_Z = np.asarray(pz_Z)

    else:
        (
            px_DH1,
            py_DH1,
            pz_DH1,
            E_DH1,
            mass_DH1,
            pdg_DH1,
        ) = cmfp.recover_MG_DH1(px, py, pz, E, MASS, pdg)

        (
            px_DH2,
            py_DH2,
            pz_DH2,
            E_DH2,
            mass_DH2,
            pdg_DH2,
        ) = cmfp.recover_MG_DH2(px, py, pz, E, MASS, pdg)

        px_Z = py_Z = pz_Z = None

    return {
        "px1": np.asarray(px_DH1),
        "py1": np.asarray(py_DH1),
        "pz1": np.asarray(pz_DH1),
        "E1": np.asarray(E_DH1),
        "mass1": np.asarray(mass_DH1),
        "pdg1": np.asarray(pdg_DH1),
        "px2": np.asarray(px_DH2),
        "py2": np.asarray(py_DH2),
        "pz2": np.asarray(pz_DH2),
        "E2": np.asarray(E_DH2),
        "mass2": np.asarray(mass_DH2),
        "pdg2": np.asarray(pdg_DH2),
        "px_Z": px_Z,
        "py_Z": py_Z,
        "pz_Z": pz_Z,
    }

def debug_array_lengths(arrays: dict[str, Any]) -> None:
    """
    Print array lengths for debugging parser-output shape issues.
    """
    print("\n" + "=" * 60)
    print("DEBUG LENGTHS")
    print("=" * 60)

    for name, arr in arrays.items():
        try:
            print(f"{name:20s} | len = {len(arr)}")
            if len(arr) > 0 and hasattr(arr[0], "__len__"):
                print(f"{name:20s} | sublen[0] = {len(arr[0])}")
        except Exception as exc:
            print(f"{name:20s} | ERROR: {exc}")

    print("=" * 60 + "\n")

def build_sample_dataframe(
    sel: str,
    folder_name: str,
    generator: Literal["pythia", "mg"],
    arrays: dict[str, Any],
    tauN: np.ndarray,
    metadata: dict[str, Any],
    verbose: bool = False,
) -> pd.DataFrame:
    """
    Convert parsed generator arrays into the common standalone dataframe format.

    The output columns match the downstream SuMo pipeline expectations.
    """
    beta1, gamma1, pT1, eta1 = cmfp.kinematics(
        arrays["px1"],
        arrays["py1"],
        arrays["pz1"],
        arrays["E1"],
    )
    beta2, gamma2, pT2, eta2 = cmfp.kinematics(
        arrays["px2"],
        arrays["py2"],
        arrays["pz2"],
        arrays["E2"],
    )

    Lxy1, Lz1 = cmfp.decaylength(
        arrays["px1"],
        arrays["py1"],
        arrays["pz1"],
        arrays["E1"],
        gamma1,
        tauN,
    )
    Lxy2, Lz2 = cmfp.decaylength(
        arrays["px2"],
        arrays["py2"],
        arrays["pz2"],
        arrays["E2"],
        gamma2,
        tauN,
    )

    if sel in SINGLE_LLP_SELECTIONS:
        Lxy2, Lz2 = Lxy1, Lz1

    has_z = sel in Z_ASSOCIATED_SELECTIONS
    if has_z:
        ET1, ET2, Z_pT, Z_eta = compute_event_features(
            arrays["px1"],
            arrays["py1"],
            arrays["pz1"],
            arrays["E1"],
            arrays["px2"],
            arrays["py2"],
            arrays["pz2"],
            arrays["E2"],
            arrays["px_Z"],
            arrays["py_Z"],
            arrays["pz_Z"],
        )
    else:
        ET1, ET2, Z_pT, Z_eta = compute_event_features(
            arrays["px1"],
            arrays["py1"],
            arrays["pz1"],
            arrays["E1"],
            arrays["px2"],
            arrays["py2"],
            arrays["pz2"],
            arrays["E2"],
        )

    n_events = len(arrays["px1"])
    n_tau = len(tauN)
    n_rows = n_events * n_tau

    if has_z:
        Z_pT, Z_eta = align_optional_z_arrays(Z_pT, Z_eta, n_events, folder_name)

    if verbose:
        debug_array_lengths(
            {
                "px1": arrays["px1"],
                "px2": arrays["px2"],
                "Lxy1": Lxy1,
                "Lxy2": Lxy2,
                "Lz1": Lz1,
                "Lz2": Lz2,
                "eta1": eta1,
                "eta2": eta2,
                "pT1": pT1,
                "pT2": pT2,
                "Z_pT": Z_pT,
                "Z_eta": Z_eta,
                "tauN": tauN,
            }
        )
        print(f"[INFO] n_events={n_events}, n_tau={n_tau}, n_rows={n_rows}")
        print("[INFO] mean Lxy1 [raw] =", np.mean(np.concatenate(Lxy1)))
        print("[INFO] max  Lxy1 [raw] =", np.max(np.concatenate(Lxy1)))

    return pd.DataFrame(
        {
            "llp1_Lxy": np.concatenate(Lxy1),
            "llp1_Lz": np.concatenate(Lz1),
            "llp1_eta": np.tile(eta1, n_tau),
            "llp1_pT": np.tile(pT1, n_tau),
            "llp1_ET": np.tile(ET1, n_tau),
            "llp1_gamma": np.tile(gamma1, n_tau),
            "llp1_mass": np.tile(arrays["mass1"], n_tau),
            "llp1_child_pdgId": 0,
            "llp2_Lxy": np.concatenate(Lxy2),
            "llp2_Lz": np.concatenate(Lz2),
            "llp2_eta": np.tile(eta2, n_tau),
            "llp2_pT": np.tile(pT2, n_tau),
            "llp2_ET": np.tile(ET2, n_tau),
            "llp2_gamma": np.tile(gamma2, n_tau),
            "llp2_mass": np.tile(arrays["mass2"], n_tau),
            "llp2_child_pdgId": 0,
            "Z_pt": np.tile(Z_pT, n_tau) if has_z else np.full(n_rows, np.nan),
            "Z_eta": np.tile(Z_eta, n_tau) if has_z else np.full(n_rows, np.nan),
            "ctau": np.repeat(tauN, n_events),
            "n_events": np.full(n_rows, n_events),
            "filename": np.full(n_rows, folder_name),
            "generator": np.full(n_rows, generator),
            "m_mediator": np.full(n_rows, metadata["mass_mediator"]),
            "m_llp": np.full(n_rows, metadata["mass_llp"]),
            "channel": np.full(n_rows, metadata["channel"]),
        }
    )


def save_pickle(obj: Any, path: str | Path) -> None:
    """Save a Python object as a pickle file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("wb") as handle:
        pickle.dump(obj, handle)


def load_pickle(path: str | Path):
    """Load a Python object from a pickle file."""
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def build_dataframe_for_generator(
    sel: str,
    generator: Literal["pythia", "mg"],
    save_path: str | Path,
    inputfiles: dict[str, dict[str, str]],
    ctau_min: float,
    ctau_max: float,
    nb_ctau: int,
    shoulderase: bool,
    ctau_map: dict[Any, np.ndarray] | None,
    verbose: bool,
) -> pd.DataFrame:
    """
    Build the standalone dataframe for one generator only.
    """
    save_path = Path(save_path)

    if save_path.exists() and not shoulderase:
        print(f"[INFO] Loading cached {generator} dataframe: {save_path}")
        return load_pickle(save_path)

    dataframes: list[pd.DataFrame] = []

    for folder_name, file_dict in inputfiles.items():
        print(f"[INFO] Preparing {folder_name} with generator={generator}")

        masses = parse_masses(folder_name, sel)
        if masses is None:
            print(f"[WARNING] Could not parse masses from folder: {folder_name}")
            continue

        metadata = resolve_sample_metadata(sel, folder_name, masses)
        tauN = get_tau_grid(masses, ctau_min, ctau_max, nb_ctau, ctau_map)

        if generator == "pythia":
            if "hepmc" not in file_dict:
                print(f"[WARNING] No HEPMC file for {folder_name}, skipping.")
                continue
            arrays = parse_pythia_sample(sel, file_dict["hepmc"], folder_name)

        elif generator == "mg":
            if "lhe" not in file_dict:
                print(f"[WARNING] No LHE file for {folder_name}, skipping.")
                continue
            try:
                arrays = parse_mg_sample(sel, file_dict["lhe"], folder_name)
            except OSError as exc:
                print(f"[ERROR] {exc}")
                continue

        else:
            raise ValueError("generator must be 'pythia' or 'mg' here")

        df_sample = build_sample_dataframe(
            sel=sel,
            folder_name=folder_name,
            generator=generator,
            arrays=arrays,
            tauN=tauN,
            metadata=metadata,
            verbose=verbose,
        )
        dataframes.append(df_sample)

    if not dataframes:
        raise ValueError(f"No dataframe could be built for sel={sel}, generator={generator}")

    df_all = pd.concat(dataframes, ignore_index=True)
    save_pickle(df_all, save_path)

    print(f"[SAVED] {generator} dataframe: {save_path}")
    print(f"[INFO] rows={len(df_all)}")

    return df_all


def build_dataframe(
    sel: str,
    save_path_pythia: str | Path,
    save_path_mg: str | Path,
    inputfiles: dict[str, dict[str, str]],
    ctau_min: float = 0.1,
    ctau_max: float = 1e2,
    nb_ctau: int = 100,
    shoulderase: bool = False,
    ctau_map: dict[Any, np.ndarray] | None = None,
    generator = "pythia",
    verbose: bool = False,
):
    """
    Build standalone kinematic dataframe(s) for Pythia and/or MadGraph.

    Parameters
    ----------
    sel : str
        Signal selection.

    save_path_pythia : str or Path
        Cache path for the Pythia dataframe.

    save_path_mg : str or Path
        Cache path for the MadGraph dataframe.

    inputfiles : dict
        Output of build_inputfiles().

    ctau_min, ctau_max : float
        Minimum and maximum cTau values used for the default geometric scan.

    nb_ctau : int
        Number of cTau values in the default scan.

    shoulderase : bool, default=False
        If True, ignore existing pickle files and recompute dataframes.

    ctau_map : dict, optional
        Optional custom cTau grid per mass point.

    generator : {"pythia", "mg", "both"}, default="pythia"
        Select which generator to process.
        - "pythia" returns a Pythia dataframe.
        - "mg" returns a MadGraph dataframe.
        - "both" returns a dictionary with keys "pythia" and "mg".

    verbose : bool, default=False
        If True, print detailed parser-output shape diagnostics.

    Returns
    -------
    pandas.DataFrame or dict[str, pandas.DataFrame]
        Dataframe for one generator, or a dictionary of dataframes when
        generator="both".
    """
    if generator not in {"pythia", "mg", "both"}:
        raise ValueError("generator must be 'pythia', 'mg', or 'both'")

    if generator == "pythia":
        return build_dataframe_for_generator(
            sel=sel,
            generator="pythia",
            save_path=save_path_pythia,
            inputfiles=inputfiles,
            ctau_min=ctau_min,
            ctau_max=ctau_max,
            nb_ctau=nb_ctau,
            shoulderase=shoulderase,
            ctau_map=ctau_map,
            verbose=verbose,
        )

    if generator == "mg":
        return build_dataframe_for_generator(
            sel=sel,
            generator="mg",
            save_path=save_path_mg,
            inputfiles=inputfiles,
            ctau_min=ctau_min,
            ctau_max=ctau_max,
            nb_ctau=nb_ctau,
            shoulderase=shoulderase,
            ctau_map=ctau_map,
            verbose=verbose,
        )

    return {
        "pythia": build_dataframe_for_generator(
            sel=sel,
            generator="pythia",
            save_path=save_path_pythia,
            inputfiles=inputfiles,
            ctau_min=ctau_min,
            ctau_max=ctau_max,
            nb_ctau=nb_ctau,
            shoulderase=shoulderase,
            ctau_map=ctau_map,
            verbose=verbose,
        ),
        "mg": build_dataframe_for_generator(
            sel=sel,
            generator="mg",
            save_path=save_path_mg,
            inputfiles=inputfiles,
            ctau_min=ctau_min,
            ctau_max=ctau_max,
            nb_ctau=nb_ctau,
            shoulderase=shoulderase,
            ctau_map=ctau_map,
            verbose=verbose,
        ),
    }

# def build_dataframe(
#     sel,
#     save_path_pythia,
#     save_path_mg,
#     inputfiles,
#     ctau_min=0.1,
#     ctau_max=1e2,
#     nb_ctau=100,
#     shoulderase=False,
#     ctau_map=None,
#     verif=False,
# ):

#     c=3e8

#     if os.path.exists(save_path_pythia) and not shoulderase:
#         print("Loading pythia and mg dataframe")
#         with open(save_path_pythia, "rb") as f:
#             df_pythia_all = pickle.load(f)
#         return df_pythia_all
    
#     else:
#         df_all_pythia = []
#         df_all_mg = []
    
#         for folder_name, file_dict in inputfiles.items():

#             print(f"prepare {folder_name}")
    
#             masses = parse_masses(folder_name, sel)
#             if masses is None:
#                 print(f"masse None pour {folder_name}")
#                 continue
    
#             if sel in ["HSS", "ZH", "HZZd"]:
#                 channel = np.nan
#                 mass_mediator, mass_llp = masses
#                 print("masses", masses)
#                 print("mass_mediator", mass_mediator)
#             elif sel == "ZALP":
#                 channel = np.nan
#                 mass_mediator = np.nan
#                 mass_llp = masses
#             elif sel == "HChiChi":
#                 mass_llp, channel = masses
#                 mass_mediator = np.nan
#                 if "Tau" in folder_name:
#                     channel = "tautaunu"
#                 elif "bb" in folder_name:
#                     channel = "bb"
#                 elif "cbs" in folder_name:
#                     channel = "cbs"

#             if ctau_map is not None:
#                 tauN = ctau_map[masses]
#             else:
#                 tauN = np.geomspace(ctau_min, ctau_max, nb_ctau)
    
#             file_selection = file_dict["hepmc"]
#             MG_file_selection = file_dict["lhe"]
            
#             #Pythia
#             events = hepmc.HEPMC_EventFile(file_selection) # Open HEPMC file

#             if 'ZALP' in sel:
#                 id_incoming = 9000005
#                 id_outcoming = 21
#                 other_id_incoming = 23
#                 first_id_outcoming = 13
#                 first_anti_id_outcoming = -13
#                 second_id_outcoming = 11
#                 second_anti_id_outcoming = -11

#                 llp_id = 9000005
#             elif 'ZH' in sel:
#                 id_incoming = 25
#                 id_outcoming = 35
#                 other_id_incoming = 23
#                 first_id_outcoming = 13
#                 first_anti_id_outcoming = -13
#                 second_id_outcoming = 11
#                 second_anti_id_outcoming = -11

#                 llp_id = 35
#             elif 'HZZd' in sel:
#                 id_incoming = 25
#                 id_outcoming = 1023
#                 other_id_incoming = 23
#                 first_id_outcoming = None
#                 first_anti_id_outcoming = None
#                 second_id_outcoming = None
#                 second_anti_id_outcoming = None

#                 llp_id = 1023
#             elif 'HSS' in sel:
#                 id_incoming = 25
#                 id_outcoming = 35
#                 other_id_incoming = 23
#                 first_id_outcoming = 13
#                 first_anti_id_outcoming = -13
#                 second_id_outcoming = 11
#                 second_anti_id_outcoming = -11

#                 llp_id = 35
#             elif 'HChiChi' in sel:
#                 id_incoming = 9000005
#                 id_outcoming = 21
#                 other_id_incoming = 23
#                 first_id_outcoming = 13
#                 first_anti_id_outcoming = -13
#                 second_id_outcoming = 11
#                 second_anti_id_outcoming = -11

#                 llp_id = 3000001

#              # Parsing the HEPMC file in [GeV]
#             (px_TOT,
#              py_TOT,
#              pz_TOT,
#              E_TOT,
#              mass_TOT,
#              pdg_TOT,
#              px_Z,
#              py_Z,
#              pz_Z) = cmfp.parsing_hepmc( 
#                         sel,
#                         events,
#                         id_incoming,
#                         id_outcoming,
#                         other_id_incoming, 
#                         first_id_outcoming, 
#                         first_anti_id_outcoming, 
#                         second_id_outcoming, 
#                         second_anti_id_outcoming,
#                     )
            
#             if sel not in ["ZALP", "HZZd"]:
#                 px_tot, py_tot, pz_tot, E_tot, mass_tot, pdg_tot = cmfp.conversion_one_list(px_TOT, py_TOT, pz_TOT, E_TOT, mass_TOT, pdg_TOT) # Obtaining data in one list         [GeV]
#                 px_DH1, px_DH2, py_DH1, py_DH2, pz_DH1, pz_DH2, pdg_tot_DH1, pdg_tot_DH2, E_DH1, E_DH2, mass_DH1, mass_DH2 = cmfp.recover(px_tot, py_tot, pz_tot, E_tot, mass_tot, pdg_tot) # Separate data from DH1 and DH2
#                 if sel == "ZH":
#                     px_Z, py_Z, pz_Z, _, _, _ = cmfp.conversion_one_list(px_Z, py_Z, pz_Z, E_TOT, mass_TOT, pdg_TOT)
#                     px_Z, py_Z, pz_Z = np.array(px_Z), np.array(py_Z), np.array(pz_Z)
#             else:
#                 px_tot, py_tot, pz_tot, E_tot, mass_tot, pdg_tot = cmfp.conversion_one_list(px_TOT, py_TOT, pz_TOT, E_TOT, mass_TOT, pdg_TOT) # Obtaining data in one list in [GeV]
#                 px_Z, py_Z, pz_Z, _, _, _ = cmfp.conversion_one_list(px_Z, py_Z, pz_Z, E_TOT, mass_TOT, pdg_TOT)
                
#                 px_DH1, py_DH1, pz_DH1, pdg_tot_DH1, E_DH1, mass_DH1 = np.array(px_tot), np.array(py_tot), np.array(pz_tot), np.array(pdg_tot), np.array(E_tot), np.array(mass_tot) # in [GeV]
#                 px_Z, py_Z, pz_Z = np.array(px_Z), np.array(py_Z), np.array(pz_Z)
                
#                 px_DH2, py_DH2, pz_DH2, pdg_tot_DH2, E_DH2, mass_DH2 = px_DH1, py_DH1, pz_DH1, pdg_tot_DH1, E_DH1, mass_DH1

#             beta_DH1, gamma_DH1, pT_DH1, eta_DH1 = cmfp.kinematics(px_DH1, py_DH1, pz_DH1, E_DH1) # Computing kinematics for DH1
#             beta_DH2, gamma_DH2, pT_DH2, eta_DH2 = cmfp.kinematics(px_DH2, py_DH2, pz_DH2, E_DH2) # Computing kinematics for DH2
                
#             Lxy_tot_DH1, Lz_tot_DH1 = cmfp.decaylength(px_DH1, py_DH1, pz_DH1, E_DH1, gamma_DH1, tauN) # Computing the decay lenght for DH1            [m]
#             Lxy_tot_DH2, Lz_tot_DH2 = cmfp.decaylength(px_DH2, py_DH2, pz_DH2, E_DH2, gamma_DH2, tauN) # Computing the decay lenght for DH2            [m]

#             if sel not in ["ZALP", "HZZd", "ZH"]:
#                 ET_DH1, ET_DH2, Z_pT, Z_eta = compute_event_features(
#                     px_DH1, py_DH1, pz_DH1, E_DH1,
#                     px_DH2, py_DH2, pz_DH2, E_DH2,
#                     1, 1, 1
#                 )

#             else:
#                 ET_DH1, ET_DH2, Z_pT, Z_eta = compute_event_features(
#                     px_DH1, py_DH1, pz_DH1, E_DH1,
#                     px_DH2, py_DH2, pz_DH2, E_DH2,
#                     px_Z, py_Z, pz_Z
#                 )
#                 if len(Z_pT) != len(px_DH1):
#                     print(f"[WARN] Length mismatch in {folder_name} : "
#                         f"Z={len(Z_pT)} vs LLP={len(px_DH1)}")

#                     missing = len(px_DH1) - len(Z_pT)

#                     if missing > 0:
#                         Z_pT = np.concatenate([Z_pT, np.full(missing, np.nan)])
#                         Z_eta = np.concatenate([Z_eta, np.full(missing, np.nan)])


#             def debug_len(name, arr):
#                 try:
#                     print(f"{name:20s} | len = {len(arr)}")
#                     if len(arr) > 0 and hasattr(arr[0], "__len__"):
#                         print(f"{name:20s} | sublen[0] = {len(arr[0])}")
#                 except Exception as e:
#                     print(f"{name:20s} | ERROR: {e}")
            
            
#             print("\n" + "="*60)
#             print("DEBUG LENGTHS - compute_event_features")
#             print("="*60)
            
#             debug_len("px_TOT", px_TOT)
#             debug_len("px_DH1", px_DH1)
#             debug_len("px_DH2", px_DH2)
            
#             debug_len("Lxy_tot_DH1", Lxy_tot_DH1)
#             debug_len("Lxy_tot_DH2", Lxy_tot_DH2)
            
#             debug_len("Lz_tot_DH1", Lz_tot_DH1)
#             debug_len("Lz_tot_DH2", Lz_tot_DH2)
            
#             debug_len("eta_DH1", eta_DH1)
#             debug_len("eta_DH2", eta_DH2)
            
#             debug_len("pT_DH1", pT_DH1)
#             debug_len("pT_DH2", pT_DH2)
            
#             debug_len("Z_pT", Z_pT)
#             debug_len("Z_eta", Z_eta)
            
#             debug_len("tauN", tauN)
            
#             print("="*60 + "\n")
            
    
#             n_events = len(px_DH1)
#             print(n_events)
#             n_tau = len(tauN)
#             n_rows = n_events * n_tau

#             print("mean Lxy [raw] =", np.mean(np.concatenate(Lxy_tot_DH1)))
#             print("max  Lxy [raw] =", np.max(np.concatenate(Lxy_tot_DH1)))
    
#             df_pythia = pd.DataFrame({
#                 "llp1_Lxy":         np.concatenate(Lxy_tot_DH1),
#                 "llp1_Lz":          np.concatenate(Lz_tot_DH1),
#                 "llp1_eta":         np.tile(eta_DH1, n_tau),
#                 "llp1_pT":          np.tile(pT_DH1, n_tau),
#                 "llp1_ET":          np.tile(ET_DH1, n_tau),
#                 "llp1_gamma":       np.tile(gamma_DH1, n_tau),
#                 "llp1_mass":        np.tile(mass_DH1, n_tau),
#                 "llp1_child_pdgId": 0,
#                 "llp2_Lxy":         np.concatenate(Lxy_tot_DH2),
#                 "llp2_Lz":          np.concatenate(Lz_tot_DH2),
#                 "llp2_eta":         np.tile(eta_DH2, n_tau),
#                 "llp2_pT":          np.tile(pT_DH2, n_tau),
#                 "llp2_ET":          np.tile(ET_DH2, n_tau),
#                 "llp2_gamma":       np.tile(gamma_DH2, n_tau),
#                 "llp2_mass":        np.tile(mass_DH2, n_tau),
#                 "llp2_child_pdgId": 0,                
#                 "Z_pt":  np.tile(Z_pT, n_tau) if sel in ["ZALP", "HZZd", "ZH"] else np.full(n_rows, np.nan),
#                 "Z_eta": np.tile(Z_eta, n_tau) if sel in ["ZALP", "HZZd", "ZH"] else np.full(n_rows, np.nan),
                
#                 "ctau":             np.repeat(tauN, n_events),
            
#                 "n_events":         np.full(n_rows, n_events),
#                 "filename":         np.full(n_rows, folder_name),
#                 "m_mediator":       np.full(n_rows, mass_mediator),
#                 "m_llp":            np.full(n_rows, mass_llp),
#                 "channel":          np.full(n_rows, channel),
#             })
            
#             df_all_pythia.append(df_pythia)

#             #MG
#             # try:
#             #     MG_events = lhe_event(MG_file_selection)
#             # except OSError as e:
#             #     print(f"[ERROR] Cannot read LHE file: {MG_file_selection}")
#             #     print(f"[ERROR] Skipping MG for this sample, keeping Pythia.")
#             #     continue
            
#             # px, py, pz, pdg, E, MASS, px_Z, py_Z, pz_Z = cmfp.parsing_LHE(MG_events, llp_id, other_id_incoming) #Parsing the LHE file

#             # if sel not in ["ZALP", "HZZd", "ZH"]:
#             #     MG_px_DH1, MG_py_DH1,MG_pz_DH1,MG_E_DH1,MG_mass_DH1,MG_pdg_DH1_1 = cmfp.recover_MG_DH1(px, py, pz, E, MASS, pdg) # Separate data from DH1 and DH2
#             #     beta, MG_gamma_DH1, MG_pT_DH1,MG_eta_DH1 = cmfp.kinematics(MG_px_DH1, MG_py_DH1, MG_pz_DH1, MG_E_DH1) # Computing kinematics for DH1
                
#             #     MG_px_DH2, MG_py_DH2,MG_pz_DH2,MG_E_DH2,MG_mass_DH2,MG_pdg_DH2_1 = cmfp.recover_MG_DH2(px, py, pz, E, MASS, pdg) # Separate data from DH1 and DH2
#             #     beta2, MG_gamma_DH2, MG_pT_DH2,MG_eta_DH2 = cmfp.kinematics(MG_px_DH2, MG_py_DH2, MG_pz_DH2, MG_E_DH2) # Computing kinematics for DH2
#             # else:
#             #     MG_px_DH1, MG_py_DH1, MG_pz_DH1, MG_E_DH1, MG_mass_DH1, MG_pdg_DH1_1, px_Z, py_Z, pz_Z = np.array(px), np.array(py), np.array(pz), np.array(E), np.array(MASS), np.array(pdg), np.array(px_Z), np.array(py_Z), np.array(pz_Z)
#             #     beta, MG_gamma_DH1, MG_pT_DH1,MG_eta_DH1  = cmfp.kinematics(MG_px_DH1, MG_py_DH1, MG_pz_DH1, MG_E_DH1) # Computing kinematics for DH1
                
#             #     MG_px_DH2, MG_py_DH2,MG_pz_DH2,MG_E_DH2,MG_mass_DH2,MG_pdg_DH2_1 = MG_px_DH1, MG_py_DH1,MG_pz_DH1,MG_E_DH1,MG_mass_DH1,MG_pdg_DH1_1 # DH1 = DH2
#             #     beta2, MG_gamma_DH2, MG_pT_DH2,MG_eta_DH2 = beta, MG_gamma_DH1, MG_pT_DH1,MG_eta_DH1 # DH1 = DH2
            
#             # MG_Lxy_tot_DH1, MG_Lz_tot_DH1 = cmfp.decaylength(MG_px_DH1, MG_py_DH1, MG_pz_DH1, MG_E_DH1, MG_gamma_DH1, tauN) # Computing decay lenght for DH1
#             # MG_Lxy_tot_DH2, MG_Lz_tot_DH2 = cmfp.decaylength(MG_px_DH2, MG_py_DH2, MG_pz_DH2, MG_E_DH2, MG_gamma_DH2, tauN) # Computing decay lenght for DH2

#             # if sel not in ["ZALP", "HZZd", "ZH"]:
#             #     MG_ET_DH1, MG_ET_DH2, MG_Z_pT, MG_Z_eta = compute_event_features(
#             #         MG_px_DH1, MG_py_DH1, MG_pz_DH1, MG_E_DH1,
#             #         MG_px_DH2, MG_py_DH2, MG_pz_DH2, MG_E_DH2,
#             #         0, 0, 0
#             #     )

#             # else:
#             #     MG_ET_DH1, MG_ET_DH2, MG_Z_pT, MG_Z_eta = compute_event_features(
#             #         MG_px_DH1, MG_py_DH1, MG_pz_DH1, MG_E_DH1,
#             #         MG_px_DH2, MG_py_DH2, MG_pz_DH2, MG_E_DH2,
#             #         px_Z, py_Z, pz_Z
#             #     )
    
#             # n_events = len(MG_pT_DH1)
#             # n_tau = len(tauN)
#             # n_rows = n_events * n_tau
            
#             # df_mg = pd.DataFrame({
#             #     "llp1_Lxy":         np.concatenate(MG_Lxy_tot_DH1),
#             #     "llp1_Lz":          np.concatenate(MG_Lz_tot_DH1),
#             #     "llp1_eta":         np.tile(MG_eta_DH1, n_tau),
#             #     "llp1_pT":          np.tile(MG_pT_DH1, n_tau),
#             #     "llp1_ET":          np.tile(MG_ET_DH1, n_tau),
#             #     "llp1_gamma":       np.tile(MG_gamma_DH1, n_tau),
#             #     "llp1_mass":        np.tile(MG_mass_DH1, n_tau),
#             #     "llp1_child_pdgId": 0,
#             #     "llp2_Lxy":         np.concatenate(MG_Lxy_tot_DH2),
#             #     "llp2_Lz":          np.concatenate(MG_Lz_tot_DH2),
#             #     "llp2_eta":         np.tile(MG_eta_DH2, n_tau),
#             #     "llp2_pT":          np.tile(MG_pT_DH2, n_tau),
#             #     "llp2_ET":          np.tile(MG_ET_DH2, n_tau),
#             #     "llp2_gamma":       np.tile(MG_gamma_DH2, n_tau),
#             #     "llp2_mass":        np.tile(MG_mass_DH2, n_tau),
#             #     "llp2_child_pdgId": 0,
#             #     "Z_pt":  np.tile(Z_pT, n_tau) if sel in ["ZALP", "HZZd", "ZH"] else np.full(n_rows, np.nan),
#             #     "Z_eta": np.tile(Z_eta, n_tau) if sel in ["ZALP", "HZZd", "ZH"] else np.full(n_rows, np.nan),
            
#             #     "ctau":             np.repeat(tauN, n_events),
            
#             #     "n_events":         np.full(n_rows, n_events),
#             #     "filename":         np.full(n_rows, folder_name),
#             #     "m_mediator":       np.full(n_rows, mass_mediator),
#             #     "m_llp":            np.full(n_rows, mass_llp),
#             #     "channel":          np.full(n_rows, channel),
#             # })
    
#             # df_all_mg.append(df_mg)

#         df_all_pythia = pd.concat(df_all_pythia, ignore_index=True)
#         with open(save_path_pythia, "wb") as f:
#             pickle.dump(df_all_pythia, f)

#         # df_all_mg = pd.concat(df_all_mg, ignore_index=True)
#         # with open(save_path_mg, "wb") as f:
#         #     pickle.dump(df_all_mg, f)
    
#         print(f"\nSaved pythia df: {save_path_pythia}")
#         # print(f"\nSaved mg df: {save_path_mg}")
    
#         return df_all_pythia #, df_all_mg