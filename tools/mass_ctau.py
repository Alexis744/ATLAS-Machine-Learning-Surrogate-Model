from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence, Union, Tuple

import numpy as np
import uproot
import awkward as ak

MassKey = Union[float, Tuple[float, float]]

def parse_mass_token(token: str) -> float:
    """
    Convert a mass token from filename format to float.

    Examples
    --------
    "0p1" -> 0.1
    "125" -> 125.0
    """
    return float(token.replace("p", "."))


def infer_selection(file_path: str | Path) -> str:
    """
    Infer the signal selection from a file path or file name.

    Parameters
    ----------
    file_path:
        ROOT file path or file name.

    Returns
    -------
    str
        Signal selection among "ZALP", "ZH", "HZZd", "HSS", "HChiChi".

    Raises
    ------
    ValueError
        If the selection cannot be inferred.
    """
    name = Path(file_path).name.lower()

    if "hchichi" in name or "mchi" in name:
        return "HChiChi"

    if "hzzd" in name:
        return "HZZd"

    if "zalp" in name or "alp_z_ma" in name or "alp" in name:
        return "ZALP"

    if "hss" in name or re.search(r"mh\d+(?:p\d+)?_ms\d+(?:p\d+)?", name):
        return "HSS"

    if "zh" in name:
        return "ZH"

    raise ValueError(f"Cannot infer signal selection from file: {file_path}")

def extract_lte_mass_key(
    root_path: str | Path,
    sel: str,
) -> MassKey:
    """
    Extract the mass key from an LTE ROOT file.

    Parameters
    ----------
    root_path:
        LTE ROOT file path.

    sel:
        Signal selection. Supported values: "ZALP", "ZH", "HZZd".

    Returns
    -------
    float | tuple[float, float]
        - ZALP: LLP mass.
        - ZH/HZZd: `(mediator_mass, llp_mass)`.

    Raises
    ------
    ValueError
        If the selection is unsupported or the mass pattern is not found.
    """
    name = Path(root_path).name

    if sel == "ZALP":
        match = re.search(
            r"LT_ZALPma(?P<mass>\d+(?:p\d+)?)",
            name,
            re.IGNORECASE,
        )

        if match is None:
            raise ValueError(f"Cannot extract ZALP mass from LTE file: {name}")

        return parse_mass_token(match.group("mass"))

    if sel in {"ZH", "HZZd"}:
        match = re.search(
            r"H(?P<mH>\d+(?:p\d+)?)_S(?P<mS>\d+(?:p\d+)?)",
            name,
            re.IGNORECASE,
        )

        if match is None:
            raise ValueError(f"Cannot extract (mH, mS) from LTE file: {name}")

        return (
            parse_mass_token(match.group("mH")),
            parse_mass_token(match.group("mS")),
        )

    raise ValueError(f"Unsupported LTE selection: {sel}")

def extract_llp_mass(file_path: str | Path) -> float:
    """
    Extract the LLP mass from a ROOT file name.

    Supported patterns
    ------------------
    ZALP:
        ALP_Z_ma10
        ZALPma0p1

    ZH / HZZd:
        H125_S15
        H600_S50

    HSS:
        mH125_mS15

    HChiChi:
        mChi55

    Parameters
    ----------
    file_path:
        ROOT file path or file name.

    Returns
    -------
    float
        LLP mass.

    Raises
    ------
    ValueError
        If no supported LLP mass pattern is found.
    """
    name = Path(file_path).name

    patterns = [
        r"ALP_Z_ma(?P<mass>\d+(?:p\d+)?)",
        r"mA(?P<mass>\d+(?:p\d+)?)",
        r"ZALPma(?P<mass>\d+(?:p\d+)?)",
        r"H\d+(?:p\d+)?_S(?P<mass>\d+(?:p\d+)?)",
        r"mH\d+(?:p\d+)?_mS(?P<mass>\d+(?:p\d+)?)",
        r"mChi(?P<mass>\d+(?:p\d+)?)",
    ]

    for pattern in patterns:
        match = re.search(pattern, name, re.IGNORECASE)

        if match is not None:
            return parse_mass_token(match.group("mass"))

    raise ValueError(f"Cannot extract LLP mass from file: {name}")

def extract_mass_key(
    file_path: str | Path,
    sel: str | None = None,
) -> MassKey:
    """
    Extract the mass key used to group samples.

    Parameters
    ----------
    file_path:
        ROOT file path or file name.

    sel:
        Optional signal selection. If None, it is inferred from the file name.

    Returns
    -------
    float | tuple[float, float]
        - ZALP: LLP mass.
        - ZH/HZZd/HSS: `(mediator_mass, llp_mass)`.
        - HChiChi: LLP mass.

    Raises
    ------
    ValueError
        If the selection or mass pattern cannot be inferred.
    """
    name = Path(file_path).name
    selection = sel or infer_selection(file_path)

    llp_mass = extract_llp_mass(file_path)

    if selection in ["ZALP", "ZALP+"]:
        return llp_mass

    if selection in {"ZH", "HZZd"}:
        match = re.search(
            r"H(?P<mH>\d+(?:p\d+)?)_S(?P<mS>\d+(?:p\d+)?)",
            name,
            re.IGNORECASE,
        )

        if match is None:
            raise ValueError(f"Cannot extract mediator mass from file: {name}")

        return (
            parse_mass_token(match.group("mH")),
            llp_mass,
        )

    if selection == "HSS":
        match = re.search(
            r"mH(?P<mH>\d+(?:p\d+)?)_mS(?P<mS>\d+(?:p\d+)?)",
            name,
            re.IGNORECASE,
        )

        if match is None:
            raise ValueError(f"Cannot extract mediator mass from HSS file: {name}")

        return (
            parse_mass_token(match.group("mH")),
            llp_mass,
        )

    if selection == "HChiChi":
        return llp_mass

    raise ValueError(f"Unsupported selection: {selection}")

def compute_mean_ctau(
    root_file: str | Path,
    tree_name: str = "extrapTree",
    decay_length_branch: str = "llp1_decayLength",
    beta_branch: str = "llp1_beta",
    gamma_branch: str = "llp1_gamma",
    length_unit_scale: float = 1000.0,
) -> float:

    root_file = Path(root_file)

    with uproot.open(root_file) as root:

        # ------------------------------------------------------------
        # extrapTree
        # ------------------------------------------------------------
        if tree_name in root:
            tree = root[tree_name]

            arrays = tree.arrays(
                [decay_length_branch, beta_branch, gamma_branch],
                library="np"
            )

            decay_length = arrays[decay_length_branch]
            beta_gamma = arrays[beta_branch] * arrays[gamma_branch]

            valid = (
                np.isfinite(decay_length)
                & np.isfinite(beta_gamma)
                & (decay_length > 0)
                & (beta_gamma > 0)
            )

            ctau = decay_length[valid] / beta_gamma[valid]
            ctau = ctau / length_unit_scale  # mm -> m

        # ------------------------------------------------------------
        # truth_alp_properLifetime
        # ------------------------------------------------------------
        else:
            tree = root["reco"]

            if "truth_alp_properLifetime" not in tree.keys():
                raise KeyError(
                    f"Cannot compute ctau for {root_file}. "
                    "Missing truth_alp_properLifetime in reco tree."
                )

            tau = tree["truth_alp_properLifetime"].array(library="ak")

            tau = ak.to_numpy(ak.flatten(tau, axis=None))

            c_light = 3e8
            ctau = tau * c_light  # m

            valid = (
                np.isfinite(ctau)
                & (ctau > 0)
            )

            ctau = ctau[valid]

    if len(ctau) == 0:
        raise ValueError(f"No valid positive cτ found in file: {root_file}")

    return float(np.mean(ctau))

def build_ctau_map_by_filename(
    input_files: Sequence[str | Path],
) -> dict[str, float]:
    """
    Compute one cτ value per ROOT file.

    Parameters
    ----------
    input_files:
        ROOT files to process.

    Returns
    -------
    dict[str, float]
        Dictionary mapping file name to mean cτ.
    """
    ctau_map: dict[str, float] = {}

    for file_path in input_files:
        file_path = Path(file_path)
        ctau_map[file_path.name] = compute_mean_ctau(file_path)

    return ctau_map

def extract_ctau_from_filename(filename):
    """
    Extract ctau from filenames like:
      mA0p1_Ctau0p006_VBF_604633_mc23a_fullsim.root -> 0.006
      mA0p1_Ctau7p0_ggH_604617_mc23a_fullsim.root   -> 7.0
    """
    name = Path(filename).name

    match = re.search(r"Ctau([0-9]+p[0-9]+|[0-9]+)", name)

    if match is None:
        raise ValueError(f"Could not extract ctau from filename: {name}")

    ctau_str = match.group(1).replace("p", ".")

    return float(ctau_str)

def build_ctau_map_by_mass(
    input_files: Sequence[str | Path],
    sel: str | None = None,
) -> dict[MassKey, list[float]]:
    """
    Compute cτ values grouped by mass key.

    Parameters
    ----------
    input_files:
        ROOT files to process.

    sel:
        Optional signal selection. If None, each selection is inferred from its file name.

    Returns
    -------
    dict[float | tuple[float, float], list[float]]
        Dictionary mapping mass keys to lists of mean cτ values.
    """
    ctau_map: dict[MassKey, list[float]] = {}

    for file_path in input_files:
        mass_key = extract_mass_key(file_path, sel=sel)
        ctau = compute_mean_ctau(file_path)

        ctau_map.setdefault(mass_key, []).append(ctau)

    return ctau_map

def build_mass_to_files_map(
    input_files: Sequence[str | Path],
    sel: str | None = None,
) -> dict[MassKey, list[Path]]:
    """
    Group input files by mass key.

    Parameters
    ----------
    input_files:
        ROOT files to group.

    sel:
        Optional signal selection. If None, each selection is inferred from its file name.

    Returns
    -------
    dict[float | tuple[float, float], list[pathlib.Path]]
        Dictionary mapping mass keys to ROOT file paths.
    """
    mass_to_files: dict[MassKey, list[Path]] = {}

    for file_path in input_files:
        file_path = Path(file_path)
        mass_key = extract_mass_key(file_path, sel=sel)

        mass_to_files.setdefault(mass_key, []).append(file_path)

    return mass_to_files
