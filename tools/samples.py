from __future__ import annotations

#########################################################################################
# Code attribution
#
# The following functions were originally developed by Thomas Chehab and are taken/adapted from:
#
#                    https://github.com/ThomasChehab/recastingCodes
#
# Please refer to the original repository and its license for reuse conditions.
#########################################################################################

import re
from pathlib import Path

import numpy as np
import uproot

def getSampleData(sigType: str):
    '''
    Returns the list of mass points as well as maps for the uncertainties and generator cross sections for the signal type.

    Parameters:
    -----------
    sigType: str
        The signal type. Allowed values: "ZALP", "HZZd", "ZH_LLP".

    Returns:
    --------
    masses: list
        The list of mass points.
    uncertMap: dict
        The dictionary with the mass point as the key and the value as a list of two floats representing the signal uncertainties for the barrel and endcap regions.
    genCxMap: dict
        The dictionary with the mass point as the key and the value as the generator cross section.
    genCxConversion: float
        The conversion factor to obtain the generator cross section in units of pb.
    '''
    if sigType == "ZALP":
        masses = ["ma0p1", "ma1", "ma10", "ma40"]
        uncertMap = {"ma0p1":[0.2,0.15], "ma1":[0.24,0.17], "ma10":[0.33,0.19], "ma40":[0.26,0.26]}
        genCxMap = {"ma0p1":0.002003, "ma1":0.002003, "ma10":0.002003, "ma40":0.002003}
        genCxConversion = 1
    elif sigType == "HZZd":
        masses = ["H125_S5_ctau600", "H125_S15", "H250_S50_ctau1600", "H250_S100_ctau3400", "H400_S100_ctau1600", "H400_S200_ctau4000", "H600_S150", "H600_S400_ctau4600"]
        # masses = ["H400_S200_ctau4000","H250_S50_ctau1600","H600_S400_ctau4600"]
        uncertMap =  {"H125_S15":[0.8,0.5],"H125_S5_ctau600":[0.73,0.42],"H400_S100_ctau1600":[0.53,0.21],"H600_S150":[0.54,0.2],"H250_S100_ctau3400":[0.49,0.37],"H400_S200_ctau4000":[0.51,0.33],"H250_S50_ctau1600":[0.67,0.25],"H600_S400_ctau4600":[0.66,0.46]}
        genCxMap = {"H125_S15":0.111,"H125_S5_ctau600":0.11,"H400_S100_ctau1600":0.621,"H600_S150":0.025,"H250_S100_ctau3400":1.05,"H400_S200_ctau4000":0.03,"H250_S50_ctau1600":0.029,"H600_S400_ctau4600":0.000459}
        genCxConversion = 1E-11
    elif sigType == "ZH":
        masses = ["H60_S5_ctau120", "H60_S15_ctau250","H125_S5_ctau100", "H125_S5_ctau300", "H125_S16_ctau300", "H125_S35_ctau750", "H125_S35_ctau2500", "H125_S55_ctau1000", "H125_S55_ctau3500","H200_S50_ctau1250", "H200_S80_ctau2000", "H400_S100_ctau1250", "H400_S175_ctau2500", "H600_S50_ctau400", "H600_S150_ctau1500", "H600_S150_ctau3500", "H600_S275_ctau2500", "H1000_S50_ctau300", "H1000_S275_ctau1500", "H1000_S275_ctau3500", "H1000_S475_ctau4500"]
        uncertMap = {"H60_S5_ctau120":[0.18,0.14], "H60_S15_ctau250":[0.4,0.15],"H125_S5_ctau100":[0.18,0.4], "H125_S5_ctau300":[0.22,0.15], "H125_S16_ctau300":[0.115,0.14], "H125_S35_ctau750":[0.86,0.12], "H125_S35_ctau2500":[0.41,0.27], "H125_S55_ctau1000":[0.61,0.15], "H125_S55_ctau3500":[0.52,0.19],"H200_S50_ctau1250":[0.42,0.17], "H200_S80_ctau2000":[0.56,0.22], "H400_S100_ctau1250":[0.40,0.17], "H400_S175_ctau2500":[0.66,0.26], "H600_S50_ctau400":[0.22,0.15], "H600_S150_ctau1500":[0.38,0.19], "H600_S150_ctau3500":[0.51,0.25], "H600_S275_ctau2500":[0.73,0.33], "H1000_S50_ctau300":[0.18,0.16], "H1000_S275_ctau1500":[0.43,0.24], "H1000_S275_ctau3500":[0.54,0.31], "H1000_S475_ctau4500":[0.72,0.52]}
        genCxMap = {"H60_S5_ctau120":30.06, "H60_S15_ctau250":37.458,"H125_S5_ctau100":0.526, "H125_S5_ctau300":0.525, "H125_S16_ctau300":0.559, "H125_S35_ctau750":0.687, "H125_S35_ctau2500":0.687, "H125_S55_ctau1000":0.748, "H125_S55_ctau3500":0.747,"H200_S50_ctau1250":6000, "H200_S80_ctau2000":6500, "H400_S100_ctau1250":2000, "H400_S175_ctau2500":3000, "H600_S50_ctau400":1750, "H600_S150_ctau1500":2000, "H600_S150_ctau3500":2750, "H600_S275_ctau2500":3000, "H1000_S50_ctau300":1750, "H1000_S275_ctau1500":2000, "H1000_S275_ctau3500":2250, "H1000_S475_ctau4500":3000}
        genCxConversion = 1E-5
    else:
        raise ValueError(f"Invalid signal type: {sigType}")

    return masses, uncertMap, genCxMap, genCxConversion

def getScaleFactor(file_name: str, sigType: str) -> float:
    """
    Retourne genCx * genCxConversion à partir du nom du fichier.

    Parameters
    ----------
    file_name : str
        Nom du fichier ROOT ou sample
    sigType : str
        "ZALP", "HZZd", ou "ZH"

    Returns
    -------
    float
        scale factor = genCx * genCxConversion
    """

    masses, _, genCxMap, genCxConversion = getSampleData(sigType)

    file_name = str(file_name)

    # Trouver la clé correspondante dans le nom du fichier
    for key in masses:
        if key in file_name:
            genCx = genCxMap[key]
            return genCx * genCxConversion

    raise ValueError(f"Aucune correspondance trouvée pour file: {file_name}")

def getSignalType(name: str):
    name = str(name).lower()

    SIGNAL_PATTERNS = {
        "ZALP": ["alp", "ma", "malp"],
        "HZZd": ["hzzd", "zzd"],
        "ZH":   ["zh", "llp"],
    }

    for signal, patterns in SIGNAL_PATTERNS.items():
        if any(p in name for p in patterns):
            return signal

    return None

def get_uncertainty(name: str):
    name = str(name)
    sigType = getSignalType(name)

    masses, uncertMap, genCxMap, genCxConversion = getSampleData(sigType)

    if name.startswith("Script"):
        # ---------------- ZALP ----------------
        if sigType == "ZALP":
            if name.startswith("Script"):
                name = name.replace("mALP", "ma")
                if "0.1" in name:
                    name = name.replace("0.1", "0p1")
    
        # ---------------- HZZd ----------------
        if sigType == "HZZd":
            # Exemple:
            # Script_mHZZd_125_15_Z  -> H125_S15
            # Script_mHZZd_250_50_Z -> H250_S50
            m = re.search(r"mHZZd_(\d+)_(\d+)", name)
            if m:
                mH = int(m.group(1))
                mS = int(m.group(2))
                name = f"H{mH}_S{mS}"
    
        # ---------------- ZH / ZH_LLP ----------------
        if sigType in ("ZH", "ZH_LLP"):
            # Si jamais tu as des noms du style Script_H125_S55_...
            m = re.search(r"H(\d+)_S(\d+)", name)
            if m:
                name = f"H{int(m.group(1))}_S{int(m.group(2))}"

    for mass in uncertMap:                             
        if mass in name or name in mass:
            barrel_unc, endcap_unc = uncertMap[mass]
            return {
                "barrel": barrel_unc,
                "endcap": endcap_unc
            }

    raise ValueError(f"No uncertainty found for sample: {name}")

def get_total_events(
    root_path: str | Path,
    tree_name: str = "extrapTree",
    weight_branch: str = "event_weight",
) -> float:

    root_path = Path(root_path)

    with uproot.open(root_path) as f:
        if tree_name not in f:
            raise KeyError(
                f"Tree '{tree_name}' not found in {root_path.name}. "
                f"Available keys: {list(f.keys())}"
            )

        tree = f[tree_name]

        if weight_branch in tree.keys():
            arr = tree[weight_branch].array(library="np")
            arr = arr[~np.isnan(arr)]
            return float(arr.sum())

        return float(tree.num_entries)

def get_scale_factor(file_name, sigType):
    """
    Retourne genCx * genCxConversion à partir du nom du fichier.

    Parameters
    ----------
    file_name : str
        Nom du fichier ROOT ou sample
    sigType : str
        "ZALP", "HZZd", ou "ZH"

    Returns
    -------
    float
        scale factor = genCx * genCxConversion
    """

    masses, _, genCxMap, genCxConversion = getSampleData(sigType)

    file_name = str(file_name)

    # Trouver la clé correspondante dans le nom du fichier
    for key in masses:
        if key in file_name:
            genCx = genCxMap[key]
            return genCx * genCxConversion

    raise ValueError(f"Aucune correspondance trouvée pour file: {file_name}")