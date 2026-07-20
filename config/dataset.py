#!/usr/bin/env python3

"""
###################################
#           RUN EXAMPLE
###################################

python3 dataset.py \
--eos_path="/eos/user/a/agredelu"

###################################
#           RUN EXAMPLE
###################################

This script defines the ROOT input paths and the list of features used for each
signal benchmark. The configuration is saved as a pickle file in:

    <eos_path>/database/dataset_root_file.pkl

The saved file can then be loaded by the rest of the analysis pipeline.
"""

import pickle
from pathlib import Path
import argparse

# -------------------------------------------------------------------------
# Input ROOT files and associated feature lists for each benchmark.
#
# Notes:
# - Paths point to the ROOT ntuples used in the MSVertex reinterpretation.
# - Feature names must match the branch names stored in the ROOT files.
# - Units are indicated in comments when known.
# - Some features may be absent or filled with None depending on the benchmark.
# -------------------------------------------------------------------------
inDirs = {
    "ZALP": {
        "path": "/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/ZALP/*.root",
        "features": [
            "llp1_Lxy",           # LLP1 transverse decay distance in mm
            "llp1_Lz",            # LLP1 longitudinal decay position in mm
            "llp1_eta",           # LLP1 pseudorapidity
            "llp1_pT",            # LLP1 transverse momentum in MeV
            "llp1_ET",            # LLP1 transverse energy, may be unavailable
            "llp1_child_pdgId",   # PDG ID of LLP1 decay products

            "llp2_Lxy",           # LLP2 transverse decay distance, may be unavailable
            "llp2_Lz",            # LLP2 longitudinal decay position, may be unavailable
            "llp2_eta",           # LLP2 pseudorapidity, may be unavailable
            "llp2_pT",            # LLP2 transverse momentum, may be unavailable
            "llp2_ET",            # LLP2 transverse energy, may be unavailable
            "llp2_child_pdgId",   # PDG ID of LLP2 decay products, may be unavailable

            "Z_pt",               # Z boson transverse momentum in MeV
            "Z_eta",              # Z boson pseudorapidity
        ],
    },

    "ZALP+": {
        "path": "/eos/user/a/abhaddad/A3LP_ntuples_recast/*.root",
        "features": [
            "truth_alp_decayVtxZ",   # ALP longitudinal decay position Lz in mm
            "truth_alp_e",           # ALP energy in GeV
            "truth_alp_eta",         # ALP pseudorapidity
            "truth_alp_m",           # ALP mass in MeV
            "truth_alp_phi",         # ALP azimuthal angle
            "truth_alp_pt",          # ALP transverse momentum in GeV
            "truth_alp_pdgId",       # ALP PDG ID

            "dilepton_E_NOSYS",      # Dilepton system energy in GeV
            "dilepton_M_NOSYS",      # Dilepton invariant mass in GeV
            "dilepton_eta_NOSYS",    # Dilepton system pseudorapidity
            "dilepton_pT_NOSYS",     # Dilepton system transverse momentum in GeV
            "dilepton_phi_NOSYS",    # Dilepton system azimuthal angle
        ],
    },

    "ZH": {
        "path": "/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/ZH/*.root",
        "features": [
            "llp1_Lxy",
            "llp1_Lz",
            "llp1_eta",
            "llp1_pT",
            "llp1_ET",
            "llp1_child_pdgId",

            "llp2_Lxy",
            "llp2_Lz",
            "llp2_eta",
            "llp2_pT",
            "llp2_ET",
            "llp2_child_pdgId",

            "Z_pt",
            "Z_eta",
        ],
    },

    "HZZd": {
        "path": "/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/HZZd/*.root",
        "features": [
            "llp1_Lxy",
            "llp1_Lz",
            "llp1_eta",
            "llp1_pT",
            "llp1_ET",
            "llp1_child_pdgId",

            "llp2_Lxy",
            "llp2_Lz",
            "llp2_eta",
            "llp2_pT",
            "llp2_ET",
            "llp2_child_pdgId",

            "Z_pt",
            "Z_eta",
        ],
    },

    "HSS": {
        "path": "/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/HSS/*.root",
        "features": [
            "llp1_Lxy",
            "llp1_Lz",
            "llp1_eta",
            "llp1_pT",
            "llp1_ET",
            "llp1_child_pdgId",

            "llp2_Lxy",
            "llp2_Lz",
            "llp2_eta",
            "llp2_pT",
            "llp2_ET",
            "llp2_child_pdgId",
        ],
    },

    "HChiChi": {
        "path": "/afs/cern.ch/user/a/abhaddad/CernBox/MSVtx/HChiChi/*.root",
        "features": [
            "llp1_Lxy",
            "llp1_Lz",
            "llp1_eta",
            "llp1_pT",
            "llp1_ET",
            "llp1_child_pdgId",

            "llp2_Lxy",
            "llp2_Lz",
            "llp2_eta",
            "llp2_pT",
            "llp2_ET",
            "llp2_child_pdgId",
        ],
    },
}

def parse_args():
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments containing the EOS base path where the dataset
        configuration file will be saved.
    """

    parser = argparse.ArgumentParser(description="Database builder")

    parser.add_argument("--eos_path", type=str, required=True)

    return parser.parse_args()


def save_dataset(eos_path="/eos/user/a/agredelu"):
    """
    Save the benchmark input configuration as a pickle file.

    Parameters
    ----------
    eos_path : str
        Base EOS directory. The output file is written to:

            <eos_path>/database/dataset_root_file.pkl

    Notes
    -----
    The variables `mass` and `m_mediator` are added to the standard MSVertex
    benchmark feature lists before saving. They are not added to `ZALP+`,
    which uses a different ntuple format.
    """

    # Create the output directory if it does not already exist.
    base_dir = Path(eos_path) / "database"
    base_dir.mkdir(parents=True, exist_ok=True)

    in_dirs_to_save = inDirs.copy()

    # Add benchmark-level features used later in the analysis.
    #
    # These variables are expected by the pipeline for the standard
    # MSVertex samples. ZALP+ is excluded because it has a different branch
    # structure and already stores ALP-specific truth information.
    for key in ["ZALP", "ZH", "HZZd", "HSS", "HChiChi"]:
        in_dirs_to_save[key] = in_dirs_to_save[key].copy()
        in_dirs_to_save[key]["features"] = (
            in_dirs_to_save[key]["features"] + ["mass"]+ ["m_mediator"]
        )

    output_file = base_dir / "dataset_root_file.pkl"

    with open(output_file, "wb") as f:
        pickle.dump(in_dirs_to_save, f)

    print(f"Dataset configuration saved in {output_file}")

def main():
    """
    Main entry point of the script.

    The EOS path is read from the command line and passed to save_dataset().
    """
    args = parse_args()

    eos_path = args.eos_path

    save_dataset(args.eos_path)

if __name__ == "__main__":
    main()