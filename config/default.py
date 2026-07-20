# config/default.py

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    """
    Central configuration object for the SuMo/MSVertex analysis pipeline.

    This class stores:
    - global input/output paths,
    - dataset configuration filenames,
    - analysis constants,
    - default scan parameters,
    - helper methods to build commonly used paths,
    - helper methods to define benchmark families.

    The dataclass is frozen to prevent accidental modification of the
    configuration during the execution of the pipeline.
    """

    # =========================
    # Global roots
    # =========================

    # Main EOS directory used by the pipeline.
    # This is where the pipeline stores its database, trained models,
    # plots, intermediate files, and analysis outputs.
    eos_root: Path = Path("/eos/user/a/agredelu/SuMo_OneForAll")     

    # Directory containing the standalone MSVertex samples.
    standalone_root: Path = Path("/eos/user/a/abhaddad/MSVtx_Standalone")  

    # Directory containing the extended/recast ZALP ntuples.
    zalp_extend_root: Path = Path("/eos/user/a/abhaddad/A3LP_ntuples_recast")  


    # =========================
    # HEPData
    # =========================

    hepdata_dir: Path = Path(__file__).resolve().parents[1] / "data"
    
    # =========================
    # Dataset config
    # =========================

    # Name of the directory, inside eos_root, where the dataset 
    # configuration pickle file is stored.
    dataset_config_dirname: str = "database"

    # Name of the pickle file containing the ROOT input paths and
    # feature lists for each benchmark.
    dataset_root_file: str = "dataset_root_file.pkl"

    # =========================
    # Physics / analysis constants
    # =========================

    # Integrated luminosity used for yield normalization.
    # Unit: pb^-1.
    lumi_pb: float = 140000.0

    # =========================
    # Default standalone scan
    # =========================

    # Minimum proper lifetime value used in the standalone cTau scan.
    ctau_min: float = 1e-4

    # Maximum proper lifetime value used in the standalone cTau scan.
    ctau_max: float = 2e3

    # Number of cTau points used in the logarithmic scan.
    nb_ctau: int = 20

    @property
    def dataset_config_dir(self) -> Path:
        """
        Return the directory containing the dataset configuration file.

        Returns
        -------
        Path
            Path to the dataset configuration directory.
        """
        return self.eos_root / self.dataset_config_dirname

    def dataset_config_filename(
        self,
    ) -> str:
        """
        Return the dataset configuration filename.

        Returns
        -------
        str
            Name of the pickle file containing the dataset configuration.
        """
        return self.dataset_root_file

    def dataset_config_path(
        self,
    ) -> Path:
        """
        Return the full path to the dataset configuration pickle file.

        Returns
        -------
        Path
            Full path to the dataset configuration file.
        """
        return self.dataset_config_dir / self.dataset_config_filename()

    def standalone_dir(self, sel: str) -> Path:
        """
        Return the standalone sample directory for a given benchmark.

        Parameters
        ----------
        sel : str
            Benchmark name, for example "ZALP", "ZH", "HZZd",
            "HSS", or "HChiChi".

        Returns
        -------
        Path
            Path to the standalone directory associated with the benchmark.
        """
        return self.standalone_root / sel

    @staticmethod
    def model_group_name(sel: str, prepare_all_model: bool) -> str:
        """
        Return the model group name associated with a benchmark.

        Parameters
        ----------
        sel : str
            Benchmark name.
        prepare_all_model : bool
            If False, the benchmark is treated independently and stored
            under the "No_family" directory.
            If True, the benchmark is assigned to its physics family.

        Returns
        -------
        str or Path
            Model group name or path-like group identifier.

        Notes
        -----
        The benchmarks are grouped into two physics families:

        - ZX_family:
          ZALP, HZZd, ZH

        - ggHX_family:
          HSS, HChiChi

        These families are used when training or evaluating a model on
        multiple related benchmarks together.
        """

        # If no family training is requested, keep the benchmark isolated.
        if not prepare_all_model:
            return Path("No_family") / sel

        # Z-associated or Z-like production family.
        if sel in ["ZALP", "HZZd", "ZH"]:
            return "ZX_family"

        # Gluon-gluon Higgs decay family.
        if sel in ["HSS", "HChiChi"]:
            return "ggHX_family"

        # Fail explicitly if an unknown benchmark name is provided.
        raise ValueError(f"Unknown selection group for sel={sel}")

    @staticmethod
    def model_group_members(sel: str) -> list[str]:
        """
        Return all benchmark members belonging to the same model family.

        Parameters
        ----------
        sel : str
            Benchmark name.

        Returns
        -------
        list[str]
            List of benchmark names belonging to the same physics family
            as the input benchmark.

        Notes
        -----
        This function is useful when a family-level model must be trained,
        evaluated, or applied to all benchmarks belonging to the same group.
        """

        # Z-associated or Z-like production family.
        if sel in ["ZALP", "HZZd", "ZH"]:
            return ["ZALP", "HZZd", "ZH"]

        # Gluon-gluon Higgs decay family.
        if sel in ["HSS", "HChiChi"]:
            return ["HSS", "HChiChi"]

        # Fail explicitly if an unknown benchmark name is provided.
        raise ValueError(f"Unknown selection group for sel={sel}")