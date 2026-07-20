import glob

from typing import Any

from config.default import PipelineConfig


def prepare_paths(
    sel: str,
    in_dirs: dict[str, Any],
    config: PipelineConfig,
    prepare_all_model: bool = False,
) -> dict[str, Any]:
    """
    Prepare all input/output paths used by the pipeline for one benchmark.

    This function centralizes the directory structure of the analysis.
    It creates the required folders and returns a dictionary containing:
      - model directories,
      - dataset/cache paths,
      - evaluation paths,
      - standalone sample paths,
      - yield and limit output paths,
      - plotting paths,
      - runtime inputs such as feature lists and ROOT files.

    Parameters
    ----------
    sel : str
        Benchmark currently being processed.
        Examples: "ZALP", "ZH", "HZZd", "HSS", "HChiChi".

    in_dirs : dict[str, Any]
        Dataset configuration dictionary.
        It must contain, for each benchmark:
          - the ROOT input path pattern,
          - the list of input features.

    config : PipelineConfig
        Global pipeline configuration object containing EOS roots,
        dataset paths, and benchmark-family definitions.

    prepare_all_model : bool, default=False
        If False, prepare a benchmark-specific model directory.
        If True, prepare a family-level model directory, for example:
          - ZX_family for ZALP, ZH, HZZd,
          - ggHX_family for HSS, HChiChi.

    Returns
    -------
    dict[str, Any]
        Dictionary containing all paths and runtime inputs required by
        the rest of the pipeline.
    """

    # ------------------------------------------------------------------
    # Resolve the owner of the model directory.
    #
    # If prepare_all_model=False:
    #   model_owner = No_family/<sel>
    #
    # If prepare_all_model=True:
    #   model_owner = ZX_family or ggHX_family
    #
    # This controls whether the classifier is trained for a single
    # benchmark or for a whole physics family.
    # ------------------------------------------------------------------
    model_owner = config.model_group_name(
        sel=sel,
        prepare_all_model=prepare_all_model,
    )

    # Base directory for this classifier or family classifier.
    classifier_base_dir = config.eos_root / model_owner

    # ------------------------------------------------------------------
    # Main classifier directories
    # ------------------------------------------------------------------
    # data:
    #   Stores cached pandas dataframes and train/test datasets.
    #
    # models:
    #   Stores the trained classifier, scaler parameters, and feature list.
    #
    # evaluation:
    #   Stores evaluation summaries, predicted probabilities, and
    #   event-level diagnostic dataframes.
    #
    # training_plots:
    #   Stores diagnostic plots produced during training/evaluation.
    # ------------------------------------------------------------------
    data_dir = classifier_base_dir / "data"
    model_dir = classifier_base_dir / "models"
    eval_dir = classifier_base_dir / "evaluation"
    training_plot_dir = classifier_base_dir / "training_plots"

    # ------------------------------------------------------------------
    # Benchmark-specific result directories
    # ------------------------------------------------------------------
    # Even when a family-level model is used, the final results are still
    # stored separately for each benchmark selection.
    # ------------------------------------------------------------------
    results_dir = classifier_base_dir / f"{sel}_results"
    results_standalone_dir = results_dir / "standalone_results"
    results_plots_dir = results_dir / "plots"

    # Directory used to store parsed standalone generated samples.
    standalone_dir = results_standalone_dir / "data"

    # Create all required directories.
    dirs_to_create = [
        classifier_base_dir,
        data_dir,
        model_dir,
        eval_dir,
        training_plot_dir,
        results_dir,
        results_standalone_dir,
        results_plots_dir,
        standalone_dir,
    ]

    for directory in dirs_to_create:
        directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Select the input datasets.
    #
    # In single-benchmark mode:
    #   only the requested benchmark is used.
    #
    # In family-model mode:
    #   all benchmarks belonging to the same physics family are used.
    # ------------------------------------------------------------------
    if prepare_all_model:
        group = config.model_group_members(sel)
        inputs = {key: in_dirs[key] for key in group}
    else:
        inputs = {sel: in_dirs[sel]}

    # Feature list used by the classifier.
    #
    # The feature list is taken from the current benchmark `sel`.
    # This assumes that all benchmarks in a family share a compatible
    # feature structure.
    feature_list = inputs[sel]["features"]

    # ------------------------------------------------------------------
    # Resolve all ROOT input files.
    #
    # The dataset configuration stores glob patterns. Here they are expanded
    # into actual ROOT filenames.
    # ------------------------------------------------------------------
    input_files = []
    for dataset_config in inputs.values():
        input_files.extend(glob.glob(dataset_config["path"]))

    # Remove duplicates and enforce a deterministic ordering.
    input_files = sorted(set(input_files))

    # Fail explicitly if no ROOT file is found.
    if not input_files:
        raise FileNotFoundError(
            f"No ROOT files found for selection {sel}. "
            "Check dataset config paths and EOS availability."
        )

    # ------------------------------------------------------------------
    # Return all paths and runtime inputs used by downstream functions.
    # ------------------------------------------------------------------
    return {
        # =========================
        # Main directories
        # =========================

        # Base directory for the current classifier or family classifier.
        "classifier_base_dir": classifier_base_dir,

        # Cached dataframes and train/test datasets.
        "data_dir": data_dir,

        # Trained model and preprocessing objects.
        "model_dir": model_dir,

        # Evaluation outputs.
        "eval_dir": eval_dir,

        # Training and validation diagnostic plots.
        "training_plot_dir": training_plot_dir,

        # Benchmark-specific result directory.
        "results_dir": results_dir,

        # Standalone application results.
        "results_standalone_dir": results_standalone_dir,

        # Final result plots.
        "results_plots_dir": results_plots_dir,

        # Parsed standalone data.
        "standalone_dir": standalone_dir,

        # =========================
        # Data / dataset files
        # =========================

        # Cached list of input dataframes.
        "dataframes_path": data_dir / "dataframes.pkl",

        # Cached train/test dataset.
        "dataset_path": data_dir / "dataset.pkl",

        # =========================
        # Model files
        # =========================

        # Serialized trained classifier.
        "model_path": model_dir / "classifier.pkl",

        # StandardScaler standard deviations.
        "std_path": model_dir / "scaler_std.npy",

        # StandardScaler means.
        "mean_path": model_dir / "scaler_mean.npy",

        # Text file storing the ordered list of features used by the model.
        "features_path": model_dir / "features.txt",

        # =========================
        # Evaluation files
        # =========================

        # Readable evaluation summary.
        "evaluation_txt_path": eval_dir / "evaluation_results.txt",

        # Pickled evaluation results, including predictions and probabilities.
        "evaluation_pkl_path": eval_dir / "eval_results.pkl",

        # Event-level dataframe containing per-event probabilities and diagnostics.
        "event_level_path": eval_dir / "df_event_level.pkl",

        # Cached standalone kinematic dataframe for this benchmark.
        "df_standalone_path": results_standalone_dir / f"Kinematics_dataframe_{sel}.pkl",

        # Directory or prefix used for applying limits to standalone samples.
        "limit_application": results_standalone_dir / "Application_limits",

        # =========================
        # Standalone parsing files
        # =========================

        # Parsed standalone samples generated with Pythia.
        "save_path_pythia": standalone_dir / "df_all_pythia.pkl",

        # Parsed standalone samples generated with MadGraph.
        "save_path_mg": standalone_dir / "df_all_mg.pkl",

        # =========================
        # Yield files
        # =========================

        # Yield dataframe for the nominal/official samples.
        "yields_pkl_path": results_dir / "yields.pkl",

        # Text log for nominal/official yield computation.
        "yields_txt_path": results_dir / "yields.txt",

        # Yield dataframe for standalone Pythia samples.
        "df_res_file_pythia": standalone_dir / "yields_pythia.pkl",

        # Text log for standalone Pythia yield computation.
        "txt_log_path_pythia": standalone_dir / "yields_pythia.txt",

        # Yield dataframe for standalone MadGraph samples.
        "df_res_file_mg": standalone_dir / "yields_mg.pkl",

        # Text log for standalone MadGraph yield computation.
        "txt_log_path_mg": standalone_dir / "yields_mg.txt",

        # =========================
        # Limit files
        # =========================

        # Limit dataframe for nominal/official samples.
        "limits_pkl_path": results_dir / "limits.pkl",

        # Text log for nominal/official limit computation.
        "limits_txt_path": results_dir / "limits.txt",

        # Limit dataframe for standalone Pythia samples.
        "limits_pkl_pythia": standalone_dir / "limits_pythia.pkl",

        # Text log for standalone Pythia limit computation.
        "limits_txt_pythia": standalone_dir / "limits_pythia.txt",

        # Limit dataframe for standalone MadGraph samples.
        "limits_pkl_mg": standalone_dir / "limits_mg.pkl",

        # Text log for standalone MadGraph limit computation.
        "limits_txt_mg": standalone_dir / "limits_mg.txt",

        # =========================
        # Plot files
        # =========================

        # Global classifier diagnostics.
        "full_diagnostics_plot_path": training_plot_dir / "full_diagnostics.png",

        # NoSel-specific diagnostics.
        "nosel_diagnostics_plot_path": training_plot_dir / "NoSel_diagnostics.png",

        # ABCD-region diagnostics.
        "abcd_diagnostics_plot_path": training_plot_dir / "ABCD_diagnostics.png",

        # =========================
        # Runtime inputs
        # =========================

        # Directory owner of the model, either a single benchmark or a family.
        "model_owner": model_owner,

        # Selected input benchmark configurations.
        "inputs": inputs,

        # Ordered feature list used for model training and application.
        "featureList": feature_list,

        # Expanded ROOT input files.
        "inputFiles": input_files,
    }