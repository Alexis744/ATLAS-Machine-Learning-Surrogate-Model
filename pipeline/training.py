from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import onnx
import onnxruntime as ort
import os

from xgboost import XGBClassifier

from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import (
    calculate_linear_classifier_output_shapes,
)

from onnxmltools.convert.xgboost.operator_converters.XGBoost import (
    convert_xgboost,
)

# Register XGBClassifier with skl2onnx.
#
# XGBoost models are not natively handled by skl2onnx, so this registration
# specifies:
#   - how to infer the classifier output shapes;
#   - how to convert the XGBoost tree ensemble into ONNX operators;
#   - which conversion options are supported.
#
# In particular, ``zipmap=False`` can later be used to return class
# probabilities as a dense array of shape (n_events, n_classes), which is
# convenient for summing the predicted probabilities over all events.
update_registered_converter(
    XGBClassifier,
    "XGBoostXGBClassifier",
    calculate_linear_classifier_output_shapes,
    convert_xgboost,
    options={
        "nocl": [True, False],
        "zipmap": [True, False, "columns"],
    },
)

# ONNX compatibility settings.
#
# These opset versions are intentionally pinned to versions supported by the
# ONNX Runtime environment used to validate and deploy the surrogate model.
# Without an explicit target, skl2onnx may select a newer opset that the
# installed ONNX Runtime version cannot load.
#
# The empty domain "" corresponds to the main ONNX operator domain
# (ai.onnx), while "ai.onnx.ml" contains traditional machine-learning
# operators such as TreeEnsembleClassifier.
#
# Keep these values consistent with the minimum ONNX Runtime version declared
# in the project dependency files. Any change must be followed by an ONNX
# export and prediction-equivalence test.
ONNX_TARGET_OPSET = {
    "": 21,
    "ai.onnx.ml": 3,
}

def prepareDataset(
    dfs: Sequence[pd.DataFrame],
    featureList: Sequence[str],
    dataset_path: str | Path,
    test_size: float = 0.25,
    random_state: int = 21,
    shouldErase: bool = False,
):
    """
    Build and cache the train/test dataset used by the surrogate model.

    The input DataFrames are concatenated into a single event-level dataset.
    Features, class labels, event weights and row indices are then split
    simultaneously to preserve their correspondence.

    The StandardScaler is fitted only on the training subset to avoid leaking
    information from the test set into the preprocessing stage.

    Parameters
    ----------
    dfs:
        Sequence of event-level DataFrames to concatenate.

    featureList:
        Ordered list of input features used by the classifier. The same order
        must be preserved during training and inference.

    dataset_path:
        Path to the pickle file used to cache the prepared dataset.

    test_size:
        Fraction of events assigned to the test subset.

    random_state:
        Seed used to make the train/test split reproducible.

    shouldErase:
        If True, ignore any existing cached dataset and rebuild it.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test, w_train, w_test,
        scaler, idx_train, idx_test, df_all
    """

    dataset_path = Path(dataset_path)

    # Reuse a previously prepared dataset unless a full rebuild is requested.
    if dataset_path.exists() and not shouldErase:
        print(f"Loading prepared dataset from {dataset_path} ...")

        with dataset_path.open("rb") as f:
            cached = pickle.load(f)

        return cached["data"]

    print("Preparing dataset from scratch...")

    # Merge all input samples into one event-level dataframe and create a
    # continuous row index that can later be used with df_all.iloc.
    df_all = pd.concat(dfs, ignore_index=True)
    print("df_all shape:", df_all.shape)

    # Validate the schema before converting the DataFrame to NumPy arrays.
    required_cols = list(featureList) + ["class", "weight_total_NOSYS"]
    missing_cols = [col for col in required_cols if col not in df_all.columns]

    if missing_cols:
        raise KeyError(f"Missing columns in df_all: {missing_cols}")

    # Multiclass target:
    #   0 -> NoSel
    #   1 -> region A
    #   2 -> region B
    #   3 -> region C
    #   4 -> region D
    #
    # or
    #
    #   0 -> NoSel
    #   1 -> Signal region
    #   2 -> Side band
    target = df_all["class"].to_numpy(dtype=int)

    # Extract the model inputs in the exact order defined by featureList.
    features = df_all[list(featureList)].to_numpy(dtype=float)

    # Retrieve nominal event weights.
    # Undefined weights are replaced with zero. Negative weights are clipped
    # because this XGBoost training configuration requires non-negative sample
    # weights.
    weights = df_all["weight_total_NOSYS"].to_numpy(dtype=float)
    weights[np.isnan(weights)] = 0.0
    weights = np.clip(weights, 0.0, None)

    # Keep the original row positions so predictions can later be mapped back
    # to the complete event-level DataFrame.
    indices = np.arange(len(df_all))

    # Split features, labels, weights and indices in one operation to preserve
    # their alignment. Stratification keeps similar class proportions in the
    # training and test subsets.
    (
        X_train,
        X_test,
        y_train,
        y_test,
        w_train,
        w_test,
        idx_train,
        idx_test,
    ) = train_test_split(
        features,
        target,
        weights,
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    # Fit the scaler only on training events to prevent data leakage.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    # Apply the training-derived transformation to the test sample.
    X_test = scaler.transform(X_test)

    # Display a small diagnostic sample of the original, unscaled features.
    print("TRAIN feature head =")
    print(df_all[list(featureList)].head())

    data = (
        X_train,
        X_test,
        y_train,
        y_test,
        w_train,
        w_test,
        scaler,
        idx_train,
        idx_test,
        df_all,
    )

    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    # Store metadata with the cached arrays to make the preprocessing
    # configuration easier to inspect and reproduce.
    payload = {
        "model": "XGBoost",
        "featureList": list(featureList),
        "test_size": test_size,
        "random_state": random_state,
        "data": data,
    }

    with dataset_path.open("wb") as f:
        pickle.dump(payload, f)

    print(f"[OK] Prepared dataset saved -> {dataset_path}")
    print(f"[OK] Prepared feature list-> {featureList}")

    return data

def train_model(
    sel: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_path: str | Path,
    shouldErase: bool = False,
    train_with_weight: bool = False,
):
    """
    Train or load the XGBoost multiclass surrogate model.

    The classifier predicts one probability per analysis class and per event.
    These probabilities can later be summed over all events to estimate the
    expected signal yield in each analysis region.

    Parameters
    ----------
    sel:
        Signal selection or benchmark name, used for logging.

    X_train, y_train:
        Standardised training features and corresponding class labels.

    w_train:
        Non-negative training-event weights. Used only when
        train_with_weight is True.

    X_test, y_test:
        Independent test features and labels used to monitor the loss.

    model_path:
        Path where the trained classifier is saved.

    shouldErase:
        If True, retrain the classifier even if a cached model exists.

    train_with_weight:
        If True, use event weights during training.

    Returns
    -------
    XGBClassifier
        Loaded or newly trained classifier.
    """

    model_path = Path(model_path)
    onnx_path = model_path.with_suffix(".onnx")

    n_features = X_train.shape[1]

    # Reuse an existing trained model unless retraining was requested.
    if model_path.exists() and not shouldErase:
        print(
            "Loading trained XGBoost classifier from "
            f"{model_path}"
        )

        with model_path.open("rb") as file:
            classifier = pickle.load(file)

        # Create the ONNX file if only the pickle model exists.
        if not onnx_path.exists():
            print(
                "No ONNX model found. Exporting the loaded "
                "XGBoost classifier..."
            )

            export_xgboost_to_onnx(
                classifier=classifier,
                onnx_path=onnx_path,
                n_features=n_features,
            )

            validate_onnx_export(
                classifier=classifier,
                onnx_path=onnx_path,
                X_reference=X_test,
            )

        return classifier

    print(f"No trained XGBoost model found for {sel}. Training model...")

    # Five-class classifier corresponding to NoSel and the four ABCD regions.
    # The histogram tree method provides efficient CPU training.
    classifier = XGBClassifier(
        n_estimators=100,             
        learning_rate=0.1,        
        objective="multi:softprob",
        num_class=5,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1,
        tree_method="hist",        
        subsample=1.0,         
        colsample_bytree=1.0,    
        reg_lambda=1.0,
        verbosity=1,
    )

    # Training loop.
    fit_arguments = {
        "X": X_train,
        "y": y_train,
        "eval_set": [
            (X_train, y_train),
            (X_test, y_test),
        ],
        "verbose": True,
    }

    if train_with_weight:
        fit_arguments["sample_weight"] = w_train

    classifier.fit(**fit_arguments)

    # Save the Python/XGBoost representation.
    with model_path.open("wb") as file:
        pickle.dump(
            classifier,
            file,
        )

    print(f"[OK] Pickle model saved → {model_path}")

    # Save the portable ONNX representation.
    export_xgboost_to_onnx(
        classifier=classifier,
        onnx_path=onnx_path,
        n_features=n_features,
    )

    # Check that both implementations return the same probabilities.
    validate_onnx_export(
        classifier=classifier,
        onnx_path=onnx_path,
        X_reference=X_test,
    )

    return classifier

def save_params(
    std_path: str | Path,
    mean_path: str | Path,
    features_path: str | Path,
    featureList: Sequence[str],
    scaler: StandardScaler,
) -> None:
    """
    Export the preprocessing parameters required for standalone inference.

    The saved arrays reproduce the StandardScaler transformation:

        X_scaled = (X - mean) / standard_deviation

    The ordered feature list is also saved because using the correct numerical
    parameters with a different feature order would silently produce invalid
    predictions.

    Parameters
    ----------
    std_path:
        Output path for the feature standard deviations.

    mean_path:
        Output path for the feature means.

    features_path:
        Output path for the ordered feature list.

    featureList:
        Ordered feature names used during training.

    scaler:
        StandardScaler fitted on the training subset.
    """

    # Create all required parent directories before writing the files.
    for path in [std_path, mean_path, features_path]:
        dir_path = os.path.dirname(path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
            
    # StandardScaler stores variances in var_; take the square root to recover
    # the feature standard deviations.
    np.save(std_path, np.sqrt(scaler.var_))
    print(f"[OK] Scaler std saved → {std_path}")
    
    np.save(mean_path, scaler.mean_)
    print(f"[OK] Scaler mean saved → {mean_path}")
    
    # Save the feature names in their training order in a readable file.
    with open(features_path, "w") as f:
        f.write(str(featureList))

    print(f"[OK] Feature list saved → {features_path}")


def export_xgboost_to_onnx(
    classifier: XGBClassifier,
    onnx_path: str | Path,
    n_features: int,
) -> Path:
    """
    Export a trained XGBoost classifier to ONNX.

    The exported model expects a float32 array with shape
    ``(n_events, n_features)`` and returns:

    - the predicted class for every event;
    - the five class probabilities for every event.

    Parameters
    ----------
    classifier:
        Trained XGBoost multiclass classifier.

    onnx_path:
        Destination path of the ONNX model.

    n_features:
        Number of input features expected by the classifier.

    Returns
    -------
    Path
        Path of the exported ONNX model.
    """

    onnx_path = Path(onnx_path)

    initial_types = [
        (
            "float_input",
            FloatTensorType([None, n_features]),
        )
    ]

    # zipmap=False returns the probabilities as a regular
    # float tensor of shape (n_events, n_classes).
    conversion_options = {
        id(classifier): {
            "zipmap": False,
        }
    }

    onnx_model = convert_sklearn(
        classifier,
        name=onnx_path.stem,
        initial_types=initial_types,
        options=conversion_options,
        target_opset=ONNX_TARGET_OPSET,
    )

    # Check that the generated ONNX graph is structurally valid.
    onnx.checker.check_model(onnx_model)

    onnx_path.write_bytes(onnx_model.SerializeToString())

    print(f"[OK] ONNX model saved → {onnx_path}")

    return onnx_path

def validate_onnx_export(
    classifier: XGBClassifier,
    onnx_path: str | Path,
    X_reference: np.ndarray,
    max_events: int = 1000,
) -> None:
    """
    Compare XGBoost and ONNX probabilities on reference events.

    Parameters
    ----------
    classifier:
        Original trained XGBoost classifier.

    onnx_path:
        Path of the exported ONNX model.

    X_reference:
        Standardised input features, since the ONNX model exported here
        contains only the classifier.

    max_events:
        Maximum number of events used for the comparison.
    """

    onnx_path = Path(onnx_path)

    n_events = min(len(X_reference), max_events)

    X_check = np.asarray(
        X_reference[:n_events],
        dtype=np.float32,
    )

    xgboost_probabilities = classifier.predict_proba(X_check)

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {
            input_name: X_check,
        },
    )

    # With zipmap=False, the probabilities are represented by
    # the two-dimensional output with one column per class.
    probability_outputs = [
        output
        for output in outputs
        if isinstance(output, np.ndarray)
        and output.ndim == 2
        and output.shape[1] == len(classifier.classes_)
    ]

    if len(probability_outputs) != 1:
        output_shapes = [
            getattr(output, "shape", None)
            for output in outputs
        ]

        raise RuntimeError(
            "Could not uniquely identify the ONNX probability output. "
            f"Returned output shapes: {output_shapes}"
        )

    onnx_probabilities = probability_outputs[0]

    max_absolute_difference = np.max(
        np.abs(
            xgboost_probabilities
            - onnx_probabilities
        )
    )

    print(
        "[ONNX validation] "
        f"maximum probability difference = "
        f"{max_absolute_difference:.3e}"
    )

    np.testing.assert_allclose(
        onnx_probabilities,
        xgboost_probabilities,
        rtol=1e-5,
        atol=1e-6,
    )

    print("[OK] ONNX and XGBoost predictions are consistent")