from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

def evaluate(
    pkl_file,
    txt_file,
    X_train,
    X_test,
    y_test,
    y_train,
    classifier=None,
    shouldErase=False,
    base_dir_model=None,
    sel=None,
    data=None,
    idx_train=None,
    idx_test=None,
    df_all=None,
    event_level_path=None,
    zalp_extend=False,
):
    """
    Evaluate a trained classifier and cache the evaluation outputs.

    This function has two main behaviours:

    1. If a cached evaluation pickle already exists and shouldErase is False,
       the function reloads the saved probabilities and labels instead of
       recomputing them.

    2. Otherwise, the classifier is evaluated on the train and test samples,
       the predicted probabilities are computed, and the results are saved
       both as:
           - a human-readable text summary,
           - a pickle file containing arrays for later reuse.

    For the standard MSVertex classification, the expected classes are:

        0 -> NoSel
        1 -> A
        2 -> B
        3 -> C
        4 -> D

    For the extended ZALP ntuples, the expected classes are:

        0 -> NoSel
        1 -> isSR_NOSYS
        2 -> isSB_NOSYS

    Parameters
    ----------
    pkl_file : str or Path
        Path to the pickle file where evaluation results are saved or loaded.

    txt_file : str or Path
        Path to the text file where the evaluation summary is written.

    X_train, X_test
        Training and testing feature matrices.

    y_train, y_test
        Training and testing true class labels.

    classifier : object, optional
        Trained classifier implementing predict() and predict_proba().
        Required only when the evaluation must be recomputed.

    shouldErase : bool, default=False
        If True, ignore any existing cached evaluation file and recompute.

    df_all : pandas.DataFrame, optional
        Full dataframe before train/test splitting. Required if an event-level
        probability dataframe must be built.

    idx_train, idx_test : array-like, optional
        Original dataframe indices corresponding to the train and test splits.

    event_level_path : str or Path, optional
        Path where the event-level probability dataframe is saved.

    zalp_extend : bool, default=False
        If True, use the class convention of the extended ZALP ntuples.
        Event-level dataframe saving is currently only implemented for the
        standard five-class MSVertex setup.
    """
  
    # ------------------------------------------------------------------
    # Case 1: cached evaluation already exists
    # ------------------------------------------------------------------
    if os.path.exists(pkl_file) and not shouldErase:
        print("Loading evaluation results...")

        # Reload previously saved evaluation results.
        with open(pkl_file, "rb") as f:
            results = pickle.load(f)

            proba_test = results["proba_test"]
            proba_train = results["proba_train"]
            y_test = results["y_test"]
            y_train = results["y_train"]

            # Print class counts and summed predicted probabilities.
            if not zalp_extend:
                print(f"\nTEST: noSel={sum(y_test==0)}, A={sum(y_test==1)}, B={sum(y_test==2)}, C={sum(y_test==3)}, D={sum(y_test==4)} !A={sum(y_test!=1)}")
                print(f"\nSUM PROBA TEST: noSel={sum(proba_test)[0]:.2f} ,A={sum(proba_test)[1]:.2f}, B={sum(proba_test)[2]:.2f}, C={sum(proba_test)[3]:.2f}, D={sum(proba_test)[4]:.2f}")
                print(f"\nTRAIN: noSel={sum(y_train==0)}, A={sum(y_train==1)}, B={sum(y_train==2)}, C={sum(y_train==3)}, D={sum(y_train==4)} !A={sum(y_train!=1)}")
                print(f"\nSUM PROBA TRAIN: noSel={sum(proba_train)[0]:.2f} ,A={sum(proba_train)[1]:.2f}, B={sum(proba_train)[2]:.2f}, C={sum(proba_train)[3]:.2f}, D={sum(proba_train)[4]:.2f}")
            else:
                print(f"\nTEST: noSel={sum(y_test==0)}, isSR_NOSYS={sum(y_test==1)}, isSB_NOSYS={sum(y_test==2)}")
                print(f"\nSUM PROBA TEST: noSel={sum(proba_test)[0]:.2f} ,isSR_NOSYS={sum(proba_test)[1]:.2f}, isSB_NOSYS={sum(proba_test)[2]:.2f}")
                print(f"\nTRAIN: noSel={sum(y_train==0)}, isSR_NOSYS={sum(y_train==1)}, isSB_NOSYS={sum(y_train==2)}")
                print(f"\nSUM PROBA TRAIN: noSel={sum(proba_train)[0]:.2f} ,isSR_NOSYS={sum(proba_train)[1]:.2f}, isSB_NOSYS={sum(proba_train)[2]:.2f}")


        if not zalp_extend:
            if os.path.exists(event_level_path):
                print("Evaluation dataframe already exist, SKIP")
                return results
            else:
                df_evt_test = build_event_level_proba_df(
                    df_all=df_all,
                    idx=idx_test,
                    y_true=y_test,
                    proba=proba_test,
                    split_name="test",
                )

                df_evt_train = build_event_level_proba_df(
                    df_all=df_all,
                    idx=idx_train,
                    y_true=y_train,
                    proba=proba_train,
                    split_name="train",
                )

                df_evt = pd.concat([df_evt_train, df_evt_test], ignore_index=True)

                with open(event_level_path, "wb") as f:
                    pickle.dump(df_evt, f)

                print(f"[OK] Event-level probability dataframe saved -> {event_level_path}")

                return results
        else:
            return results
    
    # ------------------------------------------------------------------
    # Rebuild the event-level probability dataframe if needed.
    #
    # This dataframe stores one row per event with:
    # - original event information,
    # - train/test split label,
    # - true class,
    # - predicted class,
    # - predicted probability for each class,
    # - diagnostic quantities such as entropy and prediction margin.
    #
    # This is only implemented for the standard five-class setup.
    # ------------------------------------------------------------------
    else:
        print("No evaluation results found. Evaluation of the model...")
    
        # Compute predicted class probabilities for test and train samples.
        #
        # Shape:
        #   proba_test  -> (n_test_events, n_classes)
        #   proba_train -> (n_train_events, n_classes)
        proba_test = classifier.predict_proba(X_test)
        proba_train = classifier.predict_proba(X_train)
        
        # Compute hard class predictions.
        y_pred = classifier.predict(X_test)
        y_pred_train = classifier.predict(X_train)

        # Optionally save an event-level probability dataframe.
        #
        # This is useful for detailed debugging, especially to identify:
        # - events with large misclassification scores,
        # - low-confidence predictions,
        # - problematic phase-space regions.
        if event_level_path is not None and not zalp_extend:

            df_evt_test = build_event_level_proba_df(
                df_all=df_all,
                idx=idx_test,
                y_true=y_test,
                proba=proba_test,
                split_name="test",
            )

            df_evt_train = build_event_level_proba_df(
                df_all=df_all,
                idx=idx_train,
                y_true=y_train,
                proba=proba_train,
                split_name="train",
            )

            df_evt = pd.concat([df_evt_train, df_evt_test], ignore_index=True)

            with open(event_level_path, "wb") as f:
                pickle.dump(df_evt, f)

            print(f"[OK] Event-level probability dataframe saved -> {event_level_path}")
        
        # ------------------------------------------------------------------
        # Write a text summary of the evaluation.
        #
        # For each class, the code compares:
        #   true number of events in the class
        # against:
        #   summed predicted probability assigned to that class
        #
        # This is directly relevant for the SuMo approach, since final yields
        # are obtained by summing probabilities over events.
        # ------------------------------------------------------------------
        with open(txt_file, "w") as f:
            def log(s):
                """
                Print a message to stdout and write it to the evaluation file.
                """
                print(s)
                f.write(s + "\n")

            if not zalp_extend:
                log(f"\nTEST: noSel={sum(y_test==0)}, A={sum(y_test==1)}, B={sum(y_test==2)}, C={sum(y_test==3)}, D={sum(y_test==4)} !A={sum(y_test!=1)}")
                log(f"\nSUM PROBA TEST: noSel={sum(proba_test)[0]:.2f} ,A={sum(proba_test)[1]:.2f}, B={sum(proba_test)[2]:.2f}, C={sum(proba_test)[3]:.2f}, D={sum(proba_test)[4]:.2f}")
                log(f"\nTRAIN: noSel={sum(y_train==0)}, A={sum(y_train==1)}, B={sum(y_train==2)}, C={sum(y_train==3)}, D={sum(y_train==4)} !A={sum(y_train!=1)}")
                log(f"\nSUM PROBA TRAIN: noSel={sum(proba_train)[0]:.2f} ,A={sum(proba_train)[1]:.2f}, B={sum(proba_train)[2]:.2f}, C={sum(proba_train)[3]:.2f}, D={sum(proba_train)[4]:.2f}")

                # Per-class relative deviation between the true class count
                # and the summed predicted probability for that class.
                #
                # A positive value means:
                #   true count > summed predicted probability
                #
                # A negative value means:
                #   true count < summed predicted probability
                for i, a in enumerate(["NoSel", "A", "B", "C", "D"]):
                    denom_test  = sum(y_test==i)  if sum(y_test==i)  != 0 else 1
                    denom_train = sum(y_train==i) if sum(y_train==i) != 0 else 1
            
                    log(f"\n\n{a}: {100*(sum(y_test==i)-sum(proba_test)[i])/denom_test:.2f}% "
                        f"(train: {100*(sum(y_train==i)-sum(proba_train)[i])/denom_train:.2f}%)")
            else:
                log(f"\nTEST: noSel={sum(y_test==0)}, isSR_NOSYS={sum(y_test==1)}, isSB_NOSYS={sum(y_test==2)}")
                log(f"\nSUM PROBA TEST: noSel={sum(proba_test)[0]:.2f} ,isSR_NOSYS={sum(proba_test)[1]:.2f}, isSB_NOSYS={sum(proba_test)[2]:.2f}")
                log(f"\nTRAIN: noSel={sum(y_train==0)}, isSR_NOSYS={sum(y_train==1)}, isSB_NOSYS={sum(y_train==2)}")
                log(f"\nSUM PROBA TRAIN: noSel={sum(proba_train)[0]:.2f} ,isSR_NOSYS={sum(proba_train)[1]:.2f}, isSB_NOSYS={sum(proba_train)[2]:.2f}")

                # Same deviation diagnostic for the three-class extended ZALP setup.
                for i, a in enumerate(["NoSel", "isSR", "isSB"]):
                    denom_test  = sum(y_test==i)  if sum(y_test==i)  != 0 else 1
                    denom_train = sum(y_train==i) if sum(y_train==i) != 0 else 1
            
                    log(f"\n\n{a}: {100*(sum(y_test==i)-sum(proba_test)[i])/denom_test:.2f}% "
                        f"(train: {100*(sum(y_train==i)-sum(proba_train)[i])/denom_train:.2f}%)")
        
            
        # Store all evaluation arrays in a dictionary for later reuse.
        results = {
            "proba_test": proba_test,
            "proba_train": proba_train,
            "y_test": y_test,
            "y_train": y_train,
            "y_pred": y_pred,
            "y_pred_train": y_pred_train,
        }
        
        # Cache the evaluation results to avoid recomputing predict_proba().
        with open(pkl_file, "wb") as f:
            pickle.dump(results, f)
        
        print(f"\nSaved: {txt_file} and {pkl_file}")

        return results

def build_event_level_proba_df(
    df_all: pd.DataFrame,
    idx,
    y_true,
    proba: np.ndarray,
    split_name: str,
) -> pd.DataFrame:
    """
    Build an event-level dataframe containing classifier probabilities.

    The output dataframe starts from the original rows of df_all selected by idx.
    It then adds prediction-related columns:

    - split:
        Train/test split name.

    - true_class:
        Integer label of the true class.

    - predicted_class:
        Integer label of the predicted class, obtained from argmax(proba).

    - proba_<class_name>:
        Predicted probability for each class.

    - proba_true_class:
        Probability assigned to the true class.

    - misclassification_score:
        Defined as 1 - proba_true_class.
        High values indicate events for which the classifier assigns a low
        probability to the correct class.

    - is_correct:
        Boolean flag indicating whether the hard prediction is correct.

    - prediction_margin:
        Difference between the highest and second-highest predicted
        probabilities. Low values indicate ambiguous predictions.

    - prediction_entropy:
        Entropy of the predicted probability distribution. High values indicate
        less confident predictions.

    Parameters
    ----------
    df_all : pandas.DataFrame
        Full dataframe before train/test splitting.

    idx : array-like
        Row indices selecting the events belonging to the current split.

    y_true : array-like
        True class labels for the selected events.

    proba : numpy.ndarray
        Predicted class probabilities with shape:
            (n_events, n_classes)

    split_name : str
        Name of the split, usually "train" or "test".

    Returns
    -------
    pandas.DataFrame
        Event-level dataframe enriched with prediction probabilities and
        diagnostic quantities.
    """

    # Class convention for the standard MSVertex five-class setup.
    class_names = ["NoSel", "A", "B", "C", "D"]

    # Convert inputs to numpy arrays to ensure consistent indexing and shapes.
    idx = np.asarray(idx)
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)

    # Sanity check: all event-level arrays must describe the same number of events.
    if len(idx) != len(y_true) or len(y_true) != len(proba):
        raise ValueError(
            f"Inconsistent lengths: idx={len(idx)}, "
            f"y_true={len(y_true)}, proba={len(proba)}"
        )

    # Select the original rows corresponding to this split.
    # The index is reset so that the output dataframe has a clean 0..N-1 index.
    df_evt = df_all.iloc[idx].copy().reset_index(drop=True)

    # Store split and class information.
    df_evt["split"] = split_name
    df_evt["true_class"] = y_true
    df_evt["predicted_class"] = np.argmax(proba, axis=1).astype(int)

    # Add one probability column per class.
    for class_id, class_name in enumerate(class_names):
        df_evt[f"proba_{class_name}"] = proba[:, class_id]

    # Row index inside the current split.
    event_indices = np.arange(len(y_true))

    # Probability assigned to the correct class for each event.
    df_evt["proba_true_class"] = proba[event_indices, y_true]

    # Event-level error score.
    # The closer this is to 1, the less probability was assigned to the true class.
    df_evt["misclassification_score"] = 1.0 - df_evt["proba_true_class"]

    # Boolean flag for hard-classification correctness.
    df_evt["is_correct"] = df_evt["predicted_class"] == df_evt["true_class"]

    # Prediction margin:
    # difference between the most likely and second-most likely classes.
    # Small margin means the classifier is uncertain between two classes.
    sorted_proba = np.sort(proba, axis=1)
    df_evt["prediction_margin"] = sorted_proba[:, -1] - sorted_proba[:, -2]

    # Numerical protection before computing log(probability).
    eps = 1e-12
    safe_proba = np.clip(proba, eps, 1.0)

    # Shannon entropy of the predicted probability distribution.
    # Larger entropy means a less confident/more spread prediction.
    df_evt["prediction_entropy"] = -np.sum(
        safe_proba * np.log(safe_proba),
        axis=1,
    )

    return df_evt
