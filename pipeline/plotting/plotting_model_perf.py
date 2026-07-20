import os

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import LogNorm
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

def plot_all_diagnostics(
    results,
    base_dir_model,
    sel,
    save_path_advanced_BDT1_diagnostics,
    save_path_advanced_BDT2_diagnostics,
    normalize=True,
):
    """
    Produce the main classifier diagnostic plots.

    The five-class MSVertex classifier predicts:

        0 -> NoSel
        1 -> A
        2 -> B
        3 -> C
        4 -> D

    For readability, the diagnostics are split into two parts:

    1. NoSel diagnostics:
       Binary problem separating:
           - NoSel events,
           - selected events, meaning A/B/C/D.

    2. ABCD diagnostics:
       Multiclass problem restricted to selected events only:
           - A,
           - B,
           - C,
           - D.

    Parameters
    ----------
    results : dict
        Dictionary returned by the evaluation step.
        It must contain y_train, y_test, proba_train, and proba_test.

    base_dir_model
        Base model directory. Currently not used in this function.

    sel
        Benchmark name. Currently not used in this function.

    save_path_advanced_BDT1_diagnostics
        Output path for the NoSel diagnostic plot.

    save_path_advanced_BDT2_diagnostics
        Output path for the ABCD diagnostic plot.

    normalize : bool, default=True
        Currently not used. Kept for compatibility with older calls.
    """

    # True train/test labels.
    y_train = results['y_train']
    y_test = results['y_test']
    
    # Predicted class probabilities.
    proba_train = results['proba_train']
    proba_test = results['proba_test']  
        
    # ============================================================
    # NoSel class diagnostics
    # ============================================================
    #
    # The NoSel diagnostic is treated as a binary classification task:
    #
    #   class 0 -> NoSel
    #   class 1 -> Selected = A/B/C/D
    #
    # Since the original model gives probabilities for five classes,
    # the selected-event score is defined as:
    #
    #   P(Selected) = 1 - P(NoSel)
    # ============================================================
    score_selected_test = 1.0 - proba_test[:, 0]
    score_selected_train = 1.0 - proba_train[:, 0]  

    # Binary labels:
    #   0 -> NoSel
    #   1 -> A/B/C/D
    y_test_bin = (y_test != 0).astype(int)
    y_train_bin = (y_train != 0).astype(int)
    
    # Build a two-column probability array:
    #   column 0 -> P(NoSel)
    #   column 1 -> P(Selected)
    proba_bin_like_test = np.column_stack([proba_test[:,0], score_selected_test])
    proba_bin_like_train = np.column_stack([proba_train[:,0], score_selected_train])
        
    plot_NoSel_diagnostics(
        proba_test=proba_bin_like_test,
        y_test_bin=y_test_bin,
        proba_train=proba_bin_like_train,
        y_train_bin=y_train_bin,
        save_path=save_path_advanced_BDT1_diagnostics,
    )
        
    # ============================================================
    # ABCD classes diagnostics
    # ============================================================
    #
    # For ABCD diagnostics, only events that are not NoSel are kept.
    # The probabilities of classes A/B/C/D are then renormalized so that
    # they sum to one within the selected-event subspace.
    # ============================================================      
    def renormalize_rows(p):
        """
        Normalize each row of a probability array.

        Rows with a zero sum are protected by replacing the sum with 1.
        This avoids divisions by zero.
        """
        s = p.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        return p / s

    # Keep events whose true label is A/B/C/D and whose predicted ABCD
    # probability sum is not numerically zero.
    mask_test = (y_test != 0) & (proba_test[:, 1:].sum(axis=1) > 1e-6)
    mask_train = (y_train != 0) & (proba_train[:, 1:].sum(axis=1) > 1e-6)

    # True labels restricted to selected events.
    y_test_sel_single = y_test[mask_test]
    y_train_sel_single = y_train[mask_train]

    # Predicted probabilities restricted to A/B/C/D and renormalized.
    proba_test_sel_single = renormalize_rows(proba_test[mask_test][:, 1:])
    proba_train_sel_single = renormalize_rows(proba_train[mask_train][:, 1:])

    # Debug prints to check class composition and probability normalization.
    print("ABCD train labels:", np.unique(y_train_sel_single, return_counts=True))
    print("ABCD test labels:", np.unique(y_test_sel_single, return_counts=True))

    print("ABCD train proba sums:", proba_train_sel_single.sum(axis=1).min(), proba_train_sel_single.sum(axis=1).max())
    print("ABCD test proba sums:", proba_test_sel_single.sum(axis=1).min(), proba_test_sel_single.sum(axis=1).max())

    classes = np.array([1, 2, 3, 4])

    print("ABCD train argmax counts:", np.unique(classes[np.argmax(proba_train_sel_single, axis=1)], return_counts=True))
    print("ABCD test argmax counts:", np.unique(classes[np.argmax(proba_test_sel_single, axis=1)], return_counts=True))
        
    plot_abcd_diagnostics(
        proba_test=proba_test_sel_single,
        y_test=y_test_sel_single,
        proba_train=proba_train_sel_single,
        y_train=y_train_sel_single,
        classes=(1, 2, 3, 4),
        class_names=("A", "B", "C", "D"),
        save_path=save_path_advanced_BDT2_diagnostics,
    )

def plot_NoSel_diagnostics(
    proba_test,
    y_test_bin,
    proba_train=None,
    y_train_bin=None,
    save_path=None,
    bins=40,
    n_calib_bins=40,
):
    """
    Plot diagnostics for the binary NoSel vs Selected classification.

    The input probability arrays are expected to contain:

        column 0 -> P(NoSel)
        column 1 -> P(Selected)

    The function produces three panels:

        1. Score distribution,
        2. ROC curve,
        3. Calibration curve.
    """

    # Score used for the binary selected-event classifier.
    score_test = proba_test[:, 1]
    score_train = proba_train[:, 1] if proba_train is not None else None

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ============================================================
    # Score distribution
    # ============================================================
    ax = axes[0]
    
    # Test masks.
    mask_sel = (y_test_bin == 1)
    mask_nosel = (y_test_bin == 0)
    
    # Test score distributions.
    ax.hist(score_test[mask_nosel], bins=bins, density=True,
            histtype="stepfilled", alpha=0.5,
            label="NoSel (test)")
    
    ax.hist(score_test[mask_sel], bins=bins, density=True,
            histtype="stepfilled", alpha=0.5,
            label="Sel (test)")
    
    # Train score distributions, if provided.
    if score_train is not None:
        mask_sel_tr = (y_train_bin == 1)
        mask_nosel_tr = (y_train_bin == 0)
    
        ax.hist(score_train[mask_nosel_tr], bins=bins, density=True,
                histtype="step", linewidth=2,
                linestyle="--", hatch="///",
                label="NoSel (train)", color="gray")
    
        ax.hist(score_train[mask_sel_tr], bins=bins, density=True,
                histtype="step", linewidth=2,
                linestyle="--", hatch="\\\\\\",
                label="Sel (train)", color="black")
    
    ax.set_xlabel("BDT score = P(Selected)")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution")
    ax.legend()

    # ============================================================
    # ROC curve
    # ============================================================
    ax = axes[1]

    # Test ROC.
    fpr, tpr, _ = roc_curve(y_test_bin, score_test)
    auc_test = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f"Test (AUC={auc_test:.3f})")

    # Train ROC, if provided.
    if score_train is not None:
        fpr_tr, tpr_tr, _ = roc_curve(y_train_bin, score_train)
        auc_train = auc(fpr_tr, tpr_tr)
        ax.plot(fpr_tr, tpr_tr, "--", label=f"Train (AUC={auc_train:.3f})")

    # Random classifier reference line.
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    # ============================================================
    # Calibration curve
    # ============================================================
    ax = axes[2]

    plot_calibration_curve(
        ax=ax,
        y_test_bin=y_test_bin,
        score_test=score_test,
        y_train_bin=y_train_bin,
        score_train=score_train,
        n_bins=n_calib_bins,
        min_count=5
    )

    fig.suptitle("NoSel Diagnostics", fontsize=14)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path.with_name(f"NoSel_{save_path.stem}_{save_path.suffix}"), dpi=200, bbox_inches="tight")

    plt.show()

def plot_abcd_diagnostics(
    proba_test,
    y_test,
    proba_train=None,
    y_train=None,
    classes=(1, 2, 3, 4),
    class_names=("A", "B", "C", "D"),
    save_path=None,
    bins=40,
    n_calib_bins=40,
):
    """
    Plot multiclass diagnostics for the ABCD classifier.

    The figure contains two rows:

        row 0 -> train diagnostics,
        row 1 -> test diagnostics.

    Each row contains three panels:

        1. Score distribution,
        2. one-vs-rest ROC curves,
        3. calibration curves.

    Parameters
    ----------
    proba_test : array-like
        Test probabilities restricted to the ABCD classes.

    y_test : array-like
        True test labels. Labels are expected to be 1, 2, 3, 4.

    proba_train, y_train : optional
        Train probabilities and labels.

    classes : tuple
        Class IDs used for the ABCD classes.

    class_names : tuple
        Readable class names.

    save_path : Path, optional
        Path used to save the diagnostic figure.
    """

    classes = np.array(classes)
    class_names = list(class_names)

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))

    # ============================================================
    # Train diagnostics, first row
    # ============================================================
    if proba_train is not None and y_train is not None:
        plot_multiclass_score_distribution(
            ax=axes[0, 0],
            y_true=y_train,
            proba=proba_train,
            classes=classes,
            class_names=class_names,
            bins=bins
        )

        aucs_train = plot_multiclass_roc(
            ax=axes[0, 1],
            y_true=y_train,
            proba=proba_train,
            classes=classes,
            class_names=class_names
        )

        plot_multiclass_calibration(
            ax=axes[0, 2],
            y_true=y_train,
            proba=proba_train,
            classes=classes,
            class_names=class_names,
            n_bins=n_calib_bins
        )
        
        # Display AUC values directly in the subplot title.
        auc_txt_train = " | ".join([f"{k}:{v:.3f}" for k, v in aucs_train.items()])
        axes[0, 0].set_title("Train - Score Distribution")
        axes[0, 1].set_title(f"Train - ROC Curves ({auc_txt_train})")
        axes[0, 2].set_title("Train - Calibration Curves")

    # ============================================================
    # Test diagnostics, second row
    # ============================================================
    plot_multiclass_score_distribution(
        ax=axes[1, 0],
        y_true=y_test,
        proba=proba_test,
        classes=classes,
        class_names=class_names,
        bins=bins
    )

    aucs_test = plot_multiclass_roc(
        ax=axes[1, 1],
        y_true=y_test,
        proba=proba_test,
        classes=classes,
        class_names=class_names
    )

    plot_multiclass_calibration(
        ax=axes[1, 2],
        y_true=y_test,
        proba=proba_test,
        classes=classes,
        class_names=class_names,
        n_bins=n_calib_bins
    )

    auc_txt_test = " | ".join([f"{k}:{v:.3f}" for k, v in aucs_test.items()])
    axes[1, 0].set_title("Test - Score Distribution")
    axes[1, 1].set_title(f"Test - ROC Curves ({auc_txt_test})")
    axes[1, 2].set_title("Test - Calibration Curves")

    # ============================================================
    # Global layout and saving
    # ============================================================
    fig.suptitle("ABCD Diagnostics", fontsize=14)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path.with_name(f"ABCD_{save_path.stem}{save_path.suffix}"), dpi=200, bbox_inches="tight")

    plt.show()

def plot_calibration_curve(
    ax,
    y_test_bin,
    score_test,
    y_train_bin=None,
    score_train=None,
    n_bins=40,
    min_count=5
):
    """
    Plot a binary calibration curve.

    Calibration checks whether the predicted probability corresponds to
    the observed fraction of positive events.

    Example:
        If events with score around 0.8 are truly positive 80% of the time,
        then the classifier is well calibrated around that score.

    Binning strategy is handled by binned_calibration().
    Marker size and marker color both encode the number of events per bin.
    """

    # Perfect-calibration reference.
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")

    all_counts = []

    # Test calibration points.
    mean_test, frac_test, counts_test = binned_calibration(
        y_test_bin,
        score_test,
        n_bins=n_bins
    )
    all_counts.append(counts_test)

    # Train calibration points, if available.
    if y_train_bin is not None and score_train is not None:
        mean_train, frac_train, counts_train = binned_calibration(
            y_train_bin,
            score_train,
            n_bins=n_bins
        )
        all_counts.append(counts_train)
    else:
        mean_train = frac_train = counts_train = None

    # Collect bin counts to define a shared logarithmic color scale.
    all_counts = np.concatenate([c for c in all_counts if len(c) > 0])

    if len(all_counts) == 0:
        ax.set_title("Calibration Curve")
        return

    positive_counts = all_counts[all_counts > 0]

    norm = LogNorm(
        vmin=max(1, positive_counts.min()),
        vmax=positive_counts.max()
    )

    # ============================================================
    # Test calibration
    # ============================================================
    high_test = counts_test >= min_count
    low_test = counts_test < min_count

    # Draw the calibration line using only sufficiently populated bins.
    ax.plot(
        mean_test[high_test],
        frac_test[high_test],
        "-",
        linewidth=1.5,
        alpha=0.8,
        label="Test"
    )

    # Scatter points are colored and sized by the number of events per bin.
    sc = ax.scatter(
        mean_test[high_test],
        frac_test[high_test],
        c=counts_test[high_test],
        s=marker_sizes(counts_test[high_test]),
        cmap="viridis",
        norm=norm,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
        marker="o",
    )

    # Low-stat bins are displayed separately as grey crosses.
    if np.any(low_test):
        ax.scatter(
            mean_test[low_test],
            frac_test[low_test],
            s=25,
            marker="x",
            color="gray",
            alpha=0.35,
            label=f"Test low stat < {min_count}"
        )

    # ============================================================
    # Train calibration
    # ============================================================
    if mean_train is not None:
        high_train = counts_train >= min_count
        low_train = counts_train < min_count

        ax.plot(
            mean_train[high_train],
            frac_train[high_train],
            "--",
            linewidth=1.5,
            alpha=0.8,
            label="Train"
        )

        ax.scatter(
            mean_train[high_train],
            frac_train[high_train],
            c=counts_train[high_train],
            s=marker_sizes(counts_train[high_train]),
            cmap="viridis",
            norm=norm,
            alpha=0.65,
            edgecolors="black",
            linewidths=0.4,
            marker="s",
        )

        if np.any(low_train):
            ax.scatter(
                mean_train[low_train],
                frac_train[low_train],
                s=25,
                marker="x",
                color="lightgray",
                alpha=0.35,
                label=f"Train low stat < {min_count}"
            )

    plt.colorbar(sc, ax=ax, label="Events per bin")

    ax.set_xlabel("BDT score = P(Selected)")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle=":")
    ax.legend(fontsize=8)

def binned_calibration(y_true_bin, score, n_bins=20, strategy="quantile"):
    """
    Compute binned calibration points.

    For each score bin, the function computes:

        mean_pred:
            Mean predicted score in the bin.

        frac_pos:
            Fraction of true positive events in the bin.

        counts:
            Number of events in the bin.

    Parameters
    ----------
    y_true_bin : array-like
        Binary truth labels.

    score : array-like
        Predicted probability or score.

    n_bins : int
        Number of bins.

    strategy : {"quantile", "uniform"}
        - "quantile": bins contain approximately similar numbers of events,
          when possible.
        - "uniform": bins have equal width in score space.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        mean_pred, frac_pos, counts.
    """

    y_true_bin = np.asarray(y_true_bin)
    score = np.asarray(score)

    # Build bin edges.
    if strategy == "quantile":
        edges = np.quantile(score, np.linspace(0, 1, n_bins + 1))
        edges = np.unique(edges)
    elif strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        raise ValueError("strategy must be 'quantile' or 'uniform'")

    mean_pred = []
    frac_pos = []
    counts = []

    # Loop over bins and compute calibration quantities.
    for i in range(len(edges) - 1):
        low, high = edges[i], edges[i + 1]

        # Include the right edge only for the last bin.
        if i == len(edges) - 2:
            mask = (score >= low) & (score <= high)
        else:
            mask = (score >= low) & (score < high)

        n = np.sum(mask)

        # Skip empty bins.
        if n == 0:
            continue

        mean_pred.append(np.mean(score[mask]))
        frac_pos.append(np.mean(y_true_bin[mask]))
        counts.append(n)

    return np.array(mean_pred), np.array(frac_pos), np.array(counts)

def plot_multiclass_score_distribution(ax, y_true, proba, classes, class_names, bins=50):
    """
    Plot the predicted probability distribution for each true class.

    For each true class, the plotted quantity is the probability assigned
    to that same class.

    Example:
        For true class A, plot P(A).
        For true class B, plot P(B).
        etc.

    This helps diagnose whether the classifier assigns high probability
    to the correct ABCD region.
    """

    for idx, cls in enumerate(classes):
        mask = (y_true == cls)
        if np.any(mask):
            ax.hist(
                proba[mask, idx],
                bins=bins,
                density=True,
                alpha=0.35,
                histtype="stepfilled",
                label=class_names[idx]
            )

    ax.set_xlabel("Predicted probability of the true class")
    ax.set_ylabel("Density")
    ax.set_title("Score Distribution")
    ax.legend()


def plot_multiclass_roc(ax, y_true, proba, classes, class_names):
    """
    Plot one-vs-rest ROC curves for a multiclass classifier.

    Each ABCD class is treated as a binary problem:

        current class vs all other classes.

    Returns
    -------
    dict
        Dictionary mapping each class name to its AUC value.
    """

    # Convert class labels into one-hot binary labels.
    y_bin = label_binarize(y_true, classes=classes)
    aucs = {}

    for idx, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, idx], proba[:, idx])
        roc_auc = auc(fpr, tpr)
        aucs[class_names[idx]] = roc_auc
        ax.plot(fpr, tpr, label=f"{class_names[idx]} (AUC={roc_auc:.3f})")

    # Random-classifier reference.
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (one-vs-rest)")
    ax.legend(fontsize=8)

    return aucs

def plot_multiclass_calibration(
    ax,
    y_true,
    proba,
    classes,
    class_names,
    n_bins=40,
    title=None,
    min_count=5
):  
    """
    Plot one calibration curve per class for a multiclass classifier.

    The multiclass problem is converted into several one-vs-rest calibration
    problems. For each class:

        y = 1 if the event belongs to this class,
        y = 0 otherwise.

    The x-axis is the predicted probability for that class.
    The y-axis is the observed fraction of events truly belonging to that class.
    """

    # One-hot encoding of the true labels.
    y_bin = label_binarize(y_true, classes=classes)

    # Perfect-calibration reference.
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")

    all_counts = []

    binned_data = []

    # Compute binned calibration points for each class.
    for idx, cls in enumerate(classes):
        mean_pred, frac_pos, counts = binned_calibration(
            y_bin[:, idx],
            proba[:, idx],
            n_bins=n_bins
        )

        binned_data.append((idx, mean_pred, frac_pos, counts))

        if len(counts) > 0:
            all_counts.append(counts)

    if len(all_counts) == 0:
        ax.set_title("Calibration")
        return

    all_counts = np.concatenate(all_counts)

    positive_counts = all_counts[all_counts > 0]

    # Shared logarithmic normalization for the number of events per bin.
    norm = LogNorm(
        vmin=max(1, positive_counts.min()),
        vmax=positive_counts.max()
    )

    sc = None

    for idx, mean_pred, frac_pos, counts in binned_data:
        if len(counts) == 0:
            continue

        high = counts >= min_count
        low = counts < min_count

        # High-stat bins are connected with a line and shown as colored markers.
        if np.any(high):
            ax.plot(
                mean_pred[high],
                frac_pos[high],
                linewidth=1.3,
                alpha=0.8,
                label=class_names[idx]
            )

            sc = ax.scatter(
                mean_pred[high],
                frac_pos[high],
                c=counts[high],
                s=marker_sizes(counts[high]),
                cmap="viridis",
                norm=norm,
                alpha=0.85,
                edgecolors="black",
                linewidths=0.35,
            )

        # Low-stat bins are shown as grey crosses.
        if np.any(low):
            ax.scatter(
                mean_pred[low],
                frac_pos[low],
                s=22,
                marker="x",
                color="gray",
                alpha=0.25,
                label=f"low stat < {min_count}" if idx == 0 else None,
            )

    if sc is not None:
        plt.colorbar(sc, ax=ax, label="Events per bin")

    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    if title is None:
        title = "Calibration Curve"

    ax.set_title(title)
    ax.grid(True, linestyle=":")
    ax.legend(fontsize=7, ncol=2)

def plot_relative_error_by_mass(
    df_res,
    regions=("A1", "B1", "C1", "D1", "A2", "B2", "C2", "D2"),
    pred_col="signal_dict_bdt_nominal",
    true_col="signal_dict_real_nominal",
    save_dir=None,
):
    """
    Plot relative and absolute yield errors for each ABCD region.

    For each row in df_res, this function compares:

        predicted yield:
            usually the BDT/SuMo yield,

        true yield:
            usually the REAL/nominal yield.

    The plot contains:

        - bars:
            relative error in percent,

        - line:
            absolute error.

    This diagnostic is useful to identify which ABCD regions drive the
    discrepancy between the surrogate model and the nominal analysis.
    """

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    # Loop over each mass/lifetime point.
    for _, row in df_res.iterrows():

        mass = row["mass"]
        ctau = row["ctau"]

        pred_dict = row[pred_col]
        true_dict = row[true_col]

        # Convert region dictionaries into aligned arrays.
        pred = np.array([pred_dict.get(r, 0.0) for r in regions], float)
        true = np.array([true_dict.get(r, 0.0) for r in regions], float)

        # Relative error:
        #
        #   100 * (prediction - truth) / truth
        #
        # If the true yield is zero, the relative error is kept at zero
        # to avoid divisions by zero.
        rel_err = np.zeros_like(pred)

        mask = true != 0
        rel_err[mask] = 100.0 * (pred[mask] - true[mask]) / true[mask]

        # Absolute error
        abs_err = pred - true

        x = np.arange(len(regions))

        fig, ax1 = plt.subplots(figsize=(10, 5))

        # Relative error shown as bars.
        bars = ax1.bar(
            x,
            rel_err,
            alpha=0.7,
            label="Relative error [%]"
        )

        ax1.axhline(0, color="black", linestyle="--")

        ax1.set_xticks(x)
        ax1.set_xticklabels(regions)

        ax1.set_ylabel("Relative error [%]")

        # Absolute error shown on a second y-axis.
        ax2 = ax1.twinx()

        ax2.plot(
            x,
            abs_err,
            marker="o",
            linewidth=2,
            label="Absolute error"
        )

        ax2.set_ylabel("Absolute error")

        # Print relative-error values directly above/below bars.
        for i, v in enumerate(rel_err):
            if np.isfinite(v):
                ax1.text(
                    i,
                    v,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=8
                )

        plt.title(f"m={mass}, ctau={ctau:.5g}")

        fig.tight_layout()

        if save_dir is not None:
            mass_str = str(mass).replace(".", "p")
            ctau_str = f"{ctau:.5g}".replace(".", "p")

            plt.savefig(
                f"{save_dir}/rel_abs_error_m{mass_str}_ctau{ctau_str}.png",
                dpi=200
            )

        plt.show()
        plt.close()

def marker_sizes(counts, min_size=10, max_size=500):
    """
    Convert bin counts into marker sizes.

    The scaling is logarithmic in the number of events. This avoids very
    populated bins dominating the plot too strongly while still making
    high-stat and low-stat bins visually distinguishable.

    Parameters
    ----------
    counts : array-like
        Number of events per bin.

    min_size : float
        Minimum marker size.

    max_size : float
        Maximum marker size.

    Returns
    -------
    numpy.ndarray
        Marker sizes suitable for matplotlib scatter plots.
    """

    counts = np.asarray(counts, dtype=float)

    if len(counts) == 0:
        return counts

    # If all bins have the same count, assign the same intermediate size.
    if counts.max() == counts.min():
        return np.full_like(counts, 0.5 * (min_size + max_size))

    # Logarithmic min-max scaling.
    scaled = (np.log1p(counts) - np.log1p(counts.min())) / (
        np.log1p(counts.max()) - np.log1p(counts.min())
    )

    return min_size + scaled * (max_size - min_size)