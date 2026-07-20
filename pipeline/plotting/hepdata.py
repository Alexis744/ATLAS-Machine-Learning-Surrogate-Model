from __future__ import annotations

"""
HEPData CSV parsing and validation helpers.

This module converts the custom HEPData CSV exports used by the SuMo plotting
pipeline into standard pandas DataFrames.

Two complementary parsing strategies are provided:

``read_data_blocks``
    Reads every observed-limit block from a CSV file. This is useful when one
    HEPData file contains several mass curves.

``read_hepdata_expected_observed_with_bands``
    Reads one expected-limit block and one observed-limit block, merges them by
    lifetime and reconstructs the one- and two-sigma bands around the observed
    curve.

The output schema is checked by ``validate_hepdata_df`` before plotting.
"""

from pathlib import Path

import pandas as pd

def validate_hepdata_df(df, path):
    """
    Validate the standardised HEPData DataFrame schema.

    The plotting functions require a lifetime column, expected and observed
    limits, and the upper/lower boundaries of the one- and two-sigma bands.
    This helper fails early with a descriptive error when the parser output is
    incomplete.

    Parameters
    ----------
    df:
        Parsed HEPData DataFrame.

    path:
        Source CSV path, used only to provide context in error messages.

    Raises
    ------
    ValueError
        If one or more required columns are missing.
    """

    required_cols = {
        "ctau",
        "expected",
        "observed",
        "plus_1sigma",
        "minus_1sigma",
        "plus_2sigma",
        "minus_2sigma",
    }

    missing = required_cols - set(df.columns)

    if missing:
        raise ValueError(
            f"Invalid HEPData parsed dataframe for {path}. "
            f"Missing columns={missing}. "
            f"Available columns={list(df.columns)}"
        )

def read_data_blocks(path: Path):
    """
    Parse all observed-limit curve blocks from a HEPData CSV file.

    HEPData exports used in this analysis may contain several observed curves
    in one text file. A new curve block starts when a line:

    - begins with ``$c``;
    - contains the word ``Observed``.

    Every valid two-column numerical row following that header belongs to the
    current curve until the next observed header is reached.

    Empty rows, comments and malformed rows are ignored.

    Parameters
    ----------
    path:
        Path to the HEPData CSV file.

    Returns
    -------
    list[tuple[str, list[float], list[float]]]
        One tuple per observed curve:

        ``(label, x_values, y_values)``

        where ``x_values`` usually contains proper decay lengths and
        ``y_values`` contains observed limits.
    """

    # Read the file as plain text because the HEPData export is organised into
    # labelled blocks rather than one conventional rectangular CSV table.
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    # Store the starting line of every observed-limit block.
    header_idx = [i for i, l in enumerate(lines) if l.startswith("$c") and "Observed" in l]

    blocks = []
    for b, i in enumerate(header_idx):

        # The current block ends immediately before the next observed header.
        i1 = header_idx[b + 1] if b + 1 < len(header_idx) else len(lines)

        header = lines[i]
        
        # HEPData headers generally follow:
        #
        #     $c,...,"curve label"
        #
        # Keep the text after the first comma as the curve label.
        label = header.split(",", 1)[1].strip().strip('"') if "," in header else header

        xs, ys = [], []
        for l in lines[i + 1 : i1]:

            # Ignore blank lines and comment lines.
            if not l.strip() or l.lstrip().startswith("#"):
                continue
            parts = [p.strip() for p in l.split(",")]

            # Observed curves require at least x and y values.
            if len(parts) < 2:
                continue

            # Ignore incomplete points with a missing x or y coordinate.
            if parts[0] == "" or parts[1] == "":
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
            except ValueError:
                # Skip non-numerical rows without interrupting the full file.
                continue

            xs.append(x)
            ys.append(y)

        blocks.append((label, xs, ys))

    return blocks

def read_hepdata_expected_observed_with_bands(csv_path):
    """
    Parse expected and observed HEPData blocks and reconstruct sigma bands.

    The expected block is assumed to contain six columns:

    1. proper decay length;
    2. expected median limit;
    3. positive one-sigma variation;
    4. negative one-sigma variation;
    5. positive two-sigma variation;
    6. negative two-sigma variation.

    The observed block is assumed to contain two columns:

    1. proper decay length;
    2. observed limit.

    Both blocks are merged on ``ctau``. The expected relative variations are
    then rescaled around the observed curve, producing the absolute
    ``plus_1sigma``, ``minus_1sigma``, ``plus_2sigma`` and ``minus_2sigma``
    boundaries used by the plotting functions.

    Parameters
    ----------
    csv_path:
        Path to the HEPData CSV file.

    Returns
    -------
    pandas.DataFrame
        Standardised table containing:

        - ``ctau``;
        - ``expected``;
        - ``observed``;
        - raw expected sigma variations;
        - absolute one- and two-sigma band boundaries.

    Raises
    ------
    ValueError
        If the expected or observed block cannot be found.
    """

    lines = Path(csv_path).read_text(encoding="utf-8", errors="ignore").splitlines()

    expected_header_idx = None
    observed_header_idx = None

    # Locate the two block headers. The latest matching line is retained,
    # reproducing the behaviour of the original implementation.
    for i, line in enumerate(lines):
        if line.startswith("$c") and "Expected" in line:
            expected_header_idx = i
        if line.startswith("$c") and "Observed" in line:
            observed_header_idx = i

    if expected_header_idx is None or observed_header_idx is None:
        raise ValueError("Expected or Observed block not found in HEPData CSV.")

    # The expected block ends immediately before the observed header.
    expected_lines = lines[expected_header_idx:observed_header_idx]

    # The observed block runs from its header to the end of the file.
    observed_lines = lines[observed_header_idx:]

    expected_header = expected_lines[0].split(",")

    # ------------------------------------------------------------------
    # Parse expected values and sigma variations
    # ------------------------------------------------------------------
    expected_data = []

    for line in expected_lines[1:]:
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split(",")

        # Only complete six-column expected rows are accepted.
        if len(parts) != 6:
            continue

        expected_data.append([float(x) for x in parts])

    df_exp = pd.DataFrame(
        expected_data,
        columns=[
            "ctau",
            "expected",
            "sigma1_plus",
            "sigma1_minus",
            "sigma2_plus",
            "sigma2_minus",
        ],
    )

    # ------------------------------------------------------------------
    # Parse observed limits
    # ------------------------------------------------------------------
    observed_data = []

    for line in observed_lines[1:]:
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split(",")

        # Only complete two-column observed rows are accepted.
        if len(parts) != 2:
            continue
        observed_data.append([float(x) for x in parts])

    df_obs = pd.DataFrame(observed_data, columns=["ctau", "observed"])

    # Keep only lifetime points available in both expected and observed blocks.
    df = df_exp.merge(df_obs, on="ctau", how="inner")

    # ------------------------------------------------------------------
    # Reconstruct absolute uncertainty-band boundaries
    # ------------------------------------------------------------------
    #
    # The HEPData sigma columns describe variations around the expected median.
    # Their relative effect is transferred to the observed curve so that the
    # plotted bands remain centred consistently around the observed limit.
    df["plus_1sigma"] = df["observed"] * (df["expected"] + df["sigma1_plus"]) / df["expected"]
    df["minus_1sigma"] = df["observed"] * (df["expected"] + df["sigma1_minus"]) / df["expected"]

    df["plus_2sigma"] = df["observed"] * (df["expected"] + df["sigma2_plus"]) / df["expected"]
    df["minus_2sigma"] = df["observed"] * (df["expected"] + df["sigma2_minus"]) / df["expected"]

    return df