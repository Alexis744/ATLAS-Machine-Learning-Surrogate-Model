from __future__ import annotations

"""
Benchmark-key parsing, filtering and plotting-normalisation utilities.

This module centralises several small but important helpers used throughout the
SuMo plotting workflow:

- filtering benchmark dictionaries by configured mass keys;
- filtering HChiChi points by decay channel;
- converting heterogeneous mass labels into one numerical representation;
- comparing equivalent mass-point representations;
- generating concise legend labels;
- retrieving strict mass-dependent plotting styles;
- applying benchmark-specific HEPData normalisation factors.

Why mass normalisation is needed
--------------------------------
The same physical mass point may appear in several formats depending on its
source:

- a scalar float, such as ``40.0``;
- a tuple, such as ``(125.0, 5.0)``;
- a list, such as ``[125, 5]``;
- a HEPData label, such as ``"mA = 10"``;
- a sample name, such as ``"H125_S5_ctau100"``;
- a filename token, such as ``"mH125_mS35"``;
- a formatted pair, such as ``"[125, 5]"`` or ``"125, 5"``.

``parse_point`` converts these formats into either:

- one float for ZALP and HChiChi;
- one two-float tuple for ZH, HSS and HZZd.

The resulting representation is used consistently by ``same_point``,
``clean_label`` and ``get_required_style``.

HChiChi channel handling
------------------------
HChiChi samples may use several filename aliases for the same physical decay
channel. ``CHANNEL_ALIASES`` and ``filter_chichi_dict_by_channel`` provide one
central mapping so that plotting code does not need to repeat filename logic.

Normalisation factors
---------------------
ZALP HEPData curves require a mass-dependent multiplicative conversion before
comparison with SuMo outputs. HZZd and the other supported benchmarks
currently use a factor of one.
"""

import re
from collections.abc import Mapping

import numpy as np

# =============================================================================
# HChiChi channel aliases
# =============================================================================

# Filename tokens accepted for each physical HChiChi decay channel.
#
# These aliases reflect naming conventions encountered in ntuple, standalone
# and intermediate result filenames.
CHANNEL_ALIASES = {
    "tautaunu": [
        "tautaunu",
        "ttnu",
        "tautau",
        "tau",
    ],
    "bb": [
        "bb",
        "bbnu",
    ],
    "cbs": [
        "cbs",
    ],
}

# =============================================================================
# Dictionary and channel filtering
# =============================================================================

def filter_dict(
    data: Mapping,
    allowed_keys,
) -> dict:
    """
    Return only dictionary entries whose keys belong to ``allowed_keys``.

    This helper separates a complete benchmark dictionary into the subset
    required by one configured HEPData panel.

    Parameters
    ----------
    data:
        Input mapping, generally from mass keys to limit-point collections.

    allowed_keys:
        Iterable or set containing the keys retained in the output.

    Returns
    -------
    dict
        New dictionary containing only entries whose key is present in
        ``allowed_keys``.

    Notes
    -----
    Values are not copied deeply. The returned dictionary references the same
    objects as the input mapping.
    """

    return {
        key: value
        for key, value in data.items()
        if key in allowed_keys
    }

def filter_chichi_dict_by_channel(
    data: Mapping,
    channel_key: str,
) -> dict:
    """
    Filter HChiChi limit points by decay-channel filename aliases.

    Point records may use either of the formats supported by the plotting
    pipeline:

    Tuple/list representation
        The source filename is expected at index 2.

    Dictionary representation
        The source filename is expected under the ``"file"`` key.

    A point is retained when any alias associated with ``channel_key`` occurs
    in its source filename.

    Parameters
    ----------
    data:
        Mapping from mass keys to sequences of point records.

    channel_key:
        Canonical HChiChi channel name. Supported values are the keys of
        ``CHANNEL_ALIASES``: ``"tautaunu"``, ``"bb"`` and ``"cbs"``.

    Returns
    -------
    dict
        Dictionary containing only masses with at least one point belonging to
        the requested channel.

    Raises
    ------
    KeyError
        If ``channel_key`` is not defined in ``CHANNEL_ALIASES``.

    TypeError
        If a point uses neither the tuple/list nor dictionary representation.
    """

    aliases = CHANNEL_ALIASES[channel_key]
    out = {}

    for mass, pts in data.items():
        kept = []

        for p in pts:

            # Historical tuple/list format:
            # (ctau, limit, filename, ...)
            if isinstance(p, (tuple, list)) and len(p) >= 3:
                file_name = str(p[2])

            # Current dictionary format:
            # {"ctau": ..., "observed": ..., "file": ...}
            elif isinstance(p, dict):
                file_name = str(p.get("file", ""))
            else:
                raise TypeError(f"Unsupported point format: {p}")

            if any(alias in file_name for alias in aliases):
                kept.append(p)

        # Do not keep empty mass entries in the filtered dictionary.
        if kept:
            out[mass] = kept

    return out

# =============================================================================
# Unified mass-point parsing
# =============================================================================

def parse_point(
    label,
    sel: str,
):
    """
    Convert a benchmark mass label into a canonical numerical representation.

    Return format by benchmark
    --------------------------
    ZALP
        One float representing the ALP mass.

    HChiChi
        One float representing the chi mass. If the input is a tuple such as
        ``(mass, channel)``, only the mass component is returned.

    ZH, HSS and HZZd
        A tuple ``(mass_1, mass_2)``.

    Supported label formats include:

    - numerical scalar values;
    - two-element tuples or lists;
    - ``mA = 10``;
    - ``ma10`` or ``ma0p1``;
    - ``10 GeV``;
    - ``H125_S5_ctau100``;
    - ``mH125_mS35``;
    - ``[125, 5]``;
    - ``125, 5``.

    Parameters
    ----------
    label:
        Mass point in numerical, tuple/list or string form.

    sel:
        Benchmark or selection name controlling the expected representation.

    Returns
    -------
    float, tuple[float, float], or None
        Canonical numerical point, or ``None`` when parsing fails.
    """

    # Scalar numerical inputs already use the correct representation for ZALP
    if isinstance(label, (int, float, np.integer, np.floating)):
        return float(label)

    # Lists and tuples are used directly by others
    if isinstance(label, (tuple, list)):

        # HChiChi standalone keys commonly use:
        # (m_chi, decay_channel)
        if "HChiChi" in sel:
            return float(label[0])

        # Two-mass benchmarks use a numerical pair.
        if len(label) == 2:
            return (float(label[0]), float(label[1]))

    # Replace the common filename decimal token:
    # "0p1" -> "0.1".
    s = str(label).replace("p", ".")

    # Positive mass values used by the supported benchmark labels.
    number = r"([0-9]+(?:\.[0-9]+)?)"

    # ------------------------------------------------------------------
    # ZALP scalar mass parsing
    # ------------------------------------------------------------------
    if "ZALP" in sel:

        # HEPData-style label:
        # mA = 10
        match = re.search(rf"mA\s*=?\s*{number}", s, re.IGNORECASE)
        if match:
            return float(match.group(1))

        # Sample-style labels:
        # ma10, ma0.1, ma = 40
        match = re.search(rf"ma\s*=?\s*{number}", s, re.IGNORECASE)
        if match:
            return float(match.group(1))

        # Raw scalar string:
        # "10"
        match = re.fullmatch(rf"\s*{number}\s*", s)
        if match:
            return float(match.group(1))

    # ------------------------------------------------------------------
    # HChiChi scalar mass parsing
    # ------------------------------------------------------------------
    if "HChiChi" in sel:

        # Legend-style label:
        # 50 GeV
        match = re.search(rf"{number}\s*GeV", s, re.IGNORECASE)
        if match:
            return float(match.group(1))

        # Raw scalar string.
        match = re.fullmatch(rf"\s*{number}\s*", s)
        if match:
            return float(match.group(1))

    # ------------------------------------------------------------------
    # Two-mass benchmark parsing
    # ------------------------------------------------------------------
    if "ZH" in sel or "HSS" in sel or "HZZd" in sel:
        
        # Sample identifier:
        # H125_S5_ctau100
        match = re.search(rf"H{number}_S{number}", s, re.IGNORECASE)
        if match:
            return (float(match.group(1)), float(match.group(2)))

        # Filename identifier:
        # mH125_mS35
        match = re.search(rf"mH{number}_mS{number}", s, re.IGNORECASE)
        if match:
            return (float(match.group(1)), float(match.group(2)))

        # Bracketed HEPData-style pair:
        # [125, 5]
        match = re.search(rf"\[\s*{number}\s*,\s*{number}\s*\]", s)
        if match:
            return (float(match.group(1)), float(match.group(2)))

        # Plain pair:
        # 125, 5
        match = re.fullmatch(rf"\s*{number}\s*,\s*{number}\s*", s)
        if match:
            return (float(match.group(1)), float(match.group(2)))

    return None


def same_point(
    a,
    b,
    sel: str,
) -> bool:
    """
    Test whether two labels represent the same physical mass point.

    Both inputs are first converted with ``parse_point``. Numerical comparison
    uses ``numpy.isclose`` so equivalent integer/float forms and harmless
    floating-point differences are accepted.

    Parameters
    ----------
    a, b:
        Mass points in any representation supported by ``parse_point``.

    sel:
        Benchmark name controlling the parsing rules.

    Returns
    -------
    bool
        True when both inputs resolve to the same scalar or mass pair.
    """

    a = parse_point(a, sel)
    b = parse_point(b, sel)

    if a is None or b is None:
        return False

    # Two-mass benchmarks must agree in both coordinates.
    if isinstance(a, tuple) and isinstance(b, tuple):
        return np.isclose(a[0], b[0]) and np.isclose(a[1], b[1])


    # Scalar benchmarks must both resolve to scalar values.
    if not isinstance(a, tuple) and not isinstance(b, tuple):
        return np.isclose(a, b)

    # A scalar point and a tuple cannot represent the same benchmark point.
    return False


def clean_label(
    label,
    sel: str,
) -> str:
    """
    Convert a mass label into a concise human-readable legend label.

    Parameters
    ----------
    label:
        Mass point in any representation accepted by ``parse_point``.

    sel:
        Benchmark name controlling the output format.

    Returns
    -------
    str
        Clean legend label.

    Examples
    --------
    ``clean_label("ma0p1", "ZALP")`` returns ``"0.1"``.

    ``clean_label("H125_S5_ctau100", "ZH")`` returns ``"125, 5"``.

    ``clean_label("50 GeV", "HChiChi")`` returns ``"50 GeV"``.
    """

    point = parse_point(
        label,
        sel,
    )

    # Preserve the original value when parsing is impossible.
    if point is None:
        return str(label)

    if isinstance(point, tuple):
        mass_1, mass_2 = point

        return (
            f"{mass_1:g}, "
            f"{mass_2:g}"
        )

    if "HChiChi" in sel:
        return f"{point:g} GeV"

    return f"{point:g}"


# =============================================================================
# Strict plotting-style lookup
# =============================================================================

def get_required_style(
    Styles: Mapping,
    mass_key,
    sel: str,
) -> dict:
    """
    Return the plotting style associated with a physical mass point.

    Style resolution follows two steps:

    1. attempt an exact dictionary lookup;
    2. compare every configured key numerically through ``same_point``.

    The returned dictionary is copied so callers may safely override color,
    line style or marker without mutating ``PLOT_CONFIG``.

    Parameters
    ----------
    Styles:
        Mapping from mass keys to Matplotlib style dictionaries.

    mass_key:
        Requested point in any representation accepted by ``parse_point``.

    sel:
        Benchmark name controlling point normalisation.

    Returns
    -------
    dict
        Copy of the configured plotting style.

    Raises
    ------
    KeyError
        If no configured key represents the requested mass point.
    """

    # Fast path for an exact key match.
    if mass_key in Styles:
        return Styles[mass_key].copy()

    parsed_point = parse_point(
        mass_key,
        sel,
    )

    # Fall back to numerical comparison of normalised keys.
    for configured_key, style in Styles.items():
        if same_point(
            configured_key,
            parsed_point,
            sel,
        ):
            return style.copy()

    raise KeyError(
        f"Style not found for sel={sel}, "
        f"mass_key={mass_key}. "
        f"Parsed point={parsed_point}. "
        f"Available keys={list(Styles.keys())}"
    )

# =============================================================================
# Benchmark-specific HEPData normalisation factors
# =============================================================================

def get_zalp_factor(
    mass_key,
) -> float:
    """
    Return the mass-dependent ZALP HEPData normalisation factor.

    Before comparison with SuMo limits, the ZALP HEPData curves are divided by
    the factor associated with the ALP mass.

    ``numpy.isclose`` is used so integer and float representations of the same
    mass resolve to the same factor.

    Parameters
    ----------
    mass_key:
        Scalar ZALP mass.

    Returns
    -------
    float
        Conversion factor applied to the HEPData limit values.

    Raises
    ------
    ValueError
        If the mass is absent from the supported factor table.
    """

    factors = {
        0.1: 3.12222 / 2,
        1.0: 3.1158 / 2,
        10.0: 2.8713 / 2,
        40.0: 2.003 / 2,
    }

    mass = float(mass_key)

    for reference_mass, factor in factors.items():
        if np.isclose(
            mass,
            reference_mass,
        ):
            return factor

    raise ValueError(
        "Unknown ZALP mass for plotting factor: "
        f"{mass_key}"
    )


def get_hzzd_factor(
    mass_key,
) -> float:
    """
    Return the HZZd HEPData normalisation factor.

    The current HZZd workflow does not require a mass-dependent correction, so
    every supported point returns one.

    Explicit comparisons with selected reference points are retained to make
    the intended extension point visible if mass-dependent factors are added
    later.

    Parameters
    ----------
    mass_key:
        HZZd point in any representation supported by ``parse_point``.

    Returns
    -------
    float
        Current conversion factor, always equal to one.
    """

    if same_point(
        mass_key,
        (125, 5),
        "HZZd",
    ):
        return 1.0

    if same_point(
        mass_key,
        (400, 200),
        "HZZd",
    ):
        return 1.0

    return 1.0


def get_plot_factor(
    sel: str,
    mass_key,
) -> float:
    """
    Return the HEPData normalisation factor for a benchmark mass point.

    Parameters
    ----------
    sel:
        Benchmark or selection name.

    mass_key:
        Physical mass point.

    Returns
    -------
    float
        Factor by which HEPData limit values are divided before plotting.

    Notes
    -----
    Current behaviour:

    - ZALP: use the mass-dependent ZALP table;
    - HZZd: use the HZZd helper, currently equal to one;
    - ZH, HSS and HChiChi: use one.
    """

    if "ZALP" in sel:
        return get_zalp_factor(
            mass_key
        )

    if "HZZd" in sel:
        return get_hzzd_factor(
            mass_key
        )

    return 1.0