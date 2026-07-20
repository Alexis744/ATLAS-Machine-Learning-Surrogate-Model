from __future__ import annotations

"""
Detector-acceptance masks used by the MSVertex surrogate-model pipeline.

The standard ntuples store decay coordinates in millimetres, while standalone
samples store them in metres. The ``standalone`` flag therefore controls the
unit conversion applied to the detector boundaries.

For events containing two LLPs, the first LLP has priority. The second LLP is
used only when the first LLP does not pass either the barrel or endcap
acceptance. This guarantees that one event is assigned to at most one detector
section.
"""

import pandas as pd


def build_detector_masks_one_particle(
    df: pd.DataFrame,
    standalone: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """
    Build mutually exclusive barrel and endcap masks for events with two LLPs.

    The detector acceptance is evaluated first for LLP1. LLP2 is considered
    only when LLP1 fails both detector regions. This priority rule prevents a
    single event from being counted twice when both LLPs lie inside the
    detector acceptance.

    Detector definitions
    --------------------
    Barrel:
        ``|eta| < 0.7`` and ``3 m <= Lxy <= 8 m``.

    Endcap:
        ``1.3 <= |eta| <= 2.5``,
        ``5 m <= |Lz| <= 15 m`` and ``Lxy < 10 m``.

    Parameters
    ----------
    df:
        Event-level DataFrame containing ``llp1_eta``, ``llp1_Lxy``,
        ``llp1_Lz``, ``llp2_eta``, ``llp2_Lxy`` and ``llp2_Lz``.

    standalone:
        If True, decay coordinates are assumed to be stored in metres.
        Otherwise, they are assumed to be stored in millimetres.

    Returns
    -------
    tuple[pandas.Series, pandas.Series]
        Boolean masks selecting events assigned respectively to the barrel and
        endcap detector regions.
    """

    # Official ntuples store decay distances in millimetres, whereas the
    # standalone DataFrames use metres. Dividing the millimetre boundaries by
    # 1000 converts them to metres when standalone=True.
    scale = 1000 if standalone else 1

    # ------------------------------------------------------------------
    # LLP1 detector acceptance
    # ------------------------------------------------------------------

    barrel_1 = (
        (df["llp1_eta"].abs() < 0.7)
        & df["llp1_Lxy"].between(
            3000 / scale,
            8000 / scale,
        )
    )

    endcap_1 = (
        df["llp1_eta"].abs().between(1.3, 2.5)
        & df["llp1_Lz"].abs().between(
            5000 / scale,
            15000 / scale,
        )
        & (df["llp1_Lxy"] < 10000 / scale)
    )

    # ------------------------------------------------------------------
    # LLP2 detector acceptance
    # ------------------------------------------------------------------

    barrel_2 = (
        (df["llp2_eta"].abs() < 0.7)
        & df["llp2_Lxy"].between(
            3000 / scale,
            8000 / scale,
        )
    )

    endcap_2 = (
        df["llp2_eta"].abs().between(1.3, 2.5)
        & df["llp2_Lz"].abs().between(
            5000 / scale,
            15000 / scale,
        )
        & (df["llp2_Lxy"] < 10000 / scale)
    )

    # LLP1 has priority whenever it passes either detector region.
    llp1_pass = barrel_1 | endcap_1

    # Use LLP2 only for events in which LLP1 is outside both barrel and endcap.
    # The resulting masks are mutually exclusive by construction.
    barrel = barrel_1 | (~llp1_pass & barrel_2)
    endcap = endcap_1 | (~llp1_pass & endcap_2)

    return barrel, endcap


def build_detector_masks(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """
    Build barrel and endcap masks using LLP1 only.

    This simplified helper assumes that decay coordinates are stored in
    millimetres and does not inspect LLP2.

    Parameters
    ----------
    df:
        Event-level DataFrame containing ``llp1_eta``, ``llp1_Lxy`` and
        ``llp1_Lz``.

    Returns
    -------
    tuple[pandas.Series, pandas.Series]
        Boolean masks selecting LLP1 decays in the barrel and endcap regions.
    """

    # Barrel acceptance: central pseudorapidity and transverse decay position
    # between 3 m and 8 m, expressed here in millimetres.
    barrel = (
        (df["llp1_eta"].abs() < 0.7)
        & df["llp1_Lxy"].between(3000, 8000)
    )

    # Endcap acceptance: forward pseudorapidity, longitudinal decay position
    # between 5 m and 15 m, and transverse decay position below 10 m.
    endcap = (
        df["llp1_eta"].abs().between(1.3, 2.5)
        & df["llp1_Lz"].abs().between(5000, 15000)
        & (df["llp1_Lxy"] < 10000)
    )

    return barrel, endcap