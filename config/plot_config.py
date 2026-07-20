"""
config/plot_config.py

Centralized plot configuration for the MSVertex/SuMo reinterpretation plots.

This file only contains plotting metadata:
- axis labels,
- legend titles,
- benchmark mass points,
- curve styles,
- HEPData file mapping.

Usage:
  from config.plot_config import PLOT_CONFIG

  cfg = PLOT_CONFIG["ZALP"]
  styles = cfg["styles"]

  fig_cfg = PLOT_CONFIG["ZH"]["file_map"]["fig17b"]
  styles = fig_cfg["styles"]

Dictionary convention:
----------------------
Each benchmark entry can contain:

  "legend_title":
      Title shown in the plot legend.

  "x_axis", "y_axis":
      Axis labels used when plotting the corresponding exclusion limits.

  "point_order":
      Ordered list of mass points. This controls the order in which curves
      are drawn and displayed in the legend.

  "styles":
      Matplotlib style dictionary for each curve.
      Usually used when plotting full exclusion-limit curves.

  "style_by_mass":
      Simplified style dictionary, usually used for markers, scatter points,
      or auxiliary plot elements where only the color is needed.

  "band_file_by_mass":
      Mapping between a benchmark mass point and the corresponding HEPData
      file or internal digitized-band identifier.

  "file_map":
      Used when a benchmark is split across several paper figures or decay
      channels. Each sub-entry follows the same convention as above.
"""


PLOT_CONFIG = {
    # =========================================================================
    # ZALP
    # =========================================================================
    #
    # Z-associated ALP benchmark.
    #
    # The mass point is the ALP mass m_a.
    # The plotted limit is expressed as sigma times BR(a -> gg).
    # Each mass point is associated with one HEPData figure or auxiliary figure.
    # =========================================================================
    "ZALP": {
        "legend_title": r"$m_{a}$ [GeV]",
        "x_axis": r"ALP proper decay length ($c\tau$) [m]",
        "y_axis": r"95% CL upper limit on $\sigma \times B_{a\to gg}$ [pb]",

        # Order in which the ALP mass curves are displayed.
        "point_order": [
            0.1,
            1.0,
            10.0,
            40.0,
        ],

        # Full line styles used for the exclusion-limit curves.
        "styles": {
            0.1:  dict(color="blue",   linestyle="-", linewidth=2.8),
            1.0:  dict(color="cyan",   linestyle="-", linewidth=2.8),
            10.0: dict(color="lime", linestyle="-", linewidth=2.8),
            40.0: dict(color="red",    linestyle="-", linewidth=2.8),
        },

        # Minimal style information used when only the color is required.
        "style_by_mass": {
            0.1:  dict(color="blue"),
            1.0:  dict(color="cyan"),
            10.0: dict(color="lime"),
            40.0: dict(color="red"),
        },

        # Map each ALP mass to the corresponding HEPData file.
        "band_file_by_mass": {
            0.1:  "HEPData-ins2905251-v1-figaux_17a",
            1.0:  "HEPData-ins2905251-v1-figaux_17b",
            10.0: "HEPData-ins2905251-v1-figaux_17c",
            40.0: "HEPData-ins2905251-v1-fig_15a",
        },
    },

    # =========================================================================
    # ZH
    # =========================================================================
    #
    # ZH benchmark with a scalar mediator phi decaying to long-lived scalars.
    #
    # The mass point is stored as:
    #     (m_phi, m_S)
    #
    # This benchmark is split across several paper figures. The "file_map"
    # field stores one configuration per HEPData figure.
    # =========================================================================
    "ZH": {
        "legend_title": r"$m_{{\phi}}, m_S$ [GeV]",
        "x_axis": r"Scalar proper decay length ($c\tau$) [m]",
        "y_axis": r"95% CL upper limit on $\sigma \times B_{\phi \to ss}$ [pb]",

        # Figure-specific plotting configurations.
        "file_map": {
            # -----------------------------------------------------------------
            # Figure 17b
            # -----------------------------------------------------------------
            "fig17b": {
                "file_name": "HEPData-ins2905251-v1-fig_17b",
                "decay_label": r"$m_H = 125 GeV$",

                # Ordered list of (mediator mass, scalar mass) points.
                "point_order": [
                    (125.0, 5.0),
                    (125.0, 16.0),
                    (125.0, 35.0),
                    (125.0, 55.0),
                ],

                # Line styles for each mass point.
                "styles": {
                    (125.0, 5.0):  dict(color="blue",   linestyle="-", linewidth=2.8),
                    (125.0, 16.0): dict(color="orange", linestyle="-", linewidth=2.8),
                    (125.0, 35.0): dict(color="lime",   linestyle="-", linewidth=2.8),
                    (125.0, 55.0): dict(color="red",    linestyle="-", linewidth=2.8),
                },

                # Color-only style map for auxiliary plotting.
                "style_by_mass": {
                    (125.0, 5.0):  dict(color="blue"),
                    (125.0, 16.0): dict(color="orange"),
                    (125.0, 35.0): dict(color="lime"),
                    (125.0, 55.0): dict(color="red"),
                },

                # Mapping to the digitized HEPData band associated with each point.
                "band_file_by_mass": {
                    (125.0, 5.0):  "fig_17b_H125_S5",
                    (125.0, 16.0): "fig_17b_H125_S16",
                    (125.0, 35.0): "fig_17b_H125_S35",
                    (125.0, 55.0): "fig_17b_H125_S55",
                },
            },

            # -----------------------------------------------------------------
            # Figure 17c
            # -----------------------------------------------------------------
            "fig17c": {
                "file_name": "HEPData-ins2905251-v1-fig_17c",
                "decay_label": r"$m_{{\phi}}, m_S [GeV]$",

                "point_order": [
                    (60.0, 5.0),
                    (60.0, 15.0),
                    (200.0, 50.0),
                    (400.0, 100.0),
                    (600.0, 50.0),
                ],

                "styles": {
                    (60.0, 5.0):    dict(color="blue",      linestyle="-", linewidth=2.8),
                    (60.0, 15.0):   dict(color="cyan",      linestyle="-", linewidth=2.8),
                    (200.0, 50.0):  dict(color="orange",    linestyle="-", linewidth=2.8),
                    (400.0, 100.0): dict(color="red",       linestyle="-", linewidth=2.8),
                    (600.0, 50.0):  dict(color="limegreen", linestyle="-", linewidth=2.8),
                },

                "style_by_mass": {
                    (60.0, 5.0):    dict(color="blue"),
                    (60.0, 15.0):   dict(color="cyan"),
                    (200.0, 50.0):  dict(color="orange"),
                    (400.0, 100.0): dict(color="red"),
                    (600.0, 50.0):  dict(color="limegreen"),
                },

                "band_file_by_mass": {
                    (60.0, 5.0):    "fig_17c_H60_S5",
                    (60.0, 15.0):   "fig_17c_H60_S16",
                    (200.0, 50.0):  "fig_17c_H200_S50",
                    (400.0, 100.0): "fig_17c_H400_S100",
                    (600.0, 50.0):  "fig_17c_H600_S50",
                },
            },

            # -----------------------------------------------------------------
            # Figure 17d
            # -----------------------------------------------------------------
            "fig17d": {
                "file_name": "HEPData-ins2905251-v1-fig_17d",
                "decay_label": r"$m_{{\phi}}, m_S [GeV]$",

                "point_order": [
                    (600.0, 150.0),
                    (600.0, 275.0),
                    (1000.0, 50.0),
                    (1000.0, 275.0),
                    (1000.0, 475.0),
                ],

                "styles": {
                    (600.0, 150.0):  dict(color="blue",      linestyle="-", linewidth=2.8),
                    (600.0, 275.0):  dict(color="cyan",      linestyle="-", linewidth=2.8),
                    (1000.0, 50.0):  dict(color="orange",    linestyle="-", linewidth=2.8),
                    (1000.0, 275.0): dict(color="red",       linestyle="-", linewidth=2.8),
                    (1000.0, 475.0): dict(color="limegreen", linestyle="-", linewidth=2.8),
                },

                "style_by_mass": {
                    (600.0, 150.0):  dict(color="blue"),
                    (600.0, 275.0):  dict(color="cyan"),
                    (1000.0, 50.0):  dict(color="orange"),
                    (1000.0, 275.0): dict(color="red"),
                    (1000.0, 475.0): dict(color="limegreen"),
                },

                "band_file_by_mass": {
                    (600.0, 150.0):  "fig_17d_H600_S150",
                    (600.0, 275.0):  "fig_17d_H600_S275",
                    (1000.0, 50.0):  "fig_17d_H1000_S50",
                    (1000.0, 275.0): "fig_17d_H1000_S275",
                    (1000.0, 475.0): "fig_17d_H1000_S475",
                },
            },
        },
    },

    # =========================================================================
    # HSS
    # =========================================================================
    #
    # Gluon-fusion Higgs/exotic scalar benchmark with H/phi -> SS.
    #
    # The mass point is stored as:
    #     (m_phi, m_S)
    #
    # As for ZH, the published limits are split across several HEPData figures.
    # =========================================================================
    "HSS": {
        "legend_title": r"$m_{{\phi}}, m_S$ [GeV]",
        "x_axis": r"Scalar proper decay length ($c\tau$) [m]",

        "file_map": {
            # -----------------------------------------------------------------
            # Figure 12b
            # -----------------------------------------------------------------
            "fig12b": {
                "file_name": "HEPData-ins2905251-v1-fig_12b",
                "decay_label": r"$m_H = 125 GeV$",
                "y_axis": r"95% CL upper limit on $\frac{\sigma}{\sigma_{ggH}} \times B_{H \to ss}$ [pb]",

                "point_order": [
                    (125.0, 5.0),
                    (125.0, 16.0),
                    (125.0, 35.0),
                    (125.0, 55.0),
                ],

                "styles": {
                    (125.0, 5.0):  dict(color="blue",   linestyle="-", linewidth=2.8),
                    (125.0, 16.0): dict(color="orange", linestyle="-", linewidth=2.8),
                    (125.0, 35.0): dict(color="lime",   linestyle="-", linewidth=2.8),
                    (125.0, 55.0): dict(color="red",    linestyle="-", linewidth=2.8),
                },

                "style_by_mass": {
                    (125.0, 5.0):  dict(color="blue"),
                    (125.0, 16.0): dict(color="orange"),
                    (125.0, 35.0): dict(color="lime"),
                    (125.0, 55.0): dict(color="red"),
                },

                "band_file_by_mass": {
                    (125.0, 5.0):  "HEPData-ins2905251-v1-figaux_01a",
                    (125.0, 16.0): "HEPData-ins2905251-v1-figaux_01b",
                    (125.0, 35.0): "HEPData-ins2905251-v1-fig_12a",
                    (125.0, 55.0): "HEPData-ins2905251-v1-figaux_01c",
                },
            },

            # -----------------------------------------------------------------
            # Figure 12c
            # -----------------------------------------------------------------
            "fig12c": {
                "file_name": "HEPData-ins2905251-v1-fig_12c",
                "decay_label": r"$m_{{\phi}}, m_S [GeV]$",
                "y_axis": r"95% CL upper limit on $\sigma \times B_{\phi \to ss}$ [pb]",

                "point_order": [
                    (60.0, 5.0),
                    (60.0, 16.0),
                    (200.0, 50.0),
                    (400.0, 100.0),
                    (600.0, 50.0),
                ],

                "styles": {
                    (60.0, 5.0):    dict(color="blue",      linestyle="-", linewidth=2.8),
                    (60.0, 16.0):   dict(color="purple",    linestyle="-", linewidth=2.8),
                    (200.0, 50.0):  dict(color="orange",    linestyle="-", linewidth=2.8),
                    (400.0, 100.0): dict(color="red",       linestyle="-", linewidth=2.8),
                    (600.0, 50.0):  dict(color="limegreen", linestyle="-", linewidth=2.8),
                },

                "style_by_mass": {
                    (60.0, 5.0):    dict(color="blue"),
                    (60.0, 16.0):   dict(color="purple"),
                    (200.0, 50.0):  dict(color="orange"),
                    (400.0, 100.0): dict(color="red"),
                    (600.0, 50.0):  dict(color="limegreen"),
                },

                "band_file_by_mass": {
                    (60.0, 5.0):    "HEPData-ins2905251-v1-figaux_02a",
                    (60.0, 16.0):   "HEPData-ins2905251-v1-figaux_02b",
                    (200.0, 50.0):  "HEPData-ins2905251-v1-figaux_03a",
                    (400.0, 100.0): "HEPData-ins2905251-v1-figaux_04a",
                    (600.0, 50.0):  "HEPData-ins2905251-v1-figaux_05a",
                },
            },

            # -----------------------------------------------------------------
            # Figure 12d
            # -----------------------------------------------------------------
            "fig12d": {
                "file_name": "HEPData-ins2905251-v1-fig_12d",
                "decay_label": r"$m_{{\phi}}, m_S [GeV]$",
                "y_axis": r"95% CL upper limit on $\sigma \times B_{\phi \to ss}$ [pb]",

                "point_order": [
                    (600.0, 150.0),
                    (600.0, 275.0),
                    (1000.0, 50.0),
                    (1000.0, 275.0),
                    (1000.0, 475.0),
                ],

                "styles": {
                    (600.0, 150.0):  dict(color="blue",      linestyle="-", linewidth=2.8),
                    (600.0, 275.0):  dict(color="purple",    linestyle="-", linewidth=2.8),
                    (1000.0, 50.0):  dict(color="orange",    linestyle="-", linewidth=2.8),
                    (1000.0, 275.0): dict(color="red",       linestyle="-", linewidth=2.8),
                    (1000.0, 475.0): dict(color="limegreen", linestyle="-", linewidth=2.8),
                },

                "style_by_mass": {
                    (600.0, 150.0):  dict(color="blue"),
                    (600.0, 275.0):  dict(color="purple"),
                    (1000.0, 50.0):  dict(color="orange"),
                    (1000.0, 275.0): dict(color="red"),
                    (1000.0, 475.0): dict(color="limegreen"),
                },

                "band_file_by_mass": {
                    (600.0, 150.0):  "HEPData-ins2905251-v1-figaux_05b",
                    (600.0, 275.0):  "HEPData-ins2905251-v1-figaux_05c",
                    (1000.0, 50.0):  "HEPData-ins2905251-v1-figaux_06a",
                    (1000.0, 275.0): "HEPData-ins2905251-v1-figaux_06b",
                    (1000.0, 475.0): "HEPData-ins2905251-v1-figaux_06c",
                },
            },
        },
    },

    # =========================================================================
    # HZZd
    # =========================================================================
    #
    # Heavy scalar to Z and dark photon benchmark:
    #
    #     Phi -> Z Z_d
    #
    # The mass point is stored as:
    #     (m_Phi, m_Zd)
    #
    # This benchmark provides both a global configuration and a figure-specific
    # configuration through "file_map".
    # =========================================================================
    "HZZd": {
        "legend_title": r"$m_\Phi, m_{Z_d}$ [GeV]",
        "x_axis": r"Dark photon proper decay length ($c\tau$) [m]",
        "y_axis": r"95% CL upper limit on $\sigma \times B_{Z_d\to ff}$ [pb]",

        # Global mass-point order, combining the points from figures 18a and 18b.
        "point_order": [
            (125.0, 5.0),
            (125.0, 15.0),
            (250.0, 50.0),
            (250.0, 100.0),
            (400.0, 100.0),
            (400.0, 200.0),
            (600.0, 150.0),
            (600.0, 400.0),
        ],

        # Global style map for all HZZd mass points.
        "styles": {
            (125.0, 5.0):   dict(color="blue",      linestyle="-", linewidth=2.8),
            (125.0, 15.0):  dict(color="cyan",      linestyle="-", linewidth=2.8),
            (250.0, 50.0):  dict(color="limegreen", linestyle="-", linewidth=2.8),
            (250.0, 100.0): dict(color="red",       linestyle="-", linewidth=2.8),
            (400.0, 100.0): dict(color="lime",    linestyle="-", linewidth=2.8),
            (400.0, 200.0): dict(color="red",    linestyle="-", linewidth=2.8),
            (600.0, 150.0): dict(color="blue",     linestyle="-", linewidth=2.8),
            (600.0, 400.0): dict(color="cyan",     linestyle="-", linewidth=2.8),
        },

        # Color-only version of the global style map.
        "style_by_mass": {
            (125.0, 5.0):   dict(color="blue"),
            (125.0, 15.0):  dict(color="cyan"),
            (250.0, 50.0):  dict(color="limegreen"),
            (250.0, 100.0): dict(color="red"),
            (400.0, 100.0): dict(color="lime"),
            (400.0, 200.0): dict(color="red"),
            (600.0, 150.0): dict(color="blue"),
            (600.0, 400.0): dict(color="cyan"),
        },

        # Global mapping between HZZd mass points and digitized-band files.
        "band_file_by_mass": {
            (125.0, 5.0):   "fig_18a_H125_S5",
            (125.0, 15.0):  "fig_18a_H125_S15",
            (250.0, 50.0):  "fig_18a_H250_S50",
            (250.0, 100.0): "fig_18a_H250_S100",
            (400.0, 100.0): "fig_18b_H400_S100",
            (400.0, 200.0): "fig_18b_H400_S200",
            (600.0, 150.0): "fig_18b_H600_S150",
            (600.0, 400.0): "fig_18b_H600_S400",
        },

        # Figure-specific configuration for the published HZZd limits.
        "file_map": {
            "fig18a": {
                "file_name": "HEPData-ins2905251-v1-fig_18a",
                "decay_label": r"$m_\Phi, m_{Z_d}$ [GeV]",

                "point_order": [
                    (125.0, 5.0),
                    (125.0, 15.0),
                    (250.0, 50.0),
                    (250.0, 100.0),
                ],

                "styles": {
                    (125.0, 5.0):   dict(color="blue",      linestyle="-", linewidth=2.8),
                    (125.0, 15.0):  dict(color="cyan",      linestyle="-", linewidth=2.8),
                    (250.0, 50.0):  dict(color="limegreen", linestyle="-", linewidth=2.8),
                    (250.0, 100.0): dict(color="red",       linestyle="-", linewidth=2.8),
                },

                "style_by_mass": {
                    (125.0, 5.0):   dict(color="blue"),
                    (125.0, 15.0):  dict(color="cyan"),
                    (250.0, 50.0):  dict(color="limegreen"),
                    (250.0, 100.0): dict(color="red"),
                },

                "band_file_by_mass": {
                    (125.0, 5.0):   "fig_18a_H125_S5",
                    (125.0, 15.0):  "fig_18a_H125_S15",
                    (250.0, 50.0):  "fig_18a_H250_S50",
                    (250.0, 100.0): "fig_18a_H250_S100",
                },
            },

            "fig18b": {
                "file_name": "HEPData-ins2905251-v1-fig_18b",
                "decay_label": r"$m_\Phi, m_{Z_d}$ [GeV]",

                "point_order": [
                    (400.0, 100.0),
                    (400.0, 200.0),
                    (600.0, 150.0),
                    (600.0, 400.0),
                ],

                "styles": {
                    (400.0, 100.0): dict(color="lime", linestyle="-", linewidth=2.8),
                    (400.0, 200.0): dict(color="red", linestyle="-", linewidth=2.8),
                    (600.0, 150.0): dict(color="blue",  linestyle="-", linewidth=2.8),
                    (600.0, 400.0): dict(color="cyan",  linestyle="-", linewidth=2.8),
                },

                "style_by_mass": {
                    (400.0, 100.0): dict(color="lime"),
                    (400.0, 200.0): dict(color="red"),
                    (600.0, 150.0): dict(color="blue"),
                    (600.0, 400.0): dict(color="cyan"),
                },

                "band_file_by_mass": {
                    (400.0, 100.0): "fig_18b_H400_S100",
                    (400.0, 200.0): "fig_18b_H400_S200",
                    (600.0, 150.0): "fig_18b_H600_S150",
                    (600.0, 400.0): "fig_18b_H600_S400",
                },
            },
        },
    },

    # =========================================================================
    # HChiChi
    # =========================================================================
    #
    # Higgs to neutral long-lived fermions:
    #
    #     H -> chi chi
    #
    # The mass point is the chi mass m_chi.
    #
    # This benchmark is split by chi decay channel:
    # - tautaunu,
    # - bb,
    # - cbs.
    # =========================================================================
    "HChiChi": {
        "legend_title": r"$m_\chi$ [GeV]",
        "x_axis": r"$\chi$ proper decay length ($c\tau$) [m]",
        "y_axis": r"95% CL upper limit on $\sigma \times B_{H\to \chi\chi}$ [pb]",

        # Global order of chi mass points.
        "point_order": [
            10.0,
            55.0,
            100.0,
        ],

        # Global color map shared by all HChiChi decay channels.
        "style_by_mass": {
            10.0:  dict(color="blue"),
            55.0:  dict(color="deepskyblue"),
            100.0: dict(color="limegreen"),
        },

        # Channel-specific plotting configuration.
        "file_map": {
            # -----------------------------------------------------------------
            # chi -> tau tau nu
            # -----------------------------------------------------------------
            "tautaunu": {
                "file_name": "HEPData-ins2905251-v1-fig_14c",
                "decay_label": r"$\chi \rightarrow \tau^{+}\tau^{-}\nu$",

                "point_order": [
                    10.0,
                    55.0,
                    100.0,
                ],

                "styles": {
                    10.0:  dict(color="blue",        linestyle="-",         linewidth=2.8),
                    55.0:  dict(color="deepskyblue", linestyle=":",         linewidth=2.8),
                    100.0: dict(color="limegreen",   linestyle=(0, (2, 2)), linewidth=2.8),
                },

                "style_by_mass": {
                    10.0:  dict(color="blue"),
                    55.0:  dict(color="deepskyblue"),
                    100.0: dict(color="limegreen"),
                },

                "band_file_by_mass": {
                    10.0:  "HEPData-ins2905251-v1-figaux_16a",
                    55.0:  "HEPData-ins2905251-v1-figaux_16b",
                    100.0: "HEPData-ins2905251-v1-figaux_16c",
                },
            },

            # -----------------------------------------------------------------
            # chi -> bb
            # -----------------------------------------------------------------
            "bb": {
                "file_name": "HEPData-ins2905251-v1-fig_14b",
                "decay_label": r"$\chi \rightarrow b\bar{b}$",

                "point_order": [
                    10.0,
                    55.0,
                    100.0,
                ],

                "styles": {
                    10.0:  dict(color="blue",        linestyle="-",         linewidth=2.8),
                    55.0:  dict(color="deepskyblue", linestyle=":",         linewidth=2.8),
                    100.0: dict(color="limegreen",   linestyle=(0, (2, 2)), linewidth=2.8),
                },

                "style_by_mass": {
                    10.0:  dict(color="blue"),
                    55.0:  dict(color="deepskyblue"),
                    100.0: dict(color="limegreen"),
                },

                "band_file_by_mass": {
                    10.0:  "HEPData-ins2905251-v1-figaux_14a",
                    55.0:  "HEPData-ins2905251-v1-figaux_14b",
                    100.0: "HEPData-ins2905251-v1-figaux_14c",
                },
            },

            # -----------------------------------------------------------------
            # chi -> cbs
            # -----------------------------------------------------------------
            "cbs": {
                "file_name": "HEPData-ins2905251-v1-fig_14a",
                "decay_label": r"$\chi \rightarrow cbs$",

                "point_order": [
                    10.0,
                    55.0,
                    100.0,
                ],

                "styles": {
                    10.0:  dict(color="blue",        linestyle="-",         linewidth=2.8),
                    55.0:  dict(color="deepskyblue", linestyle=":",         linewidth=2.8),
                    100.0: dict(color="limegreen",   linestyle=(0, (2, 2)), linewidth=2.8),
                },

                "style_by_mass": {
                    10.0:  dict(color="blue"),
                    55.0:  dict(color="deepskyblue"),
                    100.0: dict(color="limegreen"),
                },

                "band_file_by_mass": {
                    10.0:  "HEPData-ins2905251-v1-figaux_15a",
                    55.0:  "HEPData-ins2905251-v1-figaux_15b",
                    100.0: "HEPData-ins2905251-v1-figaux_15c",
                },
            },
        },
    },
}
