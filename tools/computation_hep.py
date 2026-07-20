

#########################################################################################
# Code attribution
#
# The following functions, except `parsing_hepmc`, which has been modified and extended
# in this project, were originally developed by Thomas Chehab and are taken/adapted from:
#
#                    https://github.com/ThomasChehab/recastingCodes
#
# Please refer to the original repository and its license for reuse conditions.
#########################################################################################

import sys
import numpy as np
import scipy.stats
import matplotlib.pyplot as plt
import scipy
import time
# import readMapNew as rmN
import tqdm
# import mplhep as hep
import lhe_parser as lhe
import hepmc_parser as hepmc
import uproot
import random
import os
random.seed(123)
# hep.style.use("ATLAS")

# set cst
c = 3e8 # Light velocity in m/s

# All plots are made with 10 000 events, if you want to try with other numbers of events, 
# you will have to change the number of events in lines 285-314-551-580 for the calculation of the efficiency.

#########################################################################################
# Parsing the hepmc file from the hadronization of the MG outputs to recover the data from the process.
#########################################################################################
def parsing_hepmc(
    sel,
    events,
    id_incoming=9000005,
    id_outcoming=21,
    other_id_incoming=23,
    first_id_outcoming=13,
    first_anti_id_outcoming=-13,
    second_id_outcoming=11,
    second_anti_id_outcoming=-11,
):
    """
    Extract LLP, Z-boson and decay-product information from HepMC events.

    The exact event topology depends on the selected benchmark. For each event,
    the function scans all vertices and identifies the production and decay
    vertices relevant to the current signal model.

    Supported benchmark-specific topologies
    ---------------------------------------
    HZZd
        Higgs decay ``H -> Z + Zd`` followed by the dark-photon decay.

    ZH and HSS
        Higgs decay ``H -> S S`` together with the associated Z-boson
        production vertex.

    HChiChi
        Pair production of the LLP-like particle with PDG ID 3000001,
        followed by its decay.

    Other selections
        Generic topology controlled by the function arguments. This branch is
        primarily used for the original ZALP-like event structure.

    Parameters
    ----------
    sel:
        Signal benchmark name.

    events:
        Iterable of HepMC events. Each event is expected to expose a ``vertex``
        mapping whose values provide ``incoming`` and ``outcoming`` particles.

    id_incoming:
        PDG ID of the generic parent particle in the fallback topology.

    id_outcoming:
        PDG ID of the two generic outgoing LLP particles.

    other_id_incoming:
        PDG ID used to identify the associated boson decay vertex.

    first_id_outcoming, first_anti_id_outcoming:
        PDG IDs of the first supported lepton pair.

    second_id_outcoming, second_anti_id_outcoming:
        PDG IDs of the second supported lepton pair.

    Returns
    -------
    tuple
        ``(
            px_TOT,
            py_TOT,
            pz_TOT,
            E_TOT,
            mass_TOT,
            pdg_TOT,
            px_Z,
            py_Z,
            pz_Z,
        )``

        The ``*_TOT`` arrays contain LLP-level kinematic information, while
        ``pdg_TOT`` contains the PDG IDs of LLP decay products. The ``*_Z``
        arrays contain the associated Z-boson momentum components.
    """

    px_TOT = []
    py_TOT = []
    pz_TOT = []
    E_TOT = []
    mass_TOT = []
    pdg_TOT = []

    px_Z = []
    py_Z = []
    pz_Z = []

    # Scan every HepMC event independently.
    for ie, event in enumerate(events):

        # Print regular progress updates for large event samples.
        if ie % 100 == 0:
            print(f"Processing event {ie}/{len(events)}")

        # These placeholders are used by the generic fallback topology.
        # first_particle stores the LLP pair, while second_particle stores the
        # associated Z boson.
        first_particle = None
        second_particle = None
    
        # Inspect every production or decay vertex in the current event.
        for vid, vertex in event.vertex.items():
            incoming_pdgs = [p.pdg for p in vertex.incoming]
            outgoing_pdgs = [p.pdg for p in vertex.outcoming]

            # ============================================================
            # HZZd topology
            # ============================================================
            if sel == "HZZd":

                # Identify the Higgs decay H -> Z + Zd.
                if incoming_pdgs == [25] and sorted(outgoing_pdgs) == [23, 1023]:
                    z_boson = next(p for p in vertex.outcoming if p.pdg == 23)
                    dark_photon = next(p for p in vertex.outcoming if p.pdg == 1023)
            
                    # HZZd contains one LLP, therefore each event contributes
                    # a one-element list for the LLP kinematics.
                    px_TOT.append([dark_photon.px])
                    py_TOT.append([dark_photon.py])
                    pz_TOT.append([dark_photon.pz])
                    E_TOT.append([dark_photon.E])
                    mass_TOT.append([dark_photon.mass])
            
                    # Store the associated Z-boson momentum.
                    px_Z.append([z_boson.px])
                    py_Z.append([z_boson.py])
                    pz_Z.append([z_boson.pz])
            
                # Recover the decay-product PDG IDs of the dark photon.
                if incoming_pdgs == [1023]:
                    pdg_TOT.append([p.pdg for p in vertex.outcoming])
                    
            # ============================================================
            # ZH and HSS topologies
            # ============================================================
            elif sel in ["ZH", "HSS"]:

                # Identify the Higgs decay into two scalar LLPs.
                if incoming_pdgs == [25] and sorted(outgoing_pdgs) == [35, 35]:
            
                    px_TOT.append(list(p.px for p in vertex.outcoming))
                    py_TOT.append(list(p.py for p in vertex.outcoming))
                    pz_TOT.append(list(p.pz for p in vertex.outcoming))
                    E_TOT.append(list(p.E for p in vertex.outcoming))
                    mass_TOT.append(list(p.mass for p in vertex.outcoming))
                    
                # Identify the associated-production vertex containing
                # the Z boson and Higgs boson.
                if sorted(incoming_pdgs) == [-4, 4] and sorted(outgoing_pdgs) == [23, 25]:
                    z_boson = next(p for p in vertex.outcoming if p.pdg == 23)

                    px_Z.append([z_boson.px])
                    py_Z.append([z_boson.py])
                    pz_Z.append([z_boson.pz])
            
                # Recover the decay products of each scalar LLP.
                if incoming_pdgs == [35]:
                    pdg_TOT.append([p.pdg for p in vertex.outcoming])

            # ============================================================
            # HChiChi topology
            # ============================================================
            elif sel == "HChiChi":

                # Identify direct LLP pair production from two gluons.
                if incoming_pdgs == [21, 21] and outgoing_pdgs == [3000001, 3000001]:
                    px_TOT.append(list(p.px for p in vertex.outcoming))
                    py_TOT.append(list(p.py for p in vertex.outcoming))
                    pz_TOT.append(list(p.pz for p in vertex.outcoming))
                    E_TOT.append(list(p.E for p in vertex.outcoming))
                    mass_TOT.append(list(p.mass for p in vertex.outcoming))

                # Identify LLP pair production through a Higgs decay.
                if incoming_pdgs == [25] and outgoing_pdgs == [3000001, 3000001]:
                    px_TOT.append(list(p.px for p in vertex.outcoming))
                    py_TOT.append(list(p.py for p in vertex.outcoming))
                    pz_TOT.append(list(p.pz for p in vertex.outcoming))
                    E_TOT.append(list(p.E for p in vertex.outcoming))
                    mass_TOT.append(list(p.mass for p in vertex.outcoming))

                # Recover the decay-product PDG IDs of each LLP.
                if incoming_pdgs == [3000001]:
                    pdg_TOT.append([p.pdg for p in vertex.outcoming])

            # ============================================================
            # Generic fallback topology
            # ============================================================
            else:

                # Identify the vertex producing two generic LLP particles.
                if incoming_pdgs == [id_incoming] and outgoing_pdgs == [id_outcoming, id_outcoming]:
                    first_particle = vertex.incoming
        
                if incoming_pdgs == [other_id_incoming] and outgoing_pdgs in [[first_anti_id_outcoming, first_id_outcoming], [second_anti_id_outcoming, second_id_outcoming]]:
                    second_particle = vertex.incoming
                    
                if [p.pdg for p in vertex.incoming] == [id_outcoming]:
                    pdg_TOT.append((list(p.pdg for p in vertex.outcoming))) # recover the PDG ID of the particle produced
    
        # In the generic branch, append the stored LLP and associated-boson
        # kinematics only when both required vertices were found.
        if first_particle is not None and second_particle is not None and sel != 'HZZd':
            px_TOT.append(list(p.px for p in first_particle))
            py_TOT.append(list(p.py for p in first_particle))
            pz_TOT.append(list(p.pz for p in first_particle))
            E_TOT.append(list(p.E for p in first_particle))
            mass_TOT.append(list(p.mass for p in first_particle))

            px_Z.append(list(p.px for p in second_particle))
            py_Z.append(list(p.py for p in second_particle))
            pz_Z.append(list(p.pz for p in second_particle))

    return px_TOT, py_TOT, pz_TOT, E_TOT, mass_TOT, pdg_TOT, px_Z, py_Z, pz_Z

#########################################################################################
#The data recovered are list of list, we need to convert them into one list to be able to separate the contribution of each LLP.
#########################################################################################

def conversion_one_list(px_TOT, py_TOT, pz_TOT, E_TOT, mass_TOT, pdg_TOT):

    px_tot = []
    for i in range(len(px_TOT)):
        for y in range(len(px_TOT[i])):
            px_tot.append(px_TOT[i][y])

    py_tot = []
    for i in range(len(py_TOT)):
        for y in range(len(py_TOT[i])):
            py_tot.append(py_TOT[i][y])

    pz_tot = []
    for i in range(len(pz_TOT)):
        for y in range(len(pz_TOT[i])):
            pz_tot.append(pz_TOT[i][y])

    E_tot = []
    for i in range(len(E_TOT)):
        for y in range(len(E_TOT[i])):
            E_tot.append(E_TOT[i][y])

    mass_tot = []
    for i in range(len(mass_TOT)):
        for y in range(len(mass_TOT[i])):
            mass_tot.append(mass_TOT[i][y])

    pdg_tot = []
    for i in range(len(pdg_TOT)):
        for y in range(len(pdg_TOT[i])):
            pdg_tot.append(pdg_TOT[i][y])

    return px_tot, py_tot, pz_tot, E_tot, mass_tot, pdg_tot

#########################################################################################
# Recovering the data from each LLP (px,py,pz,E,mass,PDG ID).
#########################################################################################

def recover(px_tot, py_tot, pz_tot, E_tot, mass_tot,pdg_tot):

    px_DH1 = []
    px_DH2 = []

    py_DH1 = []
    py_DH2 = []

    pz_DH1 = []
    pz_DH2 = []

    E_DH1 = []
    E_DH2 = []

    mass_DH1 = []
    mass_DH2 = []

    pdg_tot_DH1 = []
    pdg_tot_DH2 = []

    for i in range(0, len(px_tot),2): # in the list, each even value is for DH1
        px_DH1.append(px_tot[i])
        py_DH1.append(py_tot[i])
        pz_DH1.append(pz_tot[i])
        E_DH1.append(E_tot[i])
        mass_DH1.append(mass_tot[i])

    for i in range(1, len(px_tot),2): # in the list, each odd value is for DH2
        px_DH2.append(px_tot[i])
        py_DH2.append(py_tot[i])
        pz_DH2.append(pz_tot[i])
        E_DH2.append(E_tot[i])
        mass_DH2.append(mass_tot[i])

    for i in range(0, len(pdg_tot),4): # recover the PDG ID of the particle produced by decay of DH1
        pdg_tot_DH1.append(pdg_tot[i])

    for i in range(2, len(pdg_tot),4): # recover the PDG ID of the particle produced by decay of DH2
        pdg_tot_DH2.append(pdg_tot[i])

    # Convert all lists into arrays

    px_DH1 = np.array(px_DH1) # GeV
    py_DH1 = np.array(py_DH1)
    pz_DH1 = np.array(pz_DH1)
    E_DH1 = np.array(E_DH1)
    mass_DH1 = np.array(mass_DH1)
    pdg_tot_DH1 = np.array(pdg_tot_DH1)

    px_DH2 = np.array(px_DH2)
    py_DH2 = np.array(py_DH2)
    pz_DH2 = np.array(pz_DH2)
    E_DH2 = np.array(E_DH2)
    mass_DH2 = np.array(mass_DH2)
    pdg_tot_DH2 = np.array(pdg_tot_DH2)

    return px_DH1, px_DH2, py_DH1, py_DH2, pz_DH1, pz_DH2, pdg_tot_DH1, pdg_tot_DH2, E_DH1, E_DH2, mass_DH1, mass_DH2

#########################################################################################
# Computation of the kinematics variable for LLP (velocities, beta, gamma, pT the transverse momenta, eta the pseudo-rapidity).
#########################################################################################

# def kinematics(px, py, pz, E, mass=None):

#     vx = (px*c**2)/E #compute the velocities in each direction
#     vy= (py*c**2)/E
#     vz = (pz*c**2)/E
    
#     beta = np.sqrt(vx**2 + vy**2 + vz**2)/c # compute beta
    
#     if mass is not None:
#         gamma = E / mass
#     else:
#         gamma = 1.0 / np.sqrt(1.0 - beta**2)

#     pT = np.sqrt(px**2 + py**2)*c # compute the transverse momenta
#     eta = np.arctanh(pz/(np.sqrt(px**2 + py**2 + pz**2))) # compute the pseudorapidity

#     return beta, gamma, pT, eta 

def kinematics(px, py, pz, E, mass=None):

    p = np.sqrt(px**2 + py**2 + pz**2)

    beta = p / E

    if mass is not None:
        gamma = E / mass
    else:
        gamma = 1.0 / np.sqrt(1.0 - beta**2)

    pT = np.sqrt(px**2 + py**2)
    eta = np.arctanh(pz / p)

    return beta, gamma, pT, eta
#########################################################################################
# lifetime function.
#########################################################################################

# def lifetime(avgtau = 4.3):
#     import math
#     avgtau = avgtau / c
#     t = random.random()
#     return -1.0 * avgtau * math.log(t)

def lifetime(avgtau = 4.3):
    import math
    avgtau = avgtau #/ c
    t = random.random()
    return -1.0 * avgtau * math.log(t)

#########################################################################################
# Decay lenght computation for LLP1 LLP2 and MG
#########################################################################################
# def decaylength(px, py, pz, E, gamma, tauN):
#     Lx_tot = []
#     Ly_tot = []
#     Lz_tot = []
#     Lxy_tot = []

#     for ctau in range(len(tauN)):
#         Lx = []
#         Ly = []
#         Lz = []
#         Lxy = []

#         for i in range(len(gamma)):
#             lt = lifetime(tauN[ctau]) # set mean lifetime
#             Lx.append((px[i]/E[i])*c**2 * lt * gamma[i]) # compute the decay length in x,y,z
#             Ly.append((py[i]/E[i])*c**2 * lt * gamma[i])
#             Lz.append((abs(pz[i])/E[i])*c**2 * lt * gamma[i])
#             Lxy.append(np.sqrt((Lx[i])**2 + (Ly[i])**2)) # compute the transverse decay length

#         Lx_tot.append(Lx)
#         Ly_tot.append(Ly)
#         Lxy_tot.append(Lxy)
#         Lz_tot.append(Lz)

#     return Lxy_tot, Lz_tot

def decaylength(px, py, pz, E, gamma, tauN):
    Lxy_tot = []
    Lz_tot = []

    p = np.sqrt(px**2 + py**2 + pz**2)
    beta = p / E

    for ct in tauN:
        lt = np.array([lifetime(ct) for _ in range(len(px))])
        L = beta * gamma * lt  # [m]

        Lx = (px / p) * L
        Ly = (py / p) * L
        Lz = np.abs(pz / p) * L

        Lxy = np.sqrt(Lx**2 + Ly**2)

        Lxy_tot.append(Lxy)
        Lz_tot.append(Lz)

    return Lxy_tot, Lz_tot

#########################################################################################
# Computation of the efficiency with the map from the data obtained with MG+Pythia8 for the high-ET samples (mH >= 400GeV).
#########################################################################################

def eff_map_High(pT_DH1, eta_DH1, Lxy_tot_DH1, Lz_tot_DH1, pdg_tot_DH1, pT_DH2, eta_DH2, Lxy_tot_DH2, Lz_tot_DH2, pdg_tot_DH2, tauN, nevent, mass_phi, mass_s):

    eff_highETX = []

    for index in tqdm.tqdm(range(len(tauN))):
        queryMapResult = []
        for iEvent in range(len(pT_DH1)):
            queryMapResult.append(rmN.queryMapFromKinematics(pT_DH1[iEvent],
                                                            eta_DH1[iEvent],
                                                            Lxy_tot_DH1[index][iEvent],
                                                            Lz_tot_DH1[index][iEvent],
                                                            abs(pdg_tot_DH1[iEvent]),
                                                            pT_DH2[iEvent],
                                                            eta_DH2[iEvent],
                                                            Lxy_tot_DH2[index][iEvent],
                                                            Lz_tot_DH2[index][iEvent],
                                                            abs(pdg_tot_DH2[iEvent]),
                                                            selection = "high-ET"))
        eff_highETX.append(sum(queryMapResult))
    queryMapResult = np.array(queryMapResult) #convertion into array
    eff_highETX = np.array(eff_highETX) #convertion into array
    eff_highETX = eff_highETX/nevent #efficiency/(nbr of event)

    Data_Eff_High = np.column_stack(eff_highETX)
    np.savetxt(f'./Plots_High/Efficiencies_Text_{mass_phi}_{mass_s}.txt', Data_Eff_High)

    return eff_highETX

#########################################################################################
# Computation of the efficiency with the map from the data obtained with MG+Pythia8 for the low-ET samples (mH <= 400GeV).
#########################################################################################

def eff_map_Low(pT_DH1, eta_DH1, Lxy_tot_DH1, Lz_tot_DH1, pdg_tot_DH1, pT_DH2, eta_DH2, Lxy_tot_DH2, Lz_tot_DH2, pdg_tot_DH2, tauN,nevent, mass_phi, mass_s):

    eff_lowETX = []

    for index in tqdm.tqdm(range(len(tauN))):
        queryMapResult = []
        for iEvent in range(len(pT_DH1)):
            queryMapResult.append(rmN.queryMapFromKinematics(pT_DH1[iEvent],
                                                            eta_DH1[iEvent],
                                                            Lxy_tot_DH1[index][iEvent],
                                                            Lz_tot_DH1[index][iEvent],
                                                            abs(pdg_tot_DH1[iEvent]),
                                                            pT_DH2[iEvent],
                                                            eta_DH2[iEvent],
                                                            Lxy_tot_DH2[index][iEvent],
                                                            Lz_tot_DH2[index][iEvent],
                                                            abs(pdg_tot_DH2[iEvent]),
                                                            selection = "low-ET"))
        eff_lowETX.append(sum(queryMapResult))
    queryMapResult = np.array(queryMapResult) #convertion into array
    eff_lowETX = np.array(eff_lowETX) #convertion into array
    eff_lowETX = eff_lowETX/nevent #efficiency/(nbr of event)

    Data_Eff_Low = np.column_stack(eff_lowETX)
    np.savetxt(f'./Plots_Low/Efficiencies_Text_{mass_phi}_{mass_s}.txt', Data_Eff_Low)

    return eff_lowETX


#########################################################################################
#########################################################################################
#########################################################################################
#########################################################################################
#########################################################################################
#########################################################################################

#########################################################################################
#Parsing the lhe file from the MG output to recover the data from the process.
#########################################################################################


def parsing_LHE(MG_events, llp_id, other_particle_id = None):
    px = []
    py = []
    pz = []
    pdg = []
    E = []
    MASS = []

    px_Z = []
    py_Z = []
    pz_Z = []
    for event in MG_events:
        for particle in event:
            pdg.append(particle.pdg)
            if particle.pdg == llp_id: # PDGID 35 Dark Higgs, 21 Gluons
                px.append(particle.px)
                py.append(particle.py)
                pz.append(particle.pz)
                E.append(particle.E)
                MASS.append(particle.mass)
            elif other_particle_id is not None and particle.pdg == other_particle_id: # PDGID 35 Dark Higgs, 21 Gluons
                px_Z.append(particle.px)
                py_Z.append(particle.py)
                pz_Z.append(particle.pz)

    px = np.array(px) # GeV
    py = np.array(py)
    pz = np.array(pz)

    px_Z = np.array(px_Z) # GeV
    py_Z = np.array(py_Z)
    pz_Z = np.array(pz_Z)

    return px, py, pz, pdg, E, MASS, px_Z, py_Z, pz_Z


#########################################################################################
# Recovering the data from MG (LHE) (PDG ID, px,py,pz,E,mass).
#########################################################################################

def recover_MG_DH1(px, py, pz, E, MASS, pdg):

    MG_pdg_DH1_1 = []
    for i in range(5,len(pdg),9):
        MG_pdg_DH1_1.append(pdg[i]) #List with the PDG ID of the particle produced by the decay of the LLP1

    MG_E_DH1 = []
    for i in range(0,len(px),2):
        MG_E_DH1.append(E[i]) #List with the energy of the LLP1

    MG_px_DH1 = []
    for i in range(0,len(px),2):
        MG_px_DH1.append(px[i]) #List with x momenta from LLP1

    MG_py_DH1 = []
    for i in range(0,len(px),2):
        MG_py_DH1.append(py[i]) #List with y momenta from LLP1

    MG_pz_DH1 = []
    for i in range(0,len(px),2):
        MG_pz_DH1.append(pz[i]) #List with z momenta from LLP1

    MG_mass_DH1 = []
    for i in range(0,len(px),2):
        MG_mass_DH1.append(MASS[i]) #List with the mass from LLP1

    MG_px_DH1 = np.array(MG_px_DH1) # convertion into arrays
    MG_py_DH1 = np.array(MG_py_DH1)
    MG_pz_DH1 = np.array(MG_pz_DH1)
    MG_E_DH1 = np.array(MG_E_DH1)
    MG_mass_DH1 = np.array(MG_mass_DH1)

    return MG_px_DH1, MG_py_DH1,MG_pz_DH1,MG_E_DH1,MG_mass_DH1,MG_pdg_DH1_1

#########################################################################################
# Computation of the kinematics variable for LLP (velocities, beta, gamma, pT the transverse momenta, eta the pseudo-rapidity).
#########################################################################################

def kinematics_MG(MG_px,MG_py,MG_pz,MG_E ):
    
    #MG_ET_DH1 = np.sqrt(MG_px_DH1**2 + MG_py_DH1**2 + MG_mass**2) # Transverse energy calculation
    MG_vx = (MG_px*c**2)/MG_E #compute the velocities in each direction
    MG_vy = (MG_py*c**2)/MG_E
    MG_vz = (MG_pz*c**2)/MG_E
    MG_beta = np.sqrt(MG_vx**2 + MG_vy**2 + MG_vz**2)/c # compute beta
    MG_gamma = 1/(np.sqrt(1-MG_beta**2)) # compute gamma
    MG_pT = np.sqrt(MG_px**2 + MG_py**2)*c # compute the transverse momenta
    MG_eta = np.arctanh(MG_pz/(np.sqrt(MG_px**2 + MG_py**2 + MG_pz**2))) # compute the pseudorapidity
    #MG_eta_DH1 = np.arctanh(MG_pz_DH1 / MG_ET_DH1)
    return MG_pT,MG_eta, MG_gamma #instead of MG_pT_DH1 -> MG_ET_DH1

#########################################################################################
# Recovering the data from LLP2 (PDG ID, px,py,pz,E,mass).
#########################################################################################

def recover_MG_DH2(px, py, pz, E, MASS, pdg):

    MG_pdg_DH2_1 = []
    for i in range(7,len(pdg),9):
        MG_pdg_DH2_1.append(pdg[i]) #List with the PDG ID of the particle produced by the decay of the LLP2

    MG_E_DH2 = []
    for i in range(1,len(px),2):
        MG_E_DH2.append(E[i]) #List with the energy of the LLP2

    MG_px_DH2 = []
    for i in range(1,len(px),2):
        MG_px_DH2.append(px[i]) #List with x momenta from LLP2

    MG_py_DH2 = []
    for i in range(1,len(px),2):
        MG_py_DH2.append(py[i]) #List with y momenta from LLP2

    MG_pz_DH2 = []
    for i in range(1,len(px),2):
        MG_pz_DH2.append(pz[i]) #List with z momenta from LLP2

    MG_mass_DH2 = []
    for i in range(1,len(px),2):
        MG_mass_DH2.append(MASS[i]) #List with the mass from LLP2

    MG_px_DH2 = np.array(MG_px_DH2) # convertion into arrays
    MG_py_DH2 = np.array(MG_py_DH2)
    MG_pz_DH2 = np.array(MG_pz_DH2)
    MG_E_DH2 = np.array(MG_E_DH2)
    MG_mass_DH2 = np.array(MG_mass_DH2)

    return MG_px_DH2, MG_py_DH2,MG_pz_DH2,MG_E_DH2,MG_mass_DH2,MG_pdg_DH2_1




#########################################################################################
# Computation of the efficiency with the map from the data obtained with MG for the high-ET samples (mH >= 400GeV).
#########################################################################################

def eff_map_MG_high(MG_pT_DH1, MG_eta_DH1,MG_Lxy_tot_DH1, MG_Lz_tot_DH1, MG_pdg_DH1_1, MG_pT_DH2, MG_eta_DH2, MG_Lxy_tot_DH2, MG_Lz_tot_DH2, MG_pdg_DH2_1, tauN, nevent, mass_phi, mass_s):

    MG_eff_highETX = []

    for index in tqdm.tqdm(range(len(tauN))):
        MG_queryMapResult = []
        for iEvent in range(len(MG_pT_DH1)):
            MG_queryMapResult.append(rmN.queryMapFromKinematics(MG_pT_DH1[iEvent],
                                                            MG_eta_DH1[iEvent],
                                                            MG_Lxy_tot_DH1[index][iEvent],
                                                            MG_Lz_tot_DH1[index][iEvent],
                                                            abs(MG_pdg_DH1_1[iEvent]),
                                                            MG_pT_DH2[iEvent],
                                                            MG_eta_DH2[iEvent],
                                                            MG_Lxy_tot_DH2[index][iEvent],
                                                            MG_Lz_tot_DH2[index][iEvent],
                                                            abs(MG_pdg_DH2_1[iEvent]),
                                                            selection = "high-ET"))
        MG_eff_highETX.append(sum(MG_queryMapResult))
    MG_queryMapResult = np.array(MG_queryMapResult) # convertion into arrays
    MG_eff_highETX = np.array(MG_eff_highETX) # convertion into arrays
    MG_eff_highETX = MG_eff_highETX/nevent #eff/nbrevent

    MG_Data_Eff_High = np.column_stack(MG_eff_highETX)
    np.savetxt(f'./Plots_High/Efficiencies_Text_{mass_phi}_{mass_s}.txt', MG_Data_Eff_High)

    return MG_eff_highETX

#########################################################################################
# Computation of the efficiency with the map from the data obtained with MG for the low-ET samples (mH <= 400GeV).
#########################################################################################

def eff_map_MG_low(MG_pT_DH1, MG_eta_DH1,MG_Lxy_tot_DH1, MG_Lz_tot_DH1, MG_pdg_DH1_1, MG_pT_DH2, MG_eta_DH2, MG_Lxy_tot_DH2, MG_Lz_tot_DH2, MG_pdg_DH2_1, tauN, nevent, mass_phi, mass_s):

    MG_eff_lowETX = []

    for index in tqdm.tqdm(range(len(tauN))):
        MG_queryMapResult = []
        for iEvent in range(len(MG_pT_DH1)):
            MG_queryMapResult.append(rmN.queryMapFromKinematics(MG_pT_DH1[iEvent],
                                                            MG_eta_DH1[iEvent],
                                                            MG_Lxy_tot_DH1[index][iEvent],
                                                            MG_Lz_tot_DH1[index][iEvent],
                                                            abs(MG_pdg_DH1_1[iEvent]),
                                                            MG_pT_DH2[iEvent],
                                                            MG_eta_DH2[iEvent],
                                                            MG_Lxy_tot_DH2[index][iEvent],
                                                            MG_Lz_tot_DH2[index][iEvent],
                                                            abs(MG_pdg_DH2_1[iEvent]),
                                                            selection = "low-ET"))
        MG_eff_lowETX.append(sum(MG_queryMapResult))
    MG_queryMapResult = np.array(MG_queryMapResult) # convertion into arrays
    MG_eff_lowETX = np.array(MG_eff_lowETX) # convertion into arrays
    MG_eff_lowETX = MG_eff_lowETX/nevent #eff/nbrevent

    MG_Data_Eff_Low = np.column_stack(MG_eff_lowETX)
    np.savetxt(f'./Plots_Low/Efficiencies_Text_{mass_phi}_{mass_s}.txt', MG_Data_Eff_Low)

    return MG_eff_lowETX


#################################################################################################################
#################################################################################################################
#################################################################################################################
#################################################################################################################
#################################################################################################################
#################################################################################################################

#########################################################################################
# Computing HEP data
#########################################################################################

def elem_list(HEP, File_HEP_limit) :

    file_HEP = uproot.open(HEP) # open the file from HEP data for the efficiency
    data_HEP = file_HEP[file_HEP.keys()[1]] # open the branch

    file_HEP_limit = uproot.open(File_HEP_limit) # open the file from HEP data for the limits
    branch_HEP_limit = file_HEP_limit[file_HEP_limit.keys()[1]] # open the branch

    return data_HEP, branch_HEP_limit

#########################################################################################
# Plots to compare the results of efficiency obtained with MG, MG+Pythia8 (High-ET).
#########################################################################################

def plt_eff_high(MG_eff_highETX, eff_highETX,tauN, data_HEP,  mass_phi , mass_s,Nevent):

    ################## PLOT EFFICIENCY ##################
    fig, ax = plt.subplots()

    ################## Plot efficiency from MG ##################
    plt.plot(tauN,MG_eff_highETX, 'k--', linewidth=2, label = 'MG')

    ################## Plot efficiency from MG+Pythia8 ##################
    plt.plot(tauN,eff_highETX, 'r', linewidth=2, label = 'MG + Pythia')
    
    if data_HEP is not None:
       ################## Plot efficiency from HEP data ##################
       plt.plot(data_HEP.values(axis='both')[0],data_HEP.values(axis='both')[1], 'b')

       ################ Uncertainties from HEP ##################
       plt.fill_between(data_HEP.values(axis='both')[0], data_HEP.values(axis='both')[1] +  data_HEP.errors('high')[1] , data_HEP.values(axis='both')[1] - data_HEP.errors('high')[1] , color = 'blue', label = r'ATLAS, with $\pm$ 1 $\sigma$ error bands',alpha=.7)
 
    ################## Uncertainties from Map ##################
    plt.fill_between(tauN, np.array(eff_highETX) + 0.25* np.array(eff_highETX), np.array(eff_highETX) - 0.25 * np.array(eff_highETX), label='MG+Pythia8, with error bands ', alpha=.7)

    ################## Limits of validity ##################
    ax.hlines(y=(0.25*(max(eff_highETX))), xmin=0, xmax=1e2, linewidth=2, color='g', label = 'Limits of validity' )

    # place a text box in upper left in axes coords
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    ax.text(0.05, 0.95, f" $ m_Φ $ = {mass_phi} GeV, $m_S$ = {mass_s} GeV, nb_events={Nevent}" , transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox=props)
    ax.text(0.05, 0.85, f"$Nevents$ = {Nevent} ", transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox=props)
    x = np.linspace(0,100)
    ax.fill_between(x, 0.25*(max(eff_highETX)), color='black', alpha=.2, hatch="/", edgecolor="black", linewidth=1.0) # adding hatch
    plt.ylim(0) # start at 0

    plt.xscale('log')
    plt.xlabel(r'c$\tau$ [m]', fontsize=20)
    plt.ylabel('Efficiency', fontsize=20 )
    plt.legend(fontsize = 11, loc=1) # set the legend in the upper right corner
    plt.savefig(f"./Plots_High/Efficiency_comparison_mH{mass_phi}_mS{mass_s}_nevents{Nevent}.png")
    print(f"./Plots_High/Efficiency_comparison_mH{mass_phi}_mS{mass_s}_nevents{Nevent}.png")
    plt.close()


#########################################################################################
# Plots to compared the reasults of efficiency obtained with MG, MG+Pythia8 (Low-ET).
#########################################################################################

def plt_eff_low(MG_eff_lowETX, eff_lowETX,tauN, data_HEP,  mass_phi , mass_s,Nevent):

    ################## PLOT EFFICIENCY ##################
    fig, ax = plt.subplots()

    ################## Plot efficiency from MG ##################
    plt.plot(tauN,MG_eff_lowETX, 'k--',linewidth=2, label = 'MG')

    ################## Plot efficiency from MG+Pythia8 ##################
    plt.plot(tauN,eff_lowETX, 'r', linewidth=2 ,label = 'MG + Pythia')
    
    if data_HEP is not None:
        ################## Plot efficiency from HEP data ##################
        plt.plot(data_HEP.values(axis='both')[0],data_HEP.values(axis='both')[1], 'b')
 
        ################ Uncertainties from HEP ##################
        plt.fill_between(data_HEP.values(axis='both')[0], data_HEP.values(axis='both')[1] +  data_HEP.errors('high')[1] , data_HEP.values(axis='both')[1] - data_HEP.errors('high')[1] , color = 'blue', label = r'ATLAS, with $\pm$ 1 $\sigma$ error bands',alpha=.7)
 
    ################## Uncertainties from Map ##################
    plt.fill_between(tauN, np.array(eff_lowETX) + 0.25* np.array(eff_lowETX), np.array(eff_lowETX) - 0.25*np.array(eff_lowETX), label='MG+Pythia8, with error bands ',alpha=.7)

    ################## Limits of validity ##################
    ax.hlines(y=(0.33*(max(eff_lowETX))), xmin=0, xmax=1e2, linewidth=2, color='g', label = 'Limits of validity' )

    # place a text box in upper left in axes coords
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    ax.text(0.05, 0.95, f" $ m_Φ $ = {mass_phi} GeV, $m_S$ = {mass_s} GeV" , transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox=props)
    ax.text(0.05, 0.85, f"$Nevents$ = {Nevent}", transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox=props)
    x = np.linspace(0,100)
    ax.fill_between(x, 0.33*(max(eff_lowETX)), color='black', alpha=.2, hatch="/", edgecolor="black", linewidth=1.0) # adding hatch
    plt.ylim(0) # start at 0

    plt.xscale('log')
    plt.xlabel(r'c$\tau$ [m]', fontsize=20)
    plt.ylabel('Efficiency', fontsize=20 )
    plt.legend( fontsize = 10, loc=1) # set the legend in the upper right corner
    plt.savefig(f"./Plots_Low/Efficiency_comparison_mH{mass_phi}_mS{mass_s}_nevents{Nevent}.png")
    print(f"./Plots_Low/Efficiency_comparison_mH{mass_phi}_mS{mass_s}_nevents{Nevent}.png")
    plt.close()

#########################################################################################
# Plot limits obtained with the map, to compare with those obtain by ATLAS (High-ET).
#########################################################################################

def plt_cross_High(eff_highETX, tauN, mass_phi, mass_s, branch_HEP_limit, factor):

    fig, ax = plt.subplots()

    Nsobs = 0.5630 * 26 * factor # nbr of observed events = 26 ( factor )

    Crr_Sec_obs = (Nsobs)/((np.array(eff_highETX)) * 139e3 ) # Luminosity = 139e3 fb**(-1)

    plt.plot(tauN, Crr_Sec_obs, 'r', label ='Map results', linewidth = 2)
    if branch_HEP_limit is not None:
      plt.plot(np.array(branch_HEP_limit.values(axis='both')[0]), np.array(branch_HEP_limit.values(axis='both')[1]), 'b', label ='Observed', linewidth = 2)

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel(r'c$\tau$ [m]')
    plt.ylabel(r'95% CL limit on $\sigma \times B$ [pb]')

    # place a text box in upper left in axes coords
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    ax.text(0.05, 0.95, f" $ m_Φ $ = {mass_phi} GeV, $m_S$ = {mass_s} GeV" , transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox=props)

    plt.legend( fontsize = 10, loc=3)
    plt.savefig(f"./Plots_High/Cross_section_mH{mass_phi}_mS{mass_s}.png") #create a new fodlder ' Plots ' and save the fig in it
    print(f"./Plots_High/Cross_section_mH{mass_phi}_mS{mass_s}.png") #create a new fodlder ' Plots ' and save the fig in it
    plt.close()

#########################################################################################
# Plot limits obtained with the map, to those obtain by ATLAS (Low-ET).
#########################################################################################

def plt_cross_Low(eff_lowETX , tauN, mass_phi, mass_s, branch_HEP_limit, factor):

    fig, ax = plt.subplots()

    Nsobs = 0.6592 * 26 * factor # nbr of observed events = 26

    Crr_Sec_obs = (Nsobs)/((np.array(eff_lowETX)) * 139e3 )

    plt.plot(tauN, Crr_Sec_obs, 'r', label ='Map results', linewidth = 2)
    
    if branch_HEP_limit is not None:
        plt.plot(tauN, np.array(branch_HEP_limit.values(axis='both')[1]), 'b', label ='Observed', linewidth = 2)

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel(r'c$\tau$ [m]')
    plt.ylabel(r'95% CL limit on $\sigma \times B$ [pb]')

    # place a text box in upper left in axes coords
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    ax.text(0.05, 0.95, f" $ m_Φ $ = {mass_phi} GeV, $m_S$ = {mass_s} GeV" , transform=ax.transAxes, fontsize=14, verticalalignment='top', bbox=props)

    plt.legend( fontsize = 10, loc=3)
    plt.savefig(f"./Plots_Low/Cross_section_mH{mass_phi}_mS{mass_s}.png") #create a new fodlder ' Plots ' and save the fig in it
    print(f"./Plots_Low/Cross_section_mH{mass_phi}_mS{mass_s}.png") #create a new fodlder ' Plots ' and save the fig in it
    plt.close()