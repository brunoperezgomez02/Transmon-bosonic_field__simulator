from qutip import *
import numpy as np
from _my_modules.general_helper import *


################################################################################
####################### Individual subsystem operators #########################
################################################################################
# These act on an individual transmon-HBAR subsystem

def H_q_harm_ssn(sObj, ss_index_n): # Subsystem n Transmon harmonic term
    n = ss_index_n
    wq = sObj.par[f'w_q_ss{n}']
    dim_p = sObj.par[f'dim_p_ss{n}']
    dim_q = sObj.par[f'dim_q_ss{n}']
    N_phon = sObj.par[f'N_phon_ss{n}']

    subspaces_dims = [dim_q] + [dim_p] * N_phon
    ops_and_positions = [[wq*create(dim_q)*destroy(dim_q), 0]]

    return op_product(subspaces_dims = subspaces_dims, ops_and_positions = ops_and_positions)


def H_q_anharm_ssn(sObj, ss_index_n): # Subsystem n Transmon anharmonic term
    n = ss_index_n
    alpha = sObj.par[f'alpha_ss{n}']
    dim_p = sObj.par[f'dim_p_ss{n}']
    dim_q = sObj.par[f'dim_q_ss{n}']
    N_phon = sObj.par[f'N_phon_ss{n}']

    subspaces_dims = [dim_q] + [dim_p] * N_phon
    ops_and_positions = [[(alpha/2)*(create(dim_q) ** 2)*(destroy(dim_q) ** 2), 0]]

    return op_product(subspaces_dims = subspaces_dims, ops_and_positions = ops_and_positions)


def H_phon_harm_ssn(sObj, ss_index_n): # Subsystem n phonons harmonic terms
    n = ss_index_n
    w_m_list = sObj.par[f'w_m_list_ss{n}']
    dim_p = sObj.par[f'dim_p_ss{n}']
    dim_q = sObj.par[f'dim_q_ss{n}']
    N_phon = sObj.par[f'N_phon_ss{n}']

    subspaces_dims = [dim_q] + [dim_p] * N_phon
    ops_and_positions = [
        [w_m_list[k] * create(dim_p) * destroy(dim_p), k + 1] 
        for k in range(N_phon) ]

    return op_sum(subspaces_dims = subspaces_dims, ops_and_positions = ops_and_positions)


def H_JC_coupling_ssn(sObj, ss_index_n): # Subsystem n JC coupling term
    n = ss_index_n
    g_m_list = sObj.par[f'g_m_list_ss{n}']
    dim_p = sObj.par[f'dim_p_ss{n}']
    dim_q = sObj.par[f'dim_q_ss{n}']
    N_phon = sObj.par[f'N_phon_ss{n}']

    subspaces_dims = [dim_q] + [dim_p] * N_phon
    coupling_terms = []

    for k in range(N_phon):
        g = g_m_list[k]
        # --- Part A: a * b_dag ---
        ops_and_positions_A = [[destroy(dim_q), 0], 
                               [g * create(dim_p), k+1]]
        term_a = op_product(subspaces_dims, ops_and_positions_A)
        # --- Part B: a_dag * b ---
        ops_and_positions_B = [[create(dim_q), 0], 
                               [g * destroy(dim_p), k+1]]
        term_b = op_product(subspaces_dims, ops_and_positions_B)
        coupling_terms.extend([term_a, term_b])

    return sum(coupling_terms)

# ===============================================================================================================

def H_with_driving_ssn_terms(sObj, ss_index_n): # Subsystem n Transmon driving terms (ops acting on FULL SYSTEM)
    n = ss_index_n
    dim_p = sObj.par[f'dim_p_ss{n}']
    dim_q = sObj.par[f'dim_q_ss{n}']
    N_phon = sObj.par[f'N_phon_ss{n}']
    Omegas = sObj.par[f'Omegas_list_ss{n}']
    freqs = sObj.par[f'freqs_list_ss{n}']
    phases = sObj.par[f'phases_list_ss{n}']
    subspaces_dims = [dim_q] + [dim_p] * N_phon

    q_promoted_local_ss = op_product(subspaces_dims = subspaces_dims, 
                            ops_and_positions = [[destroy(dim_q),0]])
    q_dag_promoted_local_ss = op_product(subspaces_dims = subspaces_dims, 
                                ops_and_positions = [[create(dim_q),0]])
    
    q_promoted_full = promote_to_full_system(sObj = sObj,
                                             subsystem_operator = q_promoted_local_ss,
                                             ss_index_n = ss_index_n)
    q_dag_promoted_full = promote_to_full_system(sObj = sObj,
                                             subsystem_operator = q_dag_promoted_local_ss,
                                             ss_index_n = ss_index_n)

    coefficients_drive_list = []
    for k in range(len(Omegas)):
        coefficients_drive_list.append([lambda t, Omega = Omegas[k], freq = freqs[k], phase = phases[k]: 
                                            Omega * np.exp(-1j * (freq * t + phase)),     #For the negative exp
                                        lambda t, Omega = Omegas[k], freq = freqs[k], phase = phases[k]: 
                                            Omega * np.exp(+1j * (freq * t + phase))])    #For the positive exp

    Time_dep_Hs = []
    for k in range(len(Omegas)):
        Time_dep_Hs.append([q_dag_promoted_full, coefficients_drive_list[k][0]]) # Add negative exponential driving term with q\dag
        Time_dep_Hs.append([q_promoted_full, coefficients_drive_list[k][1]]) # Add positive driving term with q

    return Time_dep_Hs      # Time_dep_Hs = [[H1, coeff1], [H2, coeff2], ...] where Hi act on full system


################################################################################
########################### Full systems operators #############################
################################################################################
# These act on the full system composed of all the transmon-HBAR subsystems


def H_q_harm_full_system(sObj): # Full system transmons harmonic term
    N_subsystems = sObj.par['N_subsystems']

    subsystems_dims = [None] * N_subsystems
    ops_and_positions = []
    for ss_index in range(N_subsystems):
        dim_p = sObj.par[f'dim_p_ss{ss_index}']
        dim_q = sObj.par[f'dim_q_ss{ss_index}']
        N_phon = sObj.par[f'N_phon_ss{ss_index}']

        subsystems_dims[ss_index] = [dim_q] + [dim_p] * N_phon
        ops_and_positions.append([H_q_harm_ssn(sObj = sObj, ss_index_n = ss_index),
                                  ss_index])

    return op_sum(subspaces_dims = subsystems_dims, ops_and_positions = ops_and_positions)


def H_q_anharm_full_system(sObj): # Full system transmons anharmonic term
    N_subsystems = sObj.par['N_subsystems']

    subsystems_dims = [None] * N_subsystems
    ops_and_positions = []
    for ss_index in range(N_subsystems):
        dim_p = sObj.par[f'dim_p_ss{ss_index}']
        dim_q = sObj.par[f'dim_q_ss{ss_index}']
        N_phon = sObj.par[f'N_phon_ss{ss_index}']

        subsystems_dims[ss_index] = [dim_q] + [dim_p] * N_phon
        ops_and_positions.append([H_q_anharm_ssn(sObj = sObj, ss_index_n = ss_index),
                                  ss_index])

    return op_sum(subspaces_dims = subsystems_dims, ops_and_positions = ops_and_positions)


def H_phon_harm_full_system(sObj): # Full system phonons harmonic term
    N_subsystems = sObj.par['N_subsystems']

    subsystems_dims = [None] * N_subsystems
    ops_and_positions = []
    for ss_index in range(N_subsystems):
        dim_p = sObj.par[f'dim_p_ss{ss_index}']
        dim_q = sObj.par[f'dim_q_ss{ss_index}']
        N_phon = sObj.par[f'N_phon_ss{ss_index}']

        subsystems_dims[ss_index] = [dim_q] + [dim_p] * N_phon
        ops_and_positions.append([H_phon_harm_ssn(sObj = sObj, ss_index_n = ss_index),
                                  ss_index])

    return op_sum(subspaces_dims = subsystems_dims, ops_and_positions = ops_and_positions)

def H_JC_coupling_full_system(sObj): # Full system JC couplings term
    N_subsystems = sObj.par['N_subsystems']

    subsystems_dims = [None] * N_subsystems
    ops_and_positions = []
    for ss_index in range(N_subsystems):
        dim_p = sObj.par[f'dim_p_ss{ss_index}']
        dim_q = sObj.par[f'dim_q_ss{ss_index}']
        N_phon = sObj.par[f'N_phon_ss{ss_index}']

        subsystems_dims[ss_index] = [dim_q] + [dim_p] * N_phon
        ops_and_positions.append([H_JC_coupling_ssn(sObj = sObj, ss_index_n = ss_index),
                                  ss_index])

    return op_sum(subspaces_dims = subsystems_dims, ops_and_positions = ops_and_positions)

# =======================================================================================

# To do: define transmon_i <-> transmon_j interaction hamiltonian


################################################################################
######################### Total specific Hamiltonians ##########################
################################################################################

def H_total_no_driving(sObj): # Total system Hamiltonian without external driving
    return (  H_q_harm_full_system(sObj = sObj)
            - H_q_anharm_full_system(sObj = sObj)
            + H_phon_harm_full_system(sObj = sObj)
            + H_JC_coupling_full_system(sObj = sObj))


def H_with_driving_full_system(sObj, H_time_indep_full_system = None): # Total system Hamiltonian with external driving + specific time independent Hamiltonian
    
    if H_time_indep_full_system is None:
        H_time_indep_full_system = H_total_no_driving(sObj)
        
    N_subsystems = sObj.par['N_subsystems']

    H_full_list = [H_time_indep_full_system]

    for n in range(N_subsystems):
        ssn_terms_list = H_with_driving_ssn_terms(sObj = sObj, ss_index_n = n)
        H_full_list.extend(ssn_terms_list)
    
    return H_full_list