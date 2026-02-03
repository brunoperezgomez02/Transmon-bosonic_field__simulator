from qutip import *
from .general_helper import *



### Transmon Observables ###
def Pq_n(sObj, ss_index_k, tr_level_n):
    # Proyector on subsystem ss_index_m transmon level |n>
    dim_p = sObj.par[f'dim_p_ss{ss_index_k}']
    dim_q = sObj.par[f'dim_q_ss{ss_index_k}']
    N_phon = sObj.par[f'N_phon_ss{ss_index_k}']
    n=tr_level_n
    subspaces_dims = [dim_q] + [dim_p] * N_phon

    # Compute the projector acting on subsystem m locally
    local_op = op_product(subspaces_dims = subspaces_dims,
                          ops_and_positions = [[fock_dm(dim_q, n), 0]])
    
    # Return the projector acting on the whole system
    return promote_to_full_system(sObj = sObj, subsystem_operator = local_op, ss_index_n = ss_index_k)

def avrg_n_transmon(sObj, ss_index_k = 0):
    dim_p = sObj.par[f'dim_p_ss{ss_index_k}']
    dim_q = sObj.par[f'dim_q_ss{ss_index_k}']
    N_phon = sObj.par[f'N_phon_ss{ss_index_k}']
    subspaces_dims = [dim_q] + [dim_p] * N_phon

    # Compute the projector acting on subsystem m locally
    local_op = op_product(subspaces_dims = subspaces_dims,
                          ops_and_positions = [[num(dim_q), 0]])
    
    # Return the projector acting on the whole system
    return promote_to_full_system(sObj = sObj, subsystem_operator = local_op, ss_index_n = ss_index_k)
    
    
### Phonon Observables ###
def Pp_m_n(sObj, ss_index_k, ph_index_m, ph_level_n):
    # Projector on level |n> for phonon k of subsystem m
    dim_p = sObj.par[f'dim_p_ss{ss_index_k}']
    dim_q = sObj.par[f'dim_q_ss{ss_index_k}']
    N_phon = sObj.par[f'N_phon_ss{ss_index_k}']
    subspaces_dims = [dim_q] + [dim_p] * N_phon

    # Compute the projector acting on subsystem m locally
    local_op = op_product(subspaces_dims = subspaces_dims,
                          ops_and_positions = [[fock_dm(dim_p, ph_level_n), 1 + ph_index_m]])
    
    # Return the projector acting on the whole system
    return promote_to_full_system(sObj = sObj, subsystem_operator = local_op, ss_index_n = ss_index_k) 

def avrg_n_phonon_m(sObj, ss_index_k = 0, ph_index_m = 0):
    dim_p = sObj.par[f'dim_p_ss{ss_index_k}']
    dim_q = sObj.par[f'dim_q_ss{ss_index_k}']
    N_phon = sObj.par[f'N_phon_ss{ss_index_k}']
    subspaces_dims = [dim_q] + [dim_p] * N_phon

    # Compute the projector acting on subsystem m locally
    local_op = op_product(subspaces_dims = subspaces_dims,
                          ops_and_positions = [[num(dim_p), 1 + ph_index_m]])
    
    # Return the projector acting on the whole system
    return promote_to_full_system(sObj = sObj, subsystem_operator = local_op, ss_index_n = ss_index_k) 


### Basic populations set of observables ###
def pop_basic_observables(sObj):
    N_subsystems = sObj.par['N_subsystems']

    obs = {}
    # Subsystem k
    for ss_index_k in range(N_subsystems):
        dim_p = sObj.par[f'dim_p_ss{ss_index_k}']
        dim_q = sObj.par[f'dim_q_ss{ss_index_k}']
        N_phon = sObj.par[f'N_phon_ss{ss_index_k}']
        # Transmon observables
        for tr_level_n in range(dim_q):
            obs[f'ss{ss_index_k}_Transmon_pop_{tr_level_n}'] = Pq_n(sObj=sObj, ss_index_k=ss_index_k, tr_level_n=tr_level_n)
        obs[f'ss{ss_index_k}_Transmon_avrg_n'] = avrg_n_transmon(sObj=sObj, ss_index_k=ss_index_k)
        #Phonon observables
        for ph_index_m in range(N_phon):
            for ph_level_n in range(dim_p):
                obs[f'ss{ss_index_k}_Phonon_{ph_index_m}_pop_{ph_level_n}'] = Pp_m_n(sObj = sObj, ss_index_k = ss_index_k, ph_index_m = ph_index_m, ph_level_n = ph_level_n)
            obs[f'ss{ss_index_k}_Phonon_{ph_index_m}_avrg_n'] = avrg_n_phonon_m(sObj = sObj, ss_index_k = ss_index_k, ph_index_m = ph_index_m)

    return obs