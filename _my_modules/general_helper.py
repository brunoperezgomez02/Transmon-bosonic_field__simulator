from pympler import asizeof
from qutip import *


def op_product(subspaces_dims, ops_and_positions = None):
    """
    Computes the tensor product of operators at specific positions, 
    filling the rest with Identity.
    Result = ... x Id x A_n x Id x ... x A_m x ...
    
    Input:
    - subspaces_dims: list of ints, e.g., [2, 2, 3]
    - ops_and_positions: list of lists/tuples, e.g., [[op1, 0], [op2, 2]]
    """
    N_subspaces = len(subspaces_dims)

    # Handle Empty Input -> Return Full Identity (Multiplicative Identity)
    if not ops_and_positions: # Handles both None and []
        return tensor([qeye(d) for d in subspaces_dims])  
    
    # Convert input list to a dictionary for easier lookup: {position: operator}
    # This also naturally handles the "one operator per position" requirement for tensor products.
    ops_dict = dict((pos, op) for op, pos in ops_and_positions)
    
    ops_for_prod = [None] * N_subspaces

    for j in range(N_subspaces):
        if j in ops_dict:
            ops_for_prod[j] = ops_dict[j]
        else:
            ops_for_prod[j] = qeye(subspaces_dims[j])
            
    return tensor(ops_for_prod)


def op_sum(subspaces_dims, ops_and_positions = None):
    """
    Computes the SUM of operators acting on specific subspaces, 
    lifted to the full Hilbert space.
    Result = (... x Id x A_n x Id...) + (... x Id x A_m x Id...)
    
    Input:
    - subspaces_dims: list of ints, e.g., [2, 2, 3]
    - ops_and_positions: list of lists/tuples, e.g., [[op1, 0], [op2, 2], [op3, 0]]
    """
    N_subspaces = len(subspaces_dims)
    
    # List to store the full-dimension operators to be summed
    full_ops_to_sum = []

    # Handle Empty Input -> Return 0 (Additive Identity)
    if not ops_and_positions: # Handles both None and []
        return 0 * op_product(subspaces_dims, [])
    
    # Iterate through each input [Operator, Position] pair
    for op, pos in ops_and_positions:
        
        # Create the tensor product list for THIS specific term
        current_term_list = [None] * N_subspaces
        
        for j in range(N_subspaces):
            if j == pos:
                current_term_list[j] = op
            else:
                current_term_list[j] = qeye(subspaces_dims[j])
        
        # Create the tensor object and add it to the list
        full_ops_to_sum.append(tensor(current_term_list))
    
    return sum(full_ops_to_sum)



def promote_to_full_system(sObj, subsystem_operator, ss_index_n):
    N_subsystems = sObj.par['N_subsystems']

    subsystems_dims = [None] * N_subsystems
    ops_and_positions = []
    for ss_index in range(N_subsystems):
        dim_p = sObj.par[f'dim_p_ss{ss_index}']
        dim_q = sObj.par[f'dim_q_ss{ss_index}']
        N_phon = sObj.par[f'N_phon_ss{ss_index}']

        subsystems_dims[ss_index] = [dim_q] + [dim_p] * N_phon
        if ss_index == ss_index_n:
            ops_and_positions.append([subsystem_operator, ss_index])

    return op_product(subspaces_dims = subsystems_dims, ops_and_positions = ops_and_positions)



def system_state(sObj, ss_states_list = None):
    """
    Constructs a total system product state (ket) based on a list of quantum numbers.
    
    Args:
        sObj: The simulation object containing parameters.
        state_list: A nested list specifying the state for each subsystem.
                    Format: [[tr_0, ph_0_0, ph_0_1, ...], 
                             [tr_1, ph_1_0, ph_1_1, ...], ...]
                    where tr_k is the transmon level and ph_k_m is the level of phonon m in subsystem k.
    
    Returns:
        Qobj: The tensor product state of the full system.
    """
    N_subsystems = sObj.par['N_subsystems']
    N_subspaces = sum(1 + sObj.par[f'N_phon_ss{ss_index_k}'] for ss_index_k in range(N_subsystems))

    subspace_states = [None] * N_subspaces
    i = 0
    for ss_index_k in range(N_subsystems):
        for ss_index_m in range(1 + sObj.par[f'N_phon_ss{ss_index_k}']):
            if not ss_states_list:
                subspace_state_value = (1 if ss_index_m == 0 else 0)
            else:
                subspace_state_value = ss_states_list[ss_index_k][ss_index_m]
            dim = (sObj.par[f'dim_q_ss{ss_index_k}'] if ss_index_m == 0 
                   else sObj.par[f'dim_p_ss{ss_index_k}'])
            subspace_states[i] = basis(dim, subspace_state_value)
            i = i+1
    
    return tensor(subspace_states)




def get_object_size(object):
    # Calculate the deep size of an object
    mem_size = asizeof.asizeof(object)
    # Display in MB
    print(f"Memory footprint: {mem_size / 1024**2:.3f} MB")