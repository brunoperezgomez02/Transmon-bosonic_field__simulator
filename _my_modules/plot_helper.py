import numpy as np
from qutip import *
import matplotlib.pyplot as plt


def plot_pops_condensed(sObj, exclude_strings_list = '', figure_size = [13,5]):
    ############ Function for plotting all the time evolution of expected values of a result object returned by mesolve. Operators e_ops must be passed to mesolve
    ############ as a dictionary. The keys of the operators containing any string in the list exclude_strings_list will not be plotted. Check the code to see what it
    ############ does for keys with 'Phonon', 'Transmon', and so on.
    result = sObj.output
    # result is the result object returned by mesolve() when passing e_ops (as a dictionary!!) to it and runnig.  
    # exclude_strings_list is an array of strings, any population name contains any of these, it won't be plotted
    fig, axis = plt.subplots(nrows = 1, ncols = 2, figsize = figure_size)
    ### Transmon populations ###

    for state_key in result.e_data:
        if ('Transmon' in state_key) & (not any(str_i in state_key for str_i in exclude_strings_list)):
            axis[0].plot(result.times, result.e_data[state_key], label=f'{state_key}', linestyle='-')
            
        elif ('Phonon' in state_key)& (not any(str_i in state_key for str_i in exclude_strings_list)):
            axis[1].plot(result.times, result.e_data[state_key], label=f'{state_key}', linestyle='-')

    for i in [0,1]:
        if i == 0:
            axis[i].set_title('Time evolution of Transmons operators')
        elif i == 1:
            axis[i].set_title('Time evolution of Phonons operators')
        axis[i].set_xlabel('Time (ns)'); axis[0].set_ylabel('Expected value') 
        axis[i].legend() 
        axis[i].grid(True)
    
    fig.tight_layout()





def plot_single_sim(sObj, exclude_strings_list = '', subplot_size = [13,5], style_tag = None):
    ############ Function for plotting all the time evolution of expected values of a result object returned by mesolve. Operators e_ops must be passed to mesolve
    ############ as a dictionary. 
    N_subsystems = sObj.par['N_subsystems']
    result = sObj.output

    keys_to_plot = [key_to_plot for key_to_plot in result.e_ops if (not any(str_i in key_to_plot for str_i in exclude_strings_list))]
    figs = {}
    for k in range(N_subsystems):
        N_phon = sObj.par[f'N_phon_ss{k}']
        wq = sObj.par[f'w_q_ss{k}']
        w_m_list = sObj.par[f'w_m_list_ss{k}']
        # For colormap:
        dim_q = sObj.par[f'dim_q_ss{k}']
        dim_p = sObj.par[f'dim_p_ss{k}']
        colormap = plt.cm.plasma # Options: 'viridis', 'plasma', 'coolwarm'

        ## 1. we find out which subspaces (transmon, phonon_m) will be represented (haven't been excluded)
        # We add to the existing keys list the 'Phonon_m' string is this string is contained in any of the keys to plot
        represented_subspaces = []
        if any(f'ss{k}_Transmon' in key for key in keys_to_plot):
            represented_subspaces.append('Transmon')
            
        for m in range(N_phon):
            if any(f'ss{k}_Phonon_{m}' in key for key in keys_to_plot):
                represented_subspaces.append(f'Phonon_{m}')

        N_axes = len(represented_subspaces)
        if N_axes == 0:
            continue

        ## 2. We create a figure, and then an axis for each subspace that will be represented.
        N_axes = len(represented_subspaces)
        nrows = int(np.ceil(N_axes/2));      ncols = 2
        total_width = subplot_size[0]* 2;    total_height = subplot_size[1] * nrows

        figs[f'fig_ss{k}'] = plt.figure(figsize=(total_width, total_height))
        # Title Position
        title_y = 0.99
        figs[f'fig_ss{k}'].suptitle(f'Observables for Subsystem {k}', fontsize=16, fontweight='bold', y=title_y)

        # Create the axes
        axes_dict = {}
        for i, name in enumerate(represented_subspaces):
            axes_dict[name] = figs[f'fig_ss{k}'].add_subplot(nrows, ncols, i + 1)
            # Format axes
            ax = axes_dict[name]
            if 'Phonon' in name:
                m = int(name[-1])
                ax.set_title(f"Subsystem {k}: {name}. Frequency = {w_m_list[m]:.3f} GHz")
            elif 'Transmon' in name:
                ax.set_title(f"Subsystem {k}: {name}. Frequency = {wq:.3f} GHz")
            else:
                ax.set_title(f"Subsystem {k}: {name}")
            ax.grid(True)
            ax.set_xlabel("Time (ns)")
            ax.set_ylabel("Expectation Value")

        ## 3. Plot the data in their respective axes (transmon ops in transmon axes, etc...)
        for key in keys_to_plot:
            if f'ss{k}_' not in key: continue

            target_ax = None
            if 'Transmon' in key and 'Transmon' in axes_dict:
                target_ax = axes_dict['Transmon']
            
            else:
                for m in range(N_phon):
                    if f'Phonon_{m}' in key and f'Phonon_{m}' in axes_dict:
                        target_ax = axes_dict[f'Phonon_{m}']
                        break

            if target_ax:
                # Finally, plot the curve
                label = key[4:]

                if style_tag is None: # Default colors
                    target_ax.plot(result.times, result.e_data[key], label = label)

                elif style_tag == 'gradient': # Gradient colors colors
                    # --- START OF STYLING LOGIC ---
                    color = None
                    style = '-'
                    width = 1.5
                    # 1. Style for Average Occupation (Make it black and dashed)
                    if 'avrg' in key or 'avg' in key:
                        color = 'black'
                        style = '--'
                        width = 2.0
                    # 2. Style for Populations (Apply Color Gradient)
                    elif 'pop' in key:
                        try:
                            # Get the level number from the end of the string (e.g. "...pop_3" -> 3)
                            level_n = int(key.split('_')[-1])
                            # Determine max dimension for normalization and pick color...
                            max_dim = dim_q if 'Transmon' in key else dim_p
                            color = colormap(level_n / max(max_dim - 1, 1))
                        except:
                            pass # Fallback to default colors if parsing fails

                    target_ax.plot(result.times, result.e_data[key], label=label, 
                                color=color, linestyle=style, linewidth=width)
                # --- END OF NEW STYLING LOGIC ---
        
        ## 4. Final polish
        for ax in axes_dict.values():
            ax.legend(loc='best', fontsize='small')
        figs[f'fig_ss{k}'].tight_layout(rect=[0, 0.0, 1, 0.99])
    
    # return figs




def plot_single_sim_quadratures(sObj, figsize = [10,10], plotsize = [10,5], style_tag = 'gradient', time_range_percentage = [0,100], plot_projected = False):
    '''
    Function for plotting the trajectory of the phonon modes in the quadratures. Basic version, assuming only one subsystem and phonon mode.
    '''
    from matplotlib.collections import LineCollection

    if sObj.output.states:
        psi_t = sObj.output.states
    else:
        raise TypeError('States list "sObj.output.states" is empty. Make sure states were saved during solver execution')
    
    # Get the times for plotting
    N_times = len(psi_t)
    tlist = sObj.output.times
    initial_time_idx = int(N_times * time_range_percentage[0]/100)
    final_time_idx = int(N_times * time_range_percentage[1]/100)
    selected_psi_t = psi_t[initial_time_idx:final_time_idx]
    
    # I assume the mode is the second Hilbert space of the composite system:
    psi_mode_t = [psi.ptrace(1) for psi in selected_psi_t]

    # I create the x and p operators
    dim_p = sObj.par['dim_p_ss0']
    a = destroy(dim_p)
    a_dag = a.dag()
    x_op = (a + a_dag) / np.sqrt(2)
    p_op = -1j * (a - a_dag) / np.sqrt(2)

    # I compute the expected value of x and p, and the uncertainties, for all phonon states (for all times)
    x_avrg = np.array(expect(oper = x_op, state = psi_mode_t))
    x2_avrg = np.array(expect(oper = x_op**2, state = psi_mode_t))
    delta_x = x2_avrg - x_avrg**2

    p_avrg = np.array(expect(oper = p_op, state = psi_mode_t))
    p2_avrg = np.array(expect(oper = p_op**2, state = psi_mode_t).real)
    delta_p = p2_avrg - p_avrg**2

    # Plot the results
    if not style_tag:
        figure, axis = plt.subplots(figsize=figsize)
        axis.plot(x_avrg, p_avrg)
        axis.set_xlabel('x')
        axis.set_ylabel('p')
        axis.set_title('Quadrature')

    elif style_tag == 'gradient':
        figure, axis = plt.subplots(figsize=figsize)

        # Format the data for LineCollection: (N, 1, 2) shape
        # This creates a sequence of segments connecting (x_i, p_i) to (x_i+1, p_i+1)
        points = np.array([x_avrg, p_avrg]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        # Create the LineCollection
        lc = LineCollection(segments, cmap='viridis')
        
        # Set the variable that determines the color (Time index)
        lc.set_array(np.linspace(0, 1, len(x_avrg)))
        lc.set_linewidth(2)

        # Add the line to the plot
        line = axis.add_collection(lc)

        # CRITICAL STEP: LineCollection does not auto-scale the axis limits.
        # We must manually set limits to see the data.
        axis.set_xlim(x_avrg.min(), x_avrg.max())
        axis.set_ylim(p_avrg.min(), p_avrg.max())
        
        # Add Colorbar
        cbar = figure.colorbar(line, ax=axis)
        cbar.set_label('Time Evolution')

        axis.set_xlabel('x')
        axis.set_ylabel('p')
        axis.set_title('Quadrature Trajectory')

    else:
        raise TypeError('Unrecognized style_tag')
    
    figure2, axis2 = plt.subplots(nrows=2, ncols=2, figsize=plotsize)

    # Polar coordinates representation
    rho = np.sqrt(x_avrg**2 + p_avrg**2)
    axis2[0][0].plot(tlist[initial_time_idx:final_time_idx], rho, label = r'$\rho = \sqrt{x^2 + p^2}$')
    axis2[0][0].legend()
    axis2[0][0].set_xlabel('Time')
    axis2[0][0].set_ylabel(r'$\rho$')
    axis2[0][0].set_title(r'Time evolution of $\rho$ (polar coordinates)')
    axis2[0][0].grid(True, alpha=0.3)

    theta = np.arctan2(p_avrg, x_avrg)
    axis2[1][0].plot(tlist[initial_time_idx:final_time_idx], theta, label = r'$\theta = tan^{-1}(p/x)$')
    axis2[1][0].legend()
    axis2[1][0].set_xlabel('Time')
    axis2[1][0].set_ylabel(r'$\theta$')
    axis2[1][0].set_title(r'Time evolution of $\theta$ (polar coordinates)')
    axis2[1][0].grid(True, alpha=0.3)

    # Uncertainties representation
    axis2[0][1].plot(tlist[initial_time_idx:final_time_idx], delta_x, label = r'$\Delta^2 x$')
    axis2[0][1].plot(tlist[initial_time_idx:final_time_idx], delta_p, label = r'$\Delta^2 p$')
    axis2[0][1].legend()
    axis2[0][1].set_xlabel('Time')
    axis2[0][1].set_ylabel(r'$\Delta^2$')
    axis2[0][1].set_title(r'Time evolution of $\Delta^2 x$ and $\Delta^2 p$')
    axis2[0][1].grid(True, alpha=0.3)

    figure2.tight_layout()




def plot_spectroscopy(results_multiple_sim, w_values, exclude_strings_list = '', subplot_size = [15,15], parameter_name = 'Transmon_frequency'):
    ############# Function for plotting the classical spectroscopy graph, from a list of result objects returned by mesolve runs. Operators e_ops must be passed to mesolve 
    ############# It plots the time evolution of each operator in e_ops for all values of the varied parameter (usually frequency w) in a colormap. 
    ############# The keys of the operators containing any string in the list exclude_strings_list will not be plotted. Check the code.

    ## Get list of popoulation keys to plot from the exclude_strings_list conditions:
    keys_to_plot =  [key_to_plot for key_to_plot in results_multiple_sim[0].e_ops if (not any(str_i in key_to_plot for str_i in exclude_strings_list))]
    N_plots = len(keys_to_plot); total_width = subplot_size[0]; total_height = subplot_size[1] * N_plots

    if N_plots == 0:
        print("No plots selected (check your exclude_strings).")
        return
    
    ## Create figure
    fig, axes = plt.subplots(nrows = N_plots , ncols = 1, figsize = (total_width,total_height))
    if N_plots == 1:
        axes_dict = {keys_to_plot[0] : axes}
    else:
        axes_dict = dict(zip(keys_to_plot, axes))
    
    ## We create a dictionary containing the 2D arrays with the data for each observable's expected value evolution. Again, observables are selected by dictionary keys.
    ## The first index is the frequency selection, the secont index the time. Example: spectroscopy_data_dict['Transmon |0>'][w_qubit][time]
    spectroscopy_data_dict = {population_key : 
                              np.array([result_spectroscopy.e_data[population_key] for result_spectroscopy in results_multiple_sim]).T
                              for population_key in keys_to_plot}
    
    ## Now we create a meshgrid with the w_qubit and time values for the color plotting, and plot. For time we use the first spectroscopy data (adnwe assume same time for all)
    WW, TT = np.meshgrid(w_values, results_multiple_sim[0].times)
    images_dict = {population_key : axes_dict[population_key].pcolormesh(WW, TT, spectroscopy_data_dict[population_key], cmap='viridis', shading='auto') for population_key in keys_to_plot}

    for population_key in keys_to_plot:
        fig.colorbar(images_dict[population_key], ax=axes_dict[population_key], orientation='vertical', label='Expected value')
        axes_dict[population_key].set_xlabel(parameter_name)
        axes_dict[population_key].set_ylabel('Time (ns)')
        axes_dict[population_key].set_title(f"{population_key}")
    
    fig.tight_layout()