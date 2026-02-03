import numpy as np
from qutip import *
from joblib import Parallel, delayed
import time
import gc
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from .observables_helper import *



# =================================================================== #
# ====== Helper: Wigner functions computation in parallel
# =================================================================== #

def compute_wigners_parallelized(sObj, xvec, n_workers = -4, verbose_joblib = 5):

    psi_t = sObj.output.states
    Project_0 = Pq_n(sObj = sObj, ss_index_k = 0, tr_level_n = 0)
    Project_1 = Pq_n(sObj = sObj, ss_index_k = 0, tr_level_n = 1)
    # Project_1 = Pq_n(sObj = sObj, ss_index_k = 0, tr_level_n = 3)   #For plotting |2> measurement


    #====== Define wrapper function for joblib

    def wrapper_wigner_computation(psi, Project_0, Project_1, xvec):
        
        # --- 1. Whole Wigner function ---
        rho = psi*psi.dag()
        rho_mode = rho.ptrace(1) 
        W_whole = wigner(rho_mode, xvec, xvec)

        # --- 2. Projected |0> Wigner function ---
        # Project the density matrix of total system state
        rho_full_proj_0 = Project_0*rho*Project_0
        # Calculate norm of the vector
        norm_0 = expect(Project_0,rho).real
        
        if norm_0 > 1e-7:
            # Normalize the projected vector
            rho_full_proj_0_normalized = rho_full_proj_0 / norm_0 
            # Trace out the transmon (transmon is index 0, phonon is index 1)
            rho_mode_proj_0 = rho_full_proj_0_normalized.ptrace(1)
            W_proj_0 = wigner(rho_mode_proj_0, xvec, xvec)
        else:
            # If the projection is empty (state orthogonal to projection)
            W_proj_0 = np.zeros((len(xvec), len(xvec)))

        # --- 3. Projected |1> Wigner function ---
        rho_full_proj_1 = Project_1*rho*Project_1
        norm_1 = expect(Project_1,rho).real
        
        if norm_1 > 1e-7:
            rho_full_proj_1_normalized = rho_full_proj_1 / norm_1
            rho_mode_proj_1 = rho_full_proj_1_normalized.ptrace(1)
            W_proj_1 = wigner(rho_mode_proj_1, xvec, xvec)
        else:
            W_proj_1 = np.zeros((len(xvec), len(xvec)))

        return (W_whole, W_proj_0, W_proj_1)

    #====== Send all tasks to joblib and execute the simulation

    print(f"Starting parallel computation of wigner functions on {n_workers} cores...")
    start_time = time.time()

    tasks_for_joblib = [
        delayed(wrapper_wigner_computation)(psi, Project_0, Project_1, xvec) 
        for psi in psi_t
    ]

    with Parallel(n_jobs=n_workers, verbose=verbose_joblib) as parallel:
        Wigners_result = parallel(tasks_for_joblib)

    # Wigners_result = Parallel(n_jobs=n_workers, verbose=verbose_joblib)(tasks_for_joblib)

    end_time = time.time()
    print(f"Precomputation finished in {end_time - start_time:.2f} seconds. Cleaning up workers...")
    gc.collect() # Force Python to release unreferenced memory immediately

    return Wigners_result



# =================================================================== #
# ====== Helper: Computing all data
# =================================================================== #

def animation_compute_all_data(sObj, xvec, n_workers = -4, verbose_joblib = 5):
    '''
    Orchestrates the parallel computation of Wigner functions for the entire time evolution sequence.

    Functionality:
        - Extracts the state vector evolution (`psi_t`) from the simulation object.
        - Instantiates projection operators for the Transmon ground |0> and excited |1> states.
        - Utilizes `joblib.Parallel` to distribute the heavy Wigner transform workload across multiple CPU cores.
        - Defines an inner `wrapper_wigner_computation` that calculates:
            1. The Wigner function of the full reduced density matrix of the resonator.
            2. The Wigner function of the resonator projected onto the Transmon |0> state (renormalized).
            3. The Wigner function of the resonator projected onto the Transmon |1> state (renormalized).

    Input:
        - sObj: Single_sim object containing simulation results (`output.states`) and parameters.
        - xvec: NumPy array defining the phase space grid coordinates.
        - n_workers: Integer, number of parallel jobs (negative values indicate cores to leave free).
        - verbose_joblib: Integer, controls the verbosity level of the parallel execution.

    Returns:
        - Wigners_result: A list of tuples, where each tuple is (W_whole, W_proj_0, W_proj_1) for a specific time step.
    '''

    psi_t = sObj.output.states
    tlist = sObj.par['tList']
    n_frames = len(tlist)

    # ====== Data for ax2 (avrg occupation for transmon and phonon)
    P_qu = expect(oper = avrg_n_transmon(sObj = sObj), state = psi_t)
    P_mode = expect(oper = avrg_n_phonon_m(sObj = sObj, ph_index_m = 0), state = psi_t)
    
    # ====== Data for wigner functions
    wigners_whole = [None] * n_frames
    wigners_project_0 = [None] * n_frames
    wigners_project_1 = [None] * n_frames

    Wigners_result = compute_wigners_parallelized(sObj = sObj, xvec = xvec, 
                                                  n_workers = n_workers, verbose_joblib = verbose_joblib)

    for i, result_group in enumerate(Wigners_result):
        wigners_whole[i], wigners_project_0[i], wigners_project_1[i] = result_group

    data_pack = (psi_t, P_qu, P_mode, wigners_whole, wigners_project_0, wigners_project_1)
    
    return data_pack


def animation_get_maxs_wigners(data_pack, independent=True, symmetric=True):
    '''
    Determines the global normalization limits (vmax/vmin) for Wigner function colormaps.

    Functionality:
        - Scans all pre-computed Wigner matrices to find global maximum and minimum values.
        - Applies a safety padding factor (1.05x) to avoid clipping artifacts.
        - Logic handles:
            1. `independent=True`: Calculates separate limits for the 'Whole', 'Proj |0>', and 'Proj |1>' plots.
            2. `symmetric=True`: Forces limits to be symmetric around zero ([-max, +max]), essential for diverging colormaps like 'RdBu'.

    Input:
        - data_pack: The tuple containing all simulation results.
        - independent: Boolean, if True, calculates distinct scales for each subplot type.
        - symmetric: Boolean, if True, centers the colorbar at 0.

    Returns:
        - A tuple containing 6 values: (max_whole, max_p0, max_p1, min_whole, min_p0, min_p1).
    '''

    # FIX 1: Removed the () from data_pack[5]
    wigners_whole = data_pack[3]
    wigners_project_0 = data_pack[4]
    wigners_project_1 = data_pack[5] 
    
    # Helper to find global min/max for a list of arrays
    def get_limits(w_list):
        # We need raw min/max first without padding to compare magnitudes
        raw_max = np.max([np.max(w) for w in w_list])
        raw_min = np.min([np.min(w) for w in w_list])
        return raw_max, raw_min

    if independent:
        max_w, min_w = get_limits(wigners_whole)
        max_p0, min_p0 = get_limits(wigners_project_0)
        max_p1, min_p1 = get_limits(wigners_project_1)
        
        # Apply padding (1.05x)
        vals = [
            (max_w, min_w), 
            (max_p0, min_p0), 
            (max_p1, min_p1)
        ]
        
    else:
        # Combine all to find a single global min/max
        all_calculated_wigners = wigners_whole + wigners_project_0 + wigners_project_1
        g_max, g_min = get_limits(all_calculated_wigners)
        # Use same limits for all 3
        vals = [(g_max, g_min)] * 3

    # Process results based on symmetry
    final_limits = []
    for (local_max, local_min) in vals:
        if symmetric:
            # FIX 2: Find the largest absolute value to ensure nothing is clipped
            abs_limit = max(abs(local_max), abs(local_min)) * 1.05
            final_limits.append((abs_limit, -abs_limit)) # (vmax, vmin)
        else:
            final_limits.append((local_max * 1.05, local_min * 1.05))

    # Unpack for return
    (max_whole, min_whole), (max_p0, min_p0), (max_p1, min_p1) = final_limits

    return (max_whole, max_p0, max_p1, min_whole, min_p0, min_p1)




# =================================================================== #
# ====== Helper: Creating figure, subplots, and initial axis values
# =================================================================== #

def animation_create_initial_figure(sObj, xvec, data_pack, wigner_color_max_fixed = True, independent_color_bars = False, symmetric_color_bars = True):
    '''
    Initializes the Matplotlib figure, GridSpec layout, and static Artist objects for the animation.

    Functionality:
        - Constructs a Figure with a 2-row, 4-column GridSpec layout.
        - Initializes specific subplots:
            - `ax1`: Bar chart for Phonon number distribution and Line plot for coherent state reference.
            - `ax2`: Line plot for population dynamics (Transmon vs Mode) with moving scatter markers.
            - `ax3, ax4, ax5`: Heatmaps (`imshow`) for the Whole, Projected |0>, and Projected |1> Wigner functions.
        - Configures static properties (labels, titles, legends).
        - If `wigner_color_max_fixed` is True, calculates and locks the color limits (`set_clim`) based on the provided flags.

    Input:
        - sObj: Simulation object.
        - xvec: Phase space array.
        - data_pack: Pre-computed data tuple.
        - wigner_color_max_fixed: Boolean, whether to lock colorbars to a static range across frames.
        - independent_color_bars: Boolean, passed to limit calculator for separate/shared scaling.
        - symmetric_color_bars: Boolean, passed to limit calculator for symmetric scaling.

    Returns:
        - artists_pack: A tuple containing the Figure and all mutable Artists (bars, lines, images, text) needed for updates.
    '''

    tlist = sObj.par['tList']
    N = sObj.par['dim_p_ss0']
    (psi_t, P_qu, P_mode, wigners_whole, wigners_project_0, wigners_project_1) = data_pack

    #====== 1. Creating the figure and layout...

    # Create the figure
    fig_anim = plt.figure(figsize=(16, 9))
    title_text = fig_anim.suptitle(f"Time evolution of the system (t = {tlist[0]:.2f} ns)", fontsize=16, animated=True)

    # Create a grid layout (2 rows, 4 columns, hspace and wspace adds spaces between panels)
    gs = gridspec.GridSpec(2, 4, hspace=0.4, wspace=0.4)


    #====== 2. Creating the Phonon n distribution axis and setting it up...

    # Create the axis (subplot) in the 1st row, 1st and 2nd cols of grid layout gs
    ax1 = fig_anim.add_subplot(gs[0, 0:2]) 
    # Create the bars for a bar chart ( initialized at 0 all bars with np.zeros(N) )
    bars = ax1.bar(np.arange(N), np.zeros(N), width=0.6, alpha=0.7)
    # Create the line for the coherent state, also initialized at 0
    coh_line, = ax1.plot(np.arange(N), np.zeros(N), 'o-', lw=2, color='red')

    ax1.set_xlim(-0.5, N - 0.5)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Phonon number n")
    ax1.set_ylabel("Population")
    ax1.set_title("Phonon-number distribution")
    ax1.legend(["Coherent state", "Driven cavity"])


    #====== 3 Creating the qubit and mode avrg occupation axis...

    # Create the axis (subplot) in the 1st row, 3rd and 4th cols of grid layout gs
    ax2 = fig_anim.add_subplot(gs[0, 2:4])
    # Plot in the axis the time evolution of qubit and mode average occupation (static rails).
    ax2.plot(tlist, P_qu, lw=3, color='red', label='Transmon')
    ax2.plot(tlist, P_mode, lw=3, color='blue', label='Mode')
    # Create the moving markers along these rails, intialized at initial value and a vertical line
    time_marker = ax2.axvline(tlist[0], ls='--', lw=1.3, color='black')
    dot_qu, = ax2.plot([tlist[0]], [P_qu[0]], 'o', color='red')
    dot_m, = ax2.plot([tlist[0]], [P_mode[0]], 'o', color='blue')

    ax2.set_xlabel("Time (ns)")
    ax2.set_ylabel("Average occupation")
    ax2.set_title("Population dynamics")
    ax2.legend()


    #====== 4 Compute the wigner function (t=0) for the full mode state and plot them

    # Create the axis for the phonon mode total state wigner function. (2nd row, cols 1 and 2)
    ax3 = fig_anim.add_subplot(gs[1, 0:2])
    # Get the first wigner function 
    W0 = wigners_whole[0]
    # Plot the wigner function usimg imshow
    im = ax3.imshow(
        W0,
        extent=[xvec[0], xvec[-1], xvec[0], xvec[-1]],
        origin="lower",
        cmap="RdBu_r",
        aspect="equal")
    
    # Add colorbar, colorbar label, axes labels and title to the subplot
    cbar = fig_anim.colorbar(im, ax=ax3)
    cbar.set_label("Wigner function")
    ax3.set_xlabel("x")
    ax3.set_ylabel("p")
    ax3.set_title("Cavity Wigner function")


    #====== 5 Compute the wigner function for the projected |0>_q part of the mode state

    # Create the axis for the phonon mode projected state on |0><0|_q. (2nd row, cols 1 and 2)
    # This is the state of the mode after measuring the qubit and obtaining |0> (a projection), 
    # which is useful to know the entangled part of the mode state to this qubit state.
    ax4 = fig_anim.add_subplot(gs[1, 2])
    # Get the first wigner function 
    W0p0 = wigners_project_0[0]
    # Plot the wigner function usimg imshow
    im2 = ax4.imshow(W0p0, extent=[xvec[0], xvec[-1], xvec[0], xvec[-1]], 
                     origin="lower", cmap="RdBu_r", aspect="equal")

    # Add colorbar, colorbar label, axes labels and title to the subplot
    cbar2 = fig_anim.colorbar(im2, ax=ax4)
    cbar2.set_label("Wigner function")
    ax4.set_xlabel("x")
    ax4.set_ylabel("p")
    ax4.set_title(r"Proj. $\vert 0 \rangle$")


    #====== 6 Compute the wigner function for the projected |1>_q part of the mode state

    # Create the axis for the phonon mode projected state on |1><1|_q. (2nd row, cols 1 and 2)
    # This is the state of the mode after measuring the qubit and obtaining |0> (a projection), 
    # which is useful to know the entangled part of the mode state to this qubit state.
    ax5 = fig_anim.add_subplot(gs[1, 3])
    # Get the first wigner function 
    W0p1 = wigners_project_1[0]
    # Plot the wigner function usimg imshow
    im3 = ax5.imshow(W0p1, extent=[xvec[0], xvec[-1], xvec[0], xvec[-1]], 
                     origin="lower", cmap="RdBu_r", aspect="equal")
                     #, vmin=-w_max, vmax=w_max)

    # Add colorbar, colorbar label, axes labels and title to the subplot
    cbar3 = fig_anim.colorbar(im3, ax=ax5)
    cbar3.set_label("Wigner function")
    ax5.set_xlabel("x")
    ax5.set_ylabel("p")
    ax5.set_title(r"Proj. $\vert 1 \rangle$")


    #====== 7 (optional): Set the color limits for the wigner plots
    if wigner_color_max_fixed:
        (max_val_wigners_whole, max_val_wigners_project_0, max_val_wigners_project_1,
         min_val_wigners_whole, min_val_wigners_project_0, min_val_wigners_project_1) = animation_get_maxs_wigners(data_pack=data_pack, 
                                                                                                                   independent=independent_color_bars,
                                                                                                                   symmetric = symmetric_color_bars)

        im.set_clim(min_val_wigners_whole, max_val_wigners_whole)
        im2.set_clim(min_val_wigners_project_0, max_val_wigners_project_0)
        im3.set_clim(min_val_wigners_project_1, max_val_wigners_project_1)

    artists_pack = (fig_anim, title_text, bars, coh_line, time_marker, dot_qu, dot_m, 
                    im, im2, im3, ax1, ax2, ax3, ax4, ax5)
    
    return artists_pack



# =================================================================== #
# ====== Helper: Compute all data and create initial figure and graphs
# =================================================================== #
def animation_full_setup(sObj, xvec, n_workers = -4, verbose_joblib = 5, wigner_color_max_fixed = True, independent_color_bars = False, symmetric_color_bars = True):
    '''
    A high-level wrapper that executes the data computation and figure initialization phases sequentially.

    Functionality:
        - Step 1: Calls `animation_compute_all_data` to perform all the heavy calculations (Wigners/Expectations).
        - Step 2: Calls `animation_create_initial_figure` to build the visualization object and layout.
        
    Input:
        - sObj, xvec: Simulation parameters.
        - n_workers, verbose_joblib: Parallel processing options.
        - wigner_color_max_fixed, independent_color_bars, symmetric_color_bars: Visualization options.

    Returns:
        - (data_pack, artists_pack): The complete context required to run the `FuncAnimation` loop.
    '''

    # =========== Step 1. Compute all necessary data
    data_pack = animation_compute_all_data(sObj = sObj, xvec = xvec, n_workers = n_workers, verbose_joblib = verbose_joblib)

    # =========== Step 2. Create the figure and layout (artists)
    artists_pack = animation_create_initial_figure(sObj = sObj, xvec = xvec, data_pack = data_pack, 
                                                   wigner_color_max_fixed = wigner_color_max_fixed, 
                                                   independent_color_bars = independent_color_bars, 
                                                   symmetric_color_bars = symmetric_color_bars)

    return (data_pack, artists_pack)



# =================================================================== #
# ====== Helper: Update figure to time index (frame)
# =================================================================== #

def animation_update_graphs(frame, data_pack, artists_pack, sObj, n_op):
    '''
    The callback function for `FuncAnimation` that updates the figure for a specific time step (frame).

    Functionality:
        - Unpacks `data_pack` and `artists_pack` to access data and plot objects.
        - Retrieves the state vector and calculated metrics for the given `frame` index.
        - Updates Artist properties (does not redraw the figure, modifies existing objects for performance):
            - `bars`: Updates heights based on photon number distribution (`pop_n`).
            - `coh_line`: Updates reference coherent state distribution.
            - `time_marker`, `dot_qu`, `dot_m`: Updates positions on the population rails.
            - `im`, `im2`, `im3`: Updates image data (`set_data`) for the Wigner heatmaps.
        - Updates dynamic text elements (titles) with the current timestamp.

    Input:
        - frame: Integer index of the current time step.
        - data_pack: Tuple of pre-computed simulation data.
        - artists_pack: Tuple of mutable Matplotlib plot objects.
        - sObj: Simulation object (for time list access).
        - n_op: QuTiP operator for calculating the mean photon number (for coherent state ref).
    '''

    # 1. Unpack Data
    (psi_t, P_qu, P_mode, wigners_whole, wigners_project_0, wigners_project_1) = data_pack

    # 2. Unpack Artists
    (fig_anim, title_text, bars, coh_line, time_marker, dot_qu, dot_m, 
    im, im2, im3, ax1, ax2, ax3, ax4, ax5) = artists_pack
    
    # 3. Retrieve Constants
    tlist = sObj.par['tList']
    N = sObj.par['dim_p_ss0']

    rho_tot = psi_t[frame]
    rho_cav = psi_t[frame].ptrace(1)

    # ---- photon-number distribution
    pop_n = np.real(np.diag(rho_cav.full()))
    for bar, h in zip(bars, pop_n):
        bar.set_height(h)

    # ---- coherent reference
    n_mean = expect(n_op, rho_tot)
    alpha = np.sqrt(n_mean)
    pop_coh = np.real(np.diag(coherent(N, alpha).proj().full()))
    coh_line.set_ydata(pop_coh)

    # ---- population time markers (SEQUENCES!)
    t = tlist[frame]
    time_marker.set_xdata([t, t])
    dot_qu.set_data([t], [P_qu[frame]])
    dot_m.set_data([t], [P_mode[frame]])

    # ---- Wigner function (whole)
    W = wigners_whole[frame]
    im.set_data(W)

    # ---- Wigner function (project 0)
    W2 = wigners_project_0[frame]
    im2.set_data(W2)

    # ---- Wigner function (project 1)
    W3 = wigners_project_1[frame]
    im3.set_data(W3)

    # ---- dynamic titles
    title_text.set_text(f"Time evolution of the system (t = {t:.2f} ns)")
    ax1.set_title(f"Phonon-number distribution (t = {t:.0f} ns)")
    ax3.set_title(f"Cavity Wigner function (t = {t:.0f} ns)")
    ax4.set_title(fr"Proj. $\vert 0 \rangle$ (t = {t:.0f} ns)")
    ax5.set_title(fr"Proj. $\vert 1 \rangle$ (t = {t:.0f} ns)")




# =================================================================== #
# ====== Full function: compute data, create figure and create animation
# =================================================================== #

def animation_launch__1tr_1ph(sObj, xvec, launch_setup = True, packs = None, filename = 'ani_test.mp4', fps = 10, skip_indeces = 1, n_workers = -4, verbose_joblib = 5, 
                              wigner_color_max_fixed = True, independent_color_bars = False, symmetric_color_bars = True):

    '''
    The main entry point for generating and saving the animation video.

    Functionality:
        - Determines the frames to render based on `skip_indeces`.
        - Conditional Setup:
            - If `launch_setup=True`, runs the full data computation and figure creation pipeline.
            - If `launch_setup=False`, expects `packs` (data and artists) to be provided.
        - Instantiates `matplotlib.animation.FuncAnimation` with the `animation_update_graphs` callback.
        - Configures the `ffmpeg` writer and saves the animation to the specified filename.

    Input:
        - sObj, xvec: Simulation context.
        - launch_setup: Boolean, controls whether to run calculation/figure generation.
        - packs: Tuple `(data_pack, artists_pack)`, required if `launch_setup=False`.
        - filename, fps: Output video configuration.
        - skip_indeces: Integer, step size for frame sampling (e.g., 2 skips every other frame).
        - n_workers, verbose_joblib: Passed to setup if launch_setup=True.
        - wigner_color_max_fixed, independent_color_bars, symmetric_color_bars: Passed to setup if launch_setup=True.
    '''

    psi_t = sObj.output.states
    tlist = sObj.par['tList']
    n_frames = len(tlist)
    frame_indices_for_animator = range(0, n_frames, skip_indeces) # get one frame every "skip_indeces"

    n_op = avrg_n_phonon_m(sObj = sObj, ph_index_m = 0)

    if launch_setup:

        # =========== Step 1. Compute all necessary data
        data_pack = animation_compute_all_data(sObj = sObj, xvec = xvec, n_workers = n_workers, verbose_joblib = verbose_joblib)

        # =========== Step 2. Create the figure and layout
        artists_pack = animation_create_initial_figure(sObj = sObj, xvec = xvec, data_pack = data_pack, 
                                                       wigner_color_max_fixed = wigner_color_max_fixed, 
                                                       independent_color_bars = independent_color_bars, 
                                                       symmetric_color_bars = symmetric_color_bars)
    
    else:
        if not packs:
            raise TypeError("Requested to not launch setup but no setup packs passed in 'packs' argument")
        else: 
            data_pack, artists_pack = packs

    fig_anim = artists_pack[0]
    # =========== Step 3. Construct the animation and save it
    ani = FuncAnimation(
        fig_anim,
        animation_update_graphs,
        frames=frame_indices_for_animator,
        interval=1,
        blit=False,
        # To pass arguments to update function:
        fargs=(data_pack, artists_pack, sObj, n_op)
    )

    def simple_callback(current_frame, total_frames):
        print(f"Saving frame {current_frame}/{total_frames}", end="\r")

    ani.save(filename = filename, writer="ffmpeg", fps=fps, progress_callback=simple_callback)

    plt.show()



# =================================================================== #
# ====== How to launch an animation?
# =================================================================== #

# Option 1: first setup the stage and compute all data, then separately run the animation builder
'''
sObj = sim_test
xvec = xvec = np.linspace(-5, 5, 150)
# Launch setup and data calculations
packs = animation_full_setup(sObj, xvec, n_workers = -4, verbose_joblib = 5)
# Launch animation builder
animation_launch__1tr_1ph(sObj = sObj, xvec = xvec, launch_setup = False, packs = packs, filename = 'file_name', fps = 10)

# Option 2: Run the setup and animation builder all together

sObj = sim_test
xvec = xvec = np.linspace(-5, 5, 150)
# Launch setup and calculations and animation builder together
animation_launch__1tr_1ph(sObj = sObj, xvec = xvec, launch_setup = True, filename = 'file_name', fps = 10)
''';