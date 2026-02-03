import numpy as np
from qutip import *
from joblib import Parallel, delayed
import os
import cv2
import glob
import shutil
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from .observables_helper import *
from .animation_series_helper import *



### Wrapper for joblib defined:
def wrapper_render_one_frame(frame, data_pack_single_frame, args, folder_name = 'animation_frames', 
                            wigner_color_max_fixed = True, wigner_maxes_pack = None):
    
    '''
            A standalone worker function designed to render a single timestamp of the simulation 
            into a PNG file. It handles the visualization of the quantum state (population 
            bars, dynamics trajectories, and Wigner functions).

        Functionality:
            - Switches the Matplotlib backend to 'Agg' to avoid GUI conflicts in parallel threads.
            - Unpacks the specific quantum data (density matrices, expectations) for the current frame.
            - Initializes the figure and a GridSpec layout (2 rows, 4 columns).
            - Plots the Phonon number distribution (bar chart) and Coherent state comparison.
            - Plots the time-evolution trajectories (line chart) and updates the current time marker.
            - Plots three Wigner function heatmaps: Full state, Projected|0>, and Projected|1>.
            - Applies global colorbar limits if 'wigner_color_max_fixed' is True to prevent flickering.
            - Saves the figure to disk using a zero-padded filename (e.g., "0000015.png").
            - Explicitly closes the figure to prevent memory leaks during batch processing.

        Input:
            - frame (int): Index of the current time step.
            - data_pack_single_frame (tuple): (psi, P_qu_t, P_mode_t, wigner_whole, wigner_proj_0, wigner_proj_1).
            - args (dict): Shared simulation constants (tlist, N, xvec).
            - folder_name (str): Directory path for saving the output image.
            - wigner_color_max_fixed (bool): Flag to enforce consistent color scaling across frames.
            - wigner_maxes_pack (tuple): (max_val, min_val) tuple for normalization.

        Returns:
            - filepath (str): The path to the generated PNG file.
        '''

    plt.switch_backend('Agg')
    # We must take the data corresponding to this one frame. 
    # Then, create the figure and plot this data
    # Finally, save the figure with the number of the frame in the name

    tlist = args['tlist']
    N = args['N']
    xvec = args['xvec']
    P_qu = args['P_qu']
    P_mode = args['P_mode']

    (psi, P_qu_t, P_mode_t, wigner_whole, wigner_project_0, wigner_project_1) = data_pack_single_frame

    rho_tot = psi
    rho_cav = psi.ptrace(1)
    n_op = num(N)

    #====== 1. Creating the figure and layout...

    # Create the figure
    fig_anim = plt.figure(figsize=(16, 9))
    title_text = fig_anim.suptitle(f"Time evolution of the system (t = {tlist[frame]:.2f} ns)", fontsize=16, animated=True)

    # Create a grid layout (2 rows, 4 columns, hspace and wspace adds spaces between panels)
    gs = gridspec.GridSpec(2, 4, hspace=0.4, wspace=0.4)


    #====== 2. Creating the Phonon n distribution axis and setting it up...

    # Create the axis (subplot) in the 1st row, 1st and 2nd cols of grid layout gs
    ax1 = fig_anim.add_subplot(gs[0, 0:2]) 
    # Create the bars for a bar chart ( initialized at 0 all bars with np.zeros(N) )
    pop_n = np.real(np.diag(rho_cav.full()))
    bars = ax1.bar(np.arange(N), pop_n, width=0.6, alpha=0.7)
    # Create the line for the coherent state, also initialized at 0
    n_mean = expect(n_op, rho_cav)
    alpha = np.sqrt(n_mean)
    pop_coh = np.real(np.diag(coherent(N, alpha).proj().full()))
    coh_line, = ax1.plot(np.arange(N), pop_coh, 'o-', lw=2, color='red')

    ax1.set_xlim(-0.5, N - 0.5)
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("Phonon number n")
    ax1.set_ylabel("Population")
    ax1.set_title(f"Phonon-number distribution (t = {tlist[frame]:.0f} ns)")
    ax1.legend(["Coherent state", "Driven cavity"])


    #====== 3 Creating the qubit and mode avrg occupation axis...

    # Create the axis (subplot) in the 1st row, 3rd and 4th cols of grid layout gs
    ax2 = fig_anim.add_subplot(gs[0, 2:4])
    # Plot in the axis the time evolution of qubit and mode average occupation (static rails).
    ax2.plot(tlist, P_qu, lw=3, color='red', label='Transmon')
    ax2.plot(tlist, P_mode, lw=3, color='blue', label='Mode')
    # Create the moving markers along these rails, intialized at initial value and a vertical line
    time_marker = ax2.axvline(tlist[frame], ls='--', lw=1.3, color='black')
    dot_qu, = ax2.plot([tlist[frame]], [P_qu_t], 'o', color='red')
    dot_m, = ax2.plot([tlist[frame]], [P_mode_t], 'o', color='blue')

    ax2.set_xlabel("Time (ns)")
    ax2.set_ylabel("Average occupation")
    ax2.set_title("Population dynamics")
    ax2.legend()


    #====== 4 Compute the wigner function (t=0) for the full mode state and plot them

    # Create the axis for the phonon mode total state wigner function. (2nd row, cols 1 and 2)
    ax3 = fig_anim.add_subplot(gs[1, 0:2])
    # Get the first wigner function 
    W0 = wigner_whole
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
    ax3.set_title(f"Cavity Wigner function (t = {tlist[frame]:.0f} ns)")


    #====== 5 Compute the wigner function for the projected |0>_q part of the mode state

    # Create the axis for the phonon mode projected state on |0><0|_q. (2nd row, cols 1 and 2)
    # This is the state of the mode after measuring the qubit and obtaining |0> (a projection), 
    # which is useful to know the entangled part of the mode state to this qubit state.
    ax4 = fig_anim.add_subplot(gs[1, 2])
    # Get the first wigner function 
    W0p0 = wigner_project_0
    # Plot the wigner function usimg imshow
    im2 = ax4.imshow(W0p0, extent=[xvec[0], xvec[-1], xvec[0], xvec[-1]], 
                    origin="lower", cmap="RdBu_r", aspect="equal")

    # Add colorbar, colorbar label, axes labels and title to the subplot
    cbar2 = fig_anim.colorbar(im2, ax=ax4)
    cbar2.set_label("Wigner function")
    ax4.set_xlabel("x")
    ax4.set_ylabel("p")
    ax4.set_title(fr"Proj. $\vert 0 \rangle (t = {tlist[frame]:.0f} ns)$")


    #====== 6 Compute the wigner function for the projected |1>_q part of the mode state

    # Create the axis for the phonon mode projected state on |1><1|_q. (2nd row, cols 1 and 2)
    # This is the state of the mode after measuring the qubit and obtaining |0> (a projection), 
    # which is useful to know the entangled part of the mode state to this qubit state.
    ax5 = fig_anim.add_subplot(gs[1, 3])
    # Get the first wigner function 
    W0p1 = wigner_project_1
    # Plot the wigner function usimg imshow
    im3 = ax5.imshow(W0p1, extent=[xvec[0], xvec[-1], xvec[0], xvec[-1]], 
                    origin="lower", cmap="RdBu_r", aspect="equal")

    # Add colorbar, colorbar label, axes labels and title to the subplot
    cbar3 = fig_anim.colorbar(im3, ax=ax5)
    cbar3.set_label("Wigner function")
    ax5.set_xlabel("x")
    ax5.set_ylabel("p")
    ax5.set_title(fr"Proj. $\vert 1 \rangle (t = {tlist[frame]:.0f} ns)$")
    # ax5.set_title(fr"Proj. $\vert 3 \rangle (t = {tlist[frame]:.0f} ns)$")


    #====== 7 (optional): Set the color limits for the wigner plots
    if wigner_color_max_fixed:
        (max_val_wigners_whole, max_val_wigners_project_0, max_val_wigners_project_1,
        min_val_wigners_whole, min_val_wigners_project_0, min_val_wigners_project_1) = wigner_maxes_pack

        im.set_clim(min_val_wigners_whole, max_val_wigners_whole)
        im2.set_clim(min_val_wigners_project_0, max_val_wigners_project_0)
        im3.set_clim(min_val_wigners_project_1, max_val_wigners_project_1)

    # ====== 8. Render and Save
    
    # Define output directory (make sure this exists before running the loop)
    output_folder = folder_name
    
    # Construct a zero-padded filename (e.g., frame_0001.png) for easy sorting/video creation
    filename = f"{frame:07d}.png"
    filepath = os.path.join(output_folder, filename)
    
    # Save the figure
    # bbox_inches='tight' removes excess white space
    # dpi=100 is usually sufficient for HD video, increase to 300 for print quality
    fig_anim.savefig(filepath, dpi=120) #, bbox_inches='tight') # tight may cause frames with different dimensions (size)
    
    # CRITICAL: Close the figure to free memory!
    plt.close(fig_anim)

    return filepath


### Tasks creation
def animation_parallel_full_setup(folder_name, sObj, xvec, skip_indeces = 1, 
                                  compute_data = True, precomputed_data_pack = None,
                                  wigner_color_max_fixed = True, independent_color_bars = False, symmetric_color_bars = True,
                                  n_workers = -4, verbose_joblib = 5):
    
    '''
            Prepares the simulation environment for parallel rendering. It calculates or retrieves 
            the necessary data and constructs a list of independent tasks.

        Functionality:
            - Extracts simulation parameters (time list, dimensions) from the simulation object (sObj).
            - Computes the Wigner functions for all frames (if compute_data=True) or loads precomputed data.
            - Scans the dataset to determine global maximum and minimum values for colorbar normalization.
            - Packages static arguments into a dictionary to minimize serialization overhead.
            - Iterates through the selected frames (applying 'skip_indeces') and wraps each frame's 
            data into a 'delayed' task for the worker function.

        Input:
            - folder_name (str): Destination for frames.
            - sObj (object): The simulation result object containing 'tList', 'psi', etc.
            - xvec (array): Grid points for Wigner function calculation.
            - skip_indeces (int): Step size for subsampling frames (e.g., render every 5th frame).
            - compute_data (bool): Whether to calculate Wigner functions now.
            - precomputed_data_pack (list): Existing data to use if compute_data is False.
            - wigner_color_max_fixed (bool): Whether to normalize colors globally.
            - independent_color_bars (bool): Whether subplots share the same color scale.
            - symmetric_color_bars (bool): Whether 0 is centered in the color map (RdBu).
            - n_workers (int): Number of cores for data computation.

        Returns:
            - tasks_for_joblib (list): A list of 'joblib.delayed' objects ready for execution.
    '''

    ### Setup everything and create all tasks for joblib 

    tlist = sObj.par['tList']
    n_frames = len(tlist)
    N = sObj.par['dim_p_ss0']

    frame_indices_for_animator = range(0, n_frames, skip_indeces)
    
    if compute_data:
        data_pack = animation_compute_all_data(sObj = sObj, xvec = xvec, n_workers = n_workers, verbose_joblib = verbose_joblib)
    elif precomputed_data_pack is not None:
        data_pack = precomputed_data_pack
    elif precomputed_data_pack is None:
        raise TypeError('Opted to not compute data ("compute_data = False") but no precomputed data pack provided in "precomputed_data_pack"')
        

    wigner_maxes_pack = animation_get_maxs_wigners( data_pack=data_pack, independent=independent_color_bars, 
                                                    symmetric = symmetric_color_bars)

    args = {}
    args['tlist'] = tlist
    args['N'] = N
    args['xvec'] = xvec
    args['P_qu'] = data_pack[1]
    args['P_mode'] = data_pack[2]

    tasks_for_joblib = []

    for frame in frame_indices_for_animator:
        data_pack_single_frame = (data_pack[0][frame], data_pack[1][frame], data_pack[2][frame],
                                data_pack[3][frame], data_pack[4][frame], data_pack[5][frame])
        #                       (psi,                  P_qu_t,              P_mode_t, 
        #                        wigner_whole,         wigner_project_0,    wigner_project_1)
        task = delayed(wrapper_render_one_frame)(
            frame = frame, data_pack_single_frame = data_pack_single_frame, args = args, 
            folder_name = folder_name, 
            wigner_color_max_fixed = wigner_color_max_fixed, 
            wigner_maxes_pack = wigner_maxes_pack)
        
        tasks_for_joblib.append(task)

    return tasks_for_joblib


### Tasks execution in parallel: render all frames and save them in the folder
def animation_parallel_render_all(tasks_for_joblib, folder_name = 'frames_folder', 
                                  n_workers = -4, verbose_joblib = 5):
    
    '''
    Description:
        Manages the filesystem and executes the rendering tasks in parallel processes.

    Functionality:
        - Checks if the output folder exists; if so, deletes and recreates it to ensure a clean slate.
        - Initializes the 'Parallel' executor with the specified number of workers.
        - Runs the list of tasks (tasks_for_joblib), distributing them across CPU cores.
        - Blocks execution until all frames have been rendered and saved.

    Input:
        - tasks_for_joblib (list): The prepared tasks from the setup function.
        - folder_name (str): Directory to clean and populate.
        - n_workers (int): Number of CPU cores to use (-4 means all cores minus 4).
        - verbose_joblib (int): Verbosity level for progress updates.

    Returns:
        - frames_paths (list): A list of strings containing the paths of all generated images.
    '''

    if os.path.exists(folder_name):
        # Optional: Delete folder to ensure no old frames mix with new ones
        shutil.rmtree(folder_name) 
        pass 
    os.makedirs(folder_name, exist_ok=True)

    print(f"Starting parallel rendering of all frames on {n_workers} cores...")

    with Parallel(n_jobs = n_workers, verbose = verbose_joblib) as parallel:
        frames_paths = parallel(tasks_for_joblib)
    
    print(f"Frames renderization finished.")

    return frames_paths


### Finally, create the video by stitching all frames together
def animation_parallel_create_video(folder_name, output_filename='simulation_video.mp4', fps=10):

    '''
    Description:
        Compiles the sequence of rendered PNG images into a standard MP4 video file using OpenCV.

    Functionality:
        - Retrieves all PNG files from the specified folder.
        - Sorts the file list alphanumerically (relying on zero-padded filenames for correct order).
        - Reads the first image to determine video dimensions (height/width).
        - Initializes a VideoWriter object, preferring the 'avc1' (H.264) codec.
        - Iterates through the sorted images, writing each frame to the video container.
        - Releases resources and performs cleanup.

    Input:
        - folder_name (str): Directory containing the source PNG frames.
        - output_filename (str): Name of the final video file.
        - fps (int): Frames Per Second for playback speed.

    Returns:
        - None: (Generates a video file on disk).
    '''
    
    # 1. Grab all .png files and sort them strictly
    images = sorted(glob.glob(os.path.join(folder_name, "*.png")))
    
    if not images:
        print(f"No images found in {folder_name}")
        return
    
    # 2. Read the first frame to get dimensions
    first_frame = cv2.imread(images[0])
    height, width, _ = first_frame.shape

    # 3. Define the Codec
    # 'avc1' = H.264 (High quality, compatible with everything)
    # If this fails, fallback to 'mp4v'
    try:
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
    except:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    # 4. Create the Writer
    video = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
    print(f"Stitching {len(images)} frames into '{output_filename}'...")

    for img_path in images:
        frame = cv2.imread(img_path)
        video.write(frame)

    video.release()
    cv2.destroyAllWindows()
    print("Video saved successfully!")

####### Full execution of renderization function
def animation_parallel_launch(video_filename, folder_name, sObj, xvec, skip_indeces = 1, fps=10,
                              compute_data = True, precomputed_data_pack = None, 
                              wigner_color_max_fixed = True, independent_color_bars = False, 
                              symmetric_color_bars = True,
                              n_workers = -4, verbose_joblib = 5):
    
    '''
    Description:
        The main "Orchestrator" function that manages the entire lifecycle of the 
        animation generation. It connects the data preparation, parallel rendering, 
        and video assembly stages into a single function call.

    Functionality:
        - Calls 'animation_parallel_full_setup' to prepare the job list. It passes 
          the 'compute_data' and 'precomputed_data_pack' flags to determine if 
          Wigner functions need to be calculated from scratch or loaded from memory.
        - Calls 'animation_parallel_render_all' to trigger the parallel execution 
          of the rendering tasks, generating the sequence of PNG frames.
        - Calls 'animation_parallel_create_video' to stitch the generated frames 
          into the final MP4 video file.

    Input:
        - video_filename (str): The name/path of the final output video.
        - folder_name (str): The temporary directory to store intermediate PNG frames.
        - sObj (object): The simulation object containing the results (rho, tlist).
        - xvec (array): The grid points for the Wigner function.
        - skip_indeces (int): The stride for frame selection (e.g., 1 renders every frame).
        - compute_data (bool): If True, forces calculation of quantum data.
        - precomputed_data_pack (list/tuple): Existing data to use if compute_data is False.
        - wigner_color_max_fixed (bool): If True, normalizes colors across the whole video.
        - independent_color_bars (bool): If True, scales each subplot independently.
        - symmetric_color_bars (bool): If True, centers the colormap at zero.
        - n_workers (int): Number of CPU cores for parallel processing.
        - verbose_joblib (int): Logging verbosity level.

    Returns:
        - None (Implicitly produces a video file at 'video_filename').
    '''

    # Launch setup and data calculations. This calculates all wigner functions and creates the rendering
    # tasks for joblib. It returns a list of tasks_for_joblib
    tasks_for_joblib = animation_parallel_full_setup(folder_name = folder_name, sObj = sObj, 
                                                    xvec = xvec, skip_indeces = skip_indeces, 
                                                    compute_data = compute_data, precomputed_data_pack = precomputed_data_pack,
                                                    wigner_color_max_fixed = wigner_color_max_fixed, 
                                                    independent_color_bars = independent_color_bars, 
                                                    symmetric_color_bars = symmetric_color_bars,
                                                    n_workers = n_workers, verbose_joblib = verbose_joblib)

    # Launch the frame rendering (renders all frames in parallel)
    frame_paths = animation_parallel_render_all(tasks_for_joblib = tasks_for_joblib, 
                                                folder_name = folder_name, 
                                                n_workers = n_workers, verbose_joblib = verbose_joblib)

    # Create the video from all the frames
    output_filename = video_filename
    animation_parallel_create_video(folder_name=folder_name, 
                                    output_filename=output_filename,
                                    fps = fps)
    
    return output_filename
