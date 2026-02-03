from qutip import *
from joblib import Parallel, delayed
from copy import deepcopy
import dill
from IPython.display import display


################################################################################
########################### Single simulation class ############################
################################################################################

class Single_sim:
    # =====================================================
    # Initialization with parameters dictionary "par"
    # =====================================================

    def __init__(self, par = None, obs = None, H = None, opts = None):
        # self._raw_par = deepcopy(par)

        self.par = {} #### Dimensions, system and driving parameters
        if par is not None:
            for key, value in par.items():
                if not callable(value):  # first assign non callable parameters
                    self.par[key] = value
        if par is not None:
            for key, value in par.items():
                if callable(value): # second, assign callable parameters (lambdas)
                    self.par[key] = value(self)

        self.obs = obs #### Observables dictionary to compute expected value during sim
        self.H = H #### Hamiltonian
        self.opts = opts #### Solver options

        self.output = None #### Result object returned from qutip solver

    '''
    This section is commented out, because it makes it impossible to pickle the object 
    for passing it to a joblib worker for example
    '''

    # # =====================================================
    # # Simulation execution options (background or normal)
    # # =====================================================

    # # Run mesolve in current cell and kernel (blocks notebook until finished)
    # def normal_run_mesolve(self): 
    #     Ham = self.H;    psi0 = self.par['psi0'];     tList = self.par['tList'];    e_ops = self.obs;    options = self.opts
    #     self.output = mesolve(Ham, psi0, tList, e_ops = e_ops, options = options)

    # # Run mesolve in new process in background (doesn't block notebook while runs)
    # def bg_run_simulation(self, executor_function = executor_bg_run_mesolve):

    #     global bg_sims_counter
    #     n = bg_sims_counter
    #     sObj = self

    #     # 1. Prepare the Data Package
    #     # Note: We copy parameters to a plain dict to avoid passing 'self' object to new process
    #     args = {'Ham' : sObj.H,
    #             'psi0' : sObj.par['psi0'],
    #             'tList' : sObj.par['tList'],
    #             'e_ops' : sObj.obs,
    #             'options' : sObj.opts
    #             }
        
    #     # 2. Create the Status Widget in the cell output to track when simulation finishes
    #     out_widget = widgets.Output(layout={'border': '1px solid orange'})
    #     display(out_widget)
    #     with out_widget:
    #         print(f"Simulation number {n} submitted to background process (do not plot the results until it finishes!)")

    #     # 3. Submit to the GLOBAL bg_executor the executor_function. 
    #     # The executor runs that executor_function in background
    #     # Note: We submit the TOP-LEVEL function, not a local one
    #     future = bg_executor.submit(executor_function, args)
    #     bg_sims_dict[f'Simulation {n}'] = future

    #     # 4. Define the Callback (What happens when it finishes). 
    #     # We want result saved to sim object and widget updated
    #     def on_simulation_done(f):
    #         with out_widget:
    #             try:
    #                 result = f.result() # Retrieve data
    #                 self.output = result # <--- ASSIGN TO SELF HERE
    #                 print(f"Simulation numer {n} finished! Result stored in Single_sim object")
    #             except Exception as e:
    #                 print(f"Error: {e}")
        
    #     # 5. Attach Callback to the future object
    #     future.add_done_callback(on_simulation_done)
    #     bg_sims_counter += 1
    #     # return future
            

    # # =====================================================
    # # Saving and loading the whole simulation object
    # # =====================================================

    # def save(self, file_name = 'sim_file.pkl'):
    #     with open(file_name, 'wb') as file:
    #         dill.dump(self, file)
    #         print(f'File "{file_name}" saved successfully')
    
    # @staticmethod
    # def load(file_name = 'sim_file.pkl'):
    #     with open(file_name, 'rb') as file:
    #         return dill.load(file)


    # =====================================================
    # Print the data (parameters, etc...) of the object
    # =====================================================

    def __str__(self):
        fval = lambda v: f"{v:.3e}" if isinstance(v, float) else str(v)
        def fmt(k, v):
            if k == 'tList': return f"[{v[0]:.2e} .. {v[-1]:.2e}, Steps={len(v)}]"
            if k == 'psi0':  return "(Initial State Object)"
            return fval(v)
        return (
            f"Single Sim Parameters:\n----------------------\n" + 
            "\n".join([f"  {k} = {fmt(k, v)}" for k, v in self.par.items()])
        )



################################################################################
########################## Multiple simulation class ###########################
################################################################################

class Multiple_sim:

    def __init__(self, varied_param_name, varied_param_values, default_params_dict):

        # First we "intialize" (run all the lambdas) of default_params_dict to be able to define the elements in varied_param_values that are lambdas
        # that use values in default_params_dict. We initialize it just using a Single_sim instance, that automatically runs all the lambdas.
        initialized_default_params = Single_sim(par = default_params_dict).par
        self.initialized_default_params = initialized_default_params

        if callable(varied_param_values):
            varied_param_values = varied_param_values(initialized_default_params)

        ### Important, vared_param_values MUST be a list, it should't be a numpy array or some methods (get_single_sim()) will fail.
        if not isinstance(varied_param_values, list):
            # This stops execution immediately and prevents the object from being created
            raise TypeError(f"varied_param_values must be a python list, but received {type(varied_param_values).__name__}.")

        # Creation of one Single_sim class object for each simulation (varied parameter value) with the varied parameter set to its corresponding value
        N_sims = len(varied_param_values)
        default_params_dict_copy = deepcopy(default_params_dict)

        self.single_sim_objs_list = [None] * N_sims
        self.varied_param_name = deepcopy(varied_param_name)
        self.varied_param_values = deepcopy(varied_param_values)
        self.N_sims = N_sims
        self.default_params = default_params_dict_copy

        for k in range(N_sims):
            self.single_sim_objs_list[k] = Single_sim(
                par={key : (default_params_dict_copy[key] if varied_param_name != key else varied_param_values[k])
                     for key in default_params_dict})
    
        # Observables dictionary to compute expected value during each sim
        self.obs = None
        # Hamiltonian
        self.H_function = None
        # Solver options
        self.opts = None

        # Complete result of all the simulations in a list of mesolve result objects
        self.results = None


    def run_multiple_sim (self, H_function = None, obs = None, opts = None, n_jobs_joblib = -4, verbose_joblib = 5):
        self.obs = (self.obs if obs is None else obs)
        self.H_function = (self.H_function if H_function is None else H_function)
        self.opts = (self.opts if opts is None else opts)

        # Create wraper function
        def run_single_sim(single_sObj, H_function, obs, opts):
            if self.H_function is None and H_function is None:
                raise ValueError("H_function must be provided to compute the Hamiltonian for each simulation")
            single_sObj.H = H_function(single_sObj)
            return mesolve(single_sObj.H, single_sObj.par['psi0'], single_sObj.par['tList'], e_ops = obs, options = opts)
        
        # Run all single simulations in parallel using joblib
        print(f"Distributing {self.N_sims} simulation tasks across selected cores...")
        tasks_for_joblib = [delayed(run_single_sim)(single_sObj = single_sObj,
                                                    H_function = self.H_function,  obs = self.obs,  opts = self.opts) 
                                                    for single_sObj in self.single_sim_objs_list]
        self.results = Parallel(n_jobs = n_jobs_joblib, verbose = verbose_joblib)(tasks_for_joblib)


    def get_single_sim(self, varied_parameter_value):
        if self.results is None:
            print('Simulation has not been run yet')
            return
        
        target = varied_parameter_value

        try:
            # Assuming self.varied_param_values is a standard Python list
            idx = self.varied_param_values.index(target)
        except ValueError:
            print(f"Error: Parameter value {target} not found in the simulation list.")
            return

        print(f'Extracting simulation idx = {idx} for parameter_value = {target}...')
        desired_sim_obj = self.single_sim_objs_list[idx]
        desired_sim_obj.output = self.results[idx]
        desired_sim_obj.obs = self.obs
        desired_sim_obj.opts = self.opts
        desired_sim_obj.H = self.H_function(desired_sim_obj)
        print(f'Extraction successful for parameter_value = {target}...')
        return desired_sim_obj


    def save(self, file_name = 'multiple_sim_file.pkl'):
        with open(file_name, 'wb') as file:
            dill.dump(self, file)
            # print(f'File "{file_name}" saved successfully')
    

    @staticmethod
    def load(file_name = 'sim_file.pkl'):
        with open(file_name, 'rb') as file:
            return dill.load(file)


    def __str__(self):
        fval = lambda v: f"{v:.3e}" if isinstance(v, float) else str(v)
        def fmt(k, v):
            if k == 'tList': return f"[{v[0]:.2e} .. {v[-1]:.2e}, Steps={len(v)}]"
            if k == 'psi0':  return "(Initial State Object)"
            return fval(v)
        start = fval(self.varied_param_values[0]) if self.N_sims > 0 else "N/A"
        end = fval(self.varied_param_values[-1]) if self.N_sims > 0 else "N/A"
        return (
            f"Multi Sim Sweep (Status: {'Completed' if self.results else 'Not Run'})\n"
            f"---------------------------------------------------\n"
            f"Varied: '{self.varied_param_name}' | Range: {start} -> {end} (Steps: {self.N_sims})\n\n"
            f"Default Parameters:\n" + 
            "\n".join([f"  {k} = {fmt(k, v)}" for k, v in self.initialized_default_params.items()])
        )