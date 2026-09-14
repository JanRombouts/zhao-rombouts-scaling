import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')

import sys
sys.path.append('../..')
sys.path.append("../../../")

import nonlocalpdesolver as nlpde

import h5py # for saving the data

from scipy.interpolate import griddata
import pickle
import matplotlib.patches as mpatches

##### where to put stuff

output_data_folder = 'data/'
output_figure_folder = 'figures/'


##### read parameter values from file
run_number = 'B2_15c'
param_number = int(sys.argv[1])
param_file = 'params_{}.csv'.format(run_number)
params_all =pd.read_csv(param_file)


if len(sys.argv)>2 and sys.argv[2]=='rerun':
    rerun_pars = pd.read_csv(f"params_rerun_{run_number}.csv")
    param_number =int(rerun_pars.iloc[param_number].values[0])

par = params_all.iloc[param_number] # parameters for this simulation

#### set up the solver
if par['g']==1:
    g = lambda x: np.exp(-x) # kernel function
elif par['g']==2:
    g = lambda x: 2*(x<1)
elif par['g']==3:
    g = lambda x: 4/np.sqrt(np.pi)*x*np.exp(-x**2)
else:
    print('not valid number for kernel function. ')

solver_2db = nlpde.Solver2DBoundary(D=par['D'], g=g, sigma=par['sigma'], \
                                    chi0=par['chi0'], K =par['K'], gb=g, \
                                    sigmab=par['sigmab'], chib=1) ### chib will be updated
                                    
### cut off for the kernel
R = np.min([par['sigma']*6, par['domain_radius']*2])
Rb = R

### embed  in a large square
L = 2*par['domain_radius'] + 1.1*R # total size of the square

# mask for the domain
dom_f = lambda x, y: (x-L/2)**2 + (y-L/2)**2 < par['domain_radius']**2

## discretization of space. Adapt to size?
N = int(np.max([50, L/2]))

solver_2db.prepsolve(dom_f, L, N, R, Rb)

# initial conditions will be sampled using the PCA expansion of initial density profiles for the large circular wells
with open("datafine_IC.pkl", 'rb') as f:
    dict_IC = pickle.load(f)


U = dict_IC['U']
S = dict_IC['S']
Vh = dict_IC['Vh']
rhoavgvals = dict_IC['rho_avg']
radius_large = 250 ### the radius of the wells that are used to sample the initial condition

modes_to_use = 20
xxx = dict_IC['x']
yyy = dict_IC['y']


Nruns = int(par['Nruns']) # allow for multiple runs with different (random) IC

for i in range(Nruns):
    ### sample coefficients for the PCA decomposition
    betav = np.zeros(modes_to_use)
    for j in range(len(betav)):
        betav[j] = np.mean(Vh[j]) + np.random.normal()*np.std(Vh[j])

    #### values
    u_sample = U[:, :modes_to_use]@np.diag(S[:modes_to_use])@betav
    ## in this run: the mean is fixed!
    rho_avg = par['rho0']

    ### now get it into the right shape of matrix
    us = np.zeros_like(xxx)
    rr = np.sqrt(xxx**2 + yyy**2)
    
    us[rr<=radius_large] = u_sample + rho_avg
    us[rr>radius_large] = 0
    us[us<0] = 0 ## get rid of negative numbers
    us[us>par['K']] = par['K'] ### get rid of larger than the carrying capacity

    ############# NOW crop a region from this initial profile and interpolate it to the solver's grid

    ### random midpoint to use for the crop
    blow = -(radius_large-par['domain_radius'])
    bhigh = radius_large-par['domain_radius']
    x0,y0 = np.random.random(size=2)*(bhigh-blow)+blow
    while x0**2 + y0**2 > (radius_large-par['domain_radius'])**2:
        x0,y0 = np.random.random(size=2)*(bhigh-blow)+blow

    ### interpolate the cropped region onto grid of the solver.
    ### careful with the shift of the x and y coordinates (data to interpolate is on -radius_large, radius_large and 
    ### the solver's grid goes from 0 to L with the disk in the middle. 
    pointsxy = (xxx.flatten()-x0+ L/2, yyy.flatten()-y0+ L/2)
    values = us.flatten()
    points_i = (solver_2db.xxx.flatten(), solver_2db.yyy.flatten())

    u0 = griddata(pointsxy, values, points_i, method='nearest').reshape(solver_2db.xxx.shape)

    #### now rescale such that the density is exactly rho0
    u0[~solver_2db.domain_mask]=0 # set zero outside of domain

    dx = solver_2db.xxx[0,1]-solver_2db.xxx[0,0]
    dy = solver_2db.yyy[1,0]-solver_2db.yyy[0,0]
    u0 = u0/np.sum(u0) * np.sum(solver_2db.domain_mask.astype(float)) * par['rho0']


    ### adapt chi_b to get the required betafactor
    u0[~solver_2db.domain_mask]=np.nan # set NaN outside of domain just for calculating the correct mean
    solver_2db.chib = par['beta_factor'] * np.nanmean(u0) * par['chi0']

    u0[~solver_2db.domain_mask]=0 # set zero outside of domain

    # do the time stepping
    T = 1000*60
    dt = 5*60 
    save_every = 1
    method = 'scipyRK45'
    upwinding=True
    solver_2db.solve(T=T, dt=dt, u0=u0, upwinding=upwinding, save_every=save_every, method=method)

    # save to file

    ## metadata as dictionary
    metadata = {}
    metadata.update(par) # save the parameters
    metadata.update({'N': N, 'R': R,  'Rb': Rb, 'L': L, 'T': T, 'dt': dt, 'save_every': save_every, 'method': method, 'upwinding': upwinding, 'run_number': run_number, 'parnumber': param_number})
    
    ##### only open the HDF5 file when writing out (us 'a' mode)
    with h5py.File(output_data_folder + 'data_{}_{}.hdf5'.format(run_number,param_number), 'a') as f:
        g = f.create_group("simulationdata_{}_par{}_run{}".format(run_number, param_number, i))
        data_u = g.create_dataset("u", data=solver_2db.uu)
        data_t = g.create_dataset("t", data=solver_2db.tt)
        data_x = g.create_dataset("x", data=solver_2db.xxx)
        data_y = g.create_dataset("y", data=solver_2db.yyy)
        data_domainmask = g.create_dataset("domain_mask", data=solver_2db.domain_mask)
        # add metadata
        g.attrs.update(metadata)
    
     
    # save a png with a) sampled IC on large well with crop circle indicated, b) IC on solvers grid c) final state
    fig, axes = plt.subplots(1, 3, figsize=(12,4))
    ###
    us_t = us.copy()
    us_t[rr>radius_large] = np.nan
    
    axes[0].pcolormesh(xxx, yyy, us_t, rasterized=True, vmin=0, vmax=par['K'])

    ### add circle
    cropped_circle = mpatches.Circle((x0, y0), par['domain_radius'], ec='r', fc='none')
    axes[0].add_artist(cropped_circle)

    u_init_t = u0.copy()
    u_init_t[~solver_2db.domain_mask] = np.nan
    axes[1].pcolormesh(solver_2db.xxx, solver_2db.yyy, u_init_t, rasterized=True, vmin=0, vmax=par['K'])
    ut=solver_2db.uu[-1, :, :].copy()
    ut[~solver_2db.domain_mask] = np.nan
    p=axes[2].pcolormesh(solver_2db.xxx, solver_2db.yyy, ut, rasterized=True, vmin=0, vmax=par['K'])

    fig.colorbar(p)
    # title split on two lines
    totp = len(par)
    t1 = ', '.join(["{}: {}".format(p,par[p]) for p in par.index[:totp//2]])
    t2 = ', '.join(["{}: {}".format(p,par[p]) for p in par.index[totp//2:]])
    fig.suptitle(t1 + '\n'+ t2)
    fig.savefig(output_figure_folder + 'finalstate_{}_par{}_run{}.png'.format(run_number, param_number, i))
