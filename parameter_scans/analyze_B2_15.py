import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib as mpl

import matplotlib.lines as mlines
from skimage.measure import label, regionprops
from skimage.filters import threshold_otsu
from sklearn.metrics import euclidean_distances
from scipy.ndimage import distance_transform_edt
from skimage.feature import peak_local_max

mpl.use('Agg')

import sys
sys.path.append('../..')

import nonlocalpdesolver as nlpde
import h5py 

############# Analysis of B2_15

#### we extract for each timepoint the number of peaks

#### NEW, we save the density field for selected time points, in case we want to plot them later
#### new new, only save also these in the processed data csv file. Makes it faster

timepoints_to_save = [15*60, 19*60, 100*60, 1000*60]

##### where things are stored

output_data_folder = 'data/'
output_figure_folder = 'figures/'

##### read parameter values from file
run_number = 'B2_15c'
param_number = int(sys.argv[1])

if len(sys.argv)>2 and sys.argv[2]=='rerun':
    rerun_pars = pd.read_csv(f"params_rerun_{run_number}.csv")
    param_number = int(rerun_pars.iloc[param_number].values[0])


Nruns = int(pd.read_csv('params_{}.csv'.format(run_number)).iloc[param_number]['Nruns'])

### save all observations
new_rows = []

############### Load the HDF 5 file
with h5py.File(output_data_folder + 'data_{}_{}.hdf5'.format(run_number,param_number), 'a') as f:
    iterations_saved = len(f.keys())
    if iterations_saved<Nruns:
        print("Not all iterations in data {}, par {}".format(run_number, param_number))
    for run_iteration in range(iterations_saved):
        #### load dataset
        g = f["simulationdata_{}_par{}_run{}".format(run_number, param_number, run_iteration)]
        x = g['x']
        y = g['y']
        t = g['t']
        dt = np.diff(t)[0]
        
        frames_tosave = []
        for savetime in timepoints_to_save:
            j=0
            while abs(t[j]-savetime) > dt/2 and j<len(t)-1: ## find the closest
                j+=1
            frames_tosave.append(j)

        dom_mask = np.array(g['domain_mask'])
        dx = g.attrs['L']/g.attrs['N']
        dy=dx ### could be an issue later if we have different x and y resolution

        ntimepoints = len(g['t'])
        for j in frames_tosave:
            u = g['u'][j].copy()
            u[~dom_mask] = np.nan

            ##### keep the relevant observations
            ### save the density!

            current_obs = [run_iteration, t[j], np.nanmean(u)]


            ##### peak detection on the density field
            uz = u.copy()
            uz[np.isnan(u)] = 0
            threshold_intensity = threshold_otsu(u[~np.isnan(u)])
            peak_indices_u = peak_local_max(uz, min_distance=15, threshold_abs=threshold_intensity)


            #### thresholded image and distance transform
            ub = (u>threshold_intensity).astype(float)
            

            ##### peaks from region labeling
            u_labeled = label(ub)

            rp = regionprops(u_labeled)


            # get rid of the smallest spots
            threshold_area = 0.15*7000*0.6919 ### micron!

            spots_to_keep = []
            for reg in rp:
                if reg['area']*dx**2 > threshold_area:
                    spots_to_keep.append(reg)

            peak_indices_r = np.array([reg['centroid'] for reg in spots_to_keep]).astype(int)

            ##### keep the statistics
            npeaks_r = len(spots_to_keep)
            total_area = np.sum([r['area'] for r in spots_to_keep])* dx**2 ### important: scale area to units!
            total_cells_in_spots = np.nansum(u * (u_labeled>0))*dx**2

            #### keep cells in largest spot specifically
            area_largest = 0
            cells_in_largest = np.nan
            label_largest = 0
            for reg in spots_to_keep:
                if reg['area']*dx**2 > area_largest:
                    area_largest = reg['area']*dx**2
                    cells_in_largest = np.nansum(u * (u_labeled==reg['label']))*dx**2
                    label_largest = reg['label']

            current_obs.extend([total_area,total_cells_in_spots, area_largest, cells_in_largest])



            ############ distance transform
            distances = distance_transform_edt(ub)
            peak_indices_d = peak_local_max(distances, min_distance=15)

            for peaki in [peak_indices_u, peak_indices_r, peak_indices_d]:
                npeaks = len(peaki)
                if npeaks==0:
                    avg_dist_to_closest=np.nan
                else:

                    peak_coords = np.array([ [x[xi, yi], y[xi, yi]] for xi,yi in peaki])          

                    dists = euclidean_distances(peak_coords)

                    if npeaks>1:                
                        avg_dist_to_closest = np.mean( [dists[k, np.argsort(dists[k])[1]] for k in range(dists.shape[0])])
                    else:
                        avg_dist_to_closest = np.nan
                current_obs.extend([npeaks, avg_dist_to_closest])

            new_rows.append(current_obs)

            #### make plot at selected time point
            fig, axes = plt.subplots(1,2, figsize=(8,4))

            # density profile on the left
            p=axes[0].pcolormesh(x, y, u)
            fig.colorbar(p)
            # thresholded image on the right
            axes[1].pcolormesh(x, y, ub)

            ### indicate largest spot etc. on the right
            axes[1].contour(x, y, u_labeled==label_largest, colors='r')
            axes[1].set_title("Cells in largest/Cells total {:.3f}".format(cells_in_largest/ (np.nansum(u)*dx*dy)))

            ### add peaks to image on the left
            for peaki, color in zip([peak_indices_u, peak_indices_r, peak_indices_d], ['r', 'k', 'b']):
                peak_coords = np.array([ [x[xi, yi], y[xi, yi]] for xi,yi in peaki])
                if len(peaki)>0:        
                    dists = euclidean_distances(peak_coords)
                
                    for k in range(dists.shape[0]):
                        xp, yp = peak_coords[k]
                    
                        axes[0].plot(xp, yp, 'o', color=color)
                        if dists.shape[0]>1:
                            closest = np.argsort(dists[k])[1]
                            xxx, yyy = zip(peak_coords[k], peak_coords[closest])
                            axes[0].plot(xxx,yyy, 'k')
            #### add legend
            legend_handles = [mlines.Line2D([], [], linestyle='none', marker='o', color=ccc) for ccc in ['r', 'k', 'b']]
            legend_labels = ['peaks of density','peaks from region props','peaks via distance transform']
            axes[0].legend(legend_handles, legend_labels)
            fig.suptitle("{} parnumber {} run {}, time {}".format(run_number,param_number,run_iteration, t[j]))
            fig.savefig(output_figure_folder + 'finalstate_withpeaks_{}_par{}_run{}_frame{}.png'.format(run_number, param_number, run_iteration, j))

        ##################### keep the selected frames
        with h5py.File(output_data_folder + 'data_selectedframes_{}_{}.hdf5'.format(run_number,param_number), 'a') as fff:
            gg = fff.create_group("simulationdata_{}_par{}_run{}".format(run_number, param_number, run_iteration))
            gg.create_dataset('x', data=x)
            gg.create_dataset('y', data=y)
            gg.create_dataset('domain_mask', data=g['domain_mask'])

            gg.create_dataset('u', data=g['u'][frames_tosave])
            gg.create_dataset('t', data=t[frames_tosave])
            #### attach metadata to the group too
            gg.attrs.update(g.attrs)

#### keep pandas dataframe
df = pd.DataFrame(new_rows, columns=['iteration','time', 'rho_avg', 'total_area', 'total_cells_in_spots', 'area_largest','cells_in_largest', 'npeak_u', 'avg_dist_to_closest_u', 'npeaks_r', 'avg_dist_to_closest_r', 'npeaks_d', 'avg_dist_to_closest_d'])
df['par_number'] = param_number

df.to_csv(output_data_folder+f'processeddata_{run_number}_{param_number}.csv')
