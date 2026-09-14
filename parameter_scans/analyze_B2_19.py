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
from skimage.morphology import opening
from skimage.filters import gaussian
from skimage.filters import rank
from skimage.morphology import disk as mdisk
from scipy.ndimage import uniform_filter


mpl.use('Agg')

import sys
sys.path.append('../..')
sys.path.append('../../..')

import nonlocalpdesolver as nlpde
import nlpde_utils as pdu
import h5py 

############# Analysis of B2_11

#### we extract for each timepoint the number of peaks

#### NEW, we save the density field for selected time points, in case we want to plot them later

timepoints_to_save = [10*60,15*60,19*60]

##### where things are stored

output_data_folder = 'data/'
output_figure_folder = 'figures/'

##### read parameter values from file
run_number = 'B2_19b'
param_number = int(sys.argv[1])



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
        R = 250
        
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
        for j in range(ntimepoints):
            u = g['u'][j].copy()
            u[~dom_mask] = np.nan

            ##### keep the relevant observations
            ### save the density!

            current_obs = [run_iteration, t[j], np.nanmean(u)]

            ########## Difference score
            xc = np.nansum(u*x)/np.nansum(u) ## center of mass
            yc = np.nansum(u*y)/np.nansum(u)

            x0,y0, = g.attrs['L']/2, g.attrs['L']/2 #### middle of the domain

            # slope of the splitting line
            a = - (xc-x0)/(yc-y0)
            half_mask = y > a*(x-x0) + y0 ### positions above the splitting line
            dscore = abs(np.nansum( u[half_mask])- np.nansum(u[~half_mask]) ) / np.nansum(u)

            current_obs.append(dscore)

            ### Bessel score
            #### need to give cropped
            row_min = np.min(np.nonzero(~np.isnan(u))[0])
            row_max = np.max(np.nonzero(~np.isnan(u))[0])

            col_min = np.min(np.nonzero(~np.isnan(u))[1])
            col_max = np.max(np.nonzero(~np.isnan(u))[1])

            M, N = 15,10
            X=pdu.getcoeffs_ls(x[row_min:row_max+1, col_min:col_max+1],y[row_min:row_max+1, col_min:col_max+1],u[row_min:row_max+1, col_min:col_max+1],M, N,  normalized=1)
            df,df2= pdu.coeffs_todataframe(X, M ,N)
            rdata = df.groupby(['m', 'n'])['coef'].agg(lambda x: np.sqrt(np.sum(x**2)))
            ##### Power in the n=1, m=0, m=1 (middle spot and polarized spot)
            pow_in_lowest = rdata.loc[(0, 1)]**2 + rdata.loc[(1, 1)]**2
            pow_total = np.sum(rdata**2) + np.nanmean(u)**2

            polescore_bessel = pow_in_lowest/pow_total
            current_obs.append(polescore_bessel)

            ##### peak detection on the density field
            uz = u.copy()
            uz[np.isnan(u)] = 0
            u_filtered = uniform_filter(uz,3)

            threshold_intensity = g.attrs['K']/2 ####threshold_otsu(u_filtered[~np.isnan(u)])
            exclude_radius = R/20 #### don't keep peaks too close to the boundary of the domain


            peak_indices_u = peak_local_max(u_filtered, min_distance=15, threshold_abs=threshold_intensity)

            #### thresholded image and distance transform
            ub = (u_filtered>threshold_intensity).astype(float)
            ##### process the image to remove small objs etc.
            ulo = opening(ub, mdisk(3))
        
            ##### peaks from region labeling
            u_labeled = label(ulo)

            rp = regionprops(u_labeled, intensity_image = u_filtered)
            peak_indices_r = np.array([reg['centroid'] for reg in rp]).astype(int)

            ############ distance transform
            distances = distance_transform_edt(ub)
            peak_indices_d = peak_local_max(distances, min_distance=15)

            #### exclude peaks that are too close
            peaks_to_keep_u = []
            peaks_to_keep_r = []
            peaks_to_keep_d = []

            for orig_peaks, keep_peaks in zip([peak_indices_u, peak_indices_r, peak_indices_d], [peaks_to_keep_u, peaks_to_keep_r, peaks_to_keep_d]):
                for xi, yi in orig_peaks:
                    xp = x[int(xi), int(yi)]
                    yp = y[int(xi), int(yi)]
                    if (xp-x0)**2 + (yp-y0)**2 < (R-exclude_radius)**2:
                        keep_peaks.append((xi, yi))
                    

            ##### for the three peak detection types; keep number and also the average distance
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

            ##### keep the statistics from the segmented spots
            regions_to_keep = []
            for reg in rp:
                xi = int(reg['centroid'][0])
                yi = int(reg['centroid'][1])
                xp, yp = x[xi,yi], y[xi,yi]
                if (xp-x0)**2 + (yp-y0)**2 < (R-exclude_radius)**2:
                    regions_to_keep.append(reg)
            
            total_area = np.sum([r['area'] for r in regions_to_keep])* dx**2 ### important: scale area to units!
            total_cells_in_spots = np.sum( [r['mean_intensity']*r['area'] for r in regions_to_keep])*dx**2

            #### keep cells in largest spot specifically
            area_largest = 0
            cells_in_largest = np.nan
            label_largest=0
            for reg in regions_to_keep:
                if reg['area']*dx**2 > area_largest:
                    area_largest = reg['area']*dx**2
                    cells_in_largest = reg['area']*reg['mean_intensity']*dx**2
                    label_largest = reg['label']

            current_obs.extend([total_area,total_cells_in_spots, area_largest, cells_in_largest])

            new_rows.append(current_obs)

            #### make plot at selected time point
            if j in frames_tosave:
                fig, axes = plt.subplots(1,4, figsize=(12,4))

                # density profile on the left
                p=axes[0].pcolormesh(x, y, u, vmin=0, vmax=g.attrs['K'])
                fig.colorbar(p)
                ## low-order Bessel reconstruction
                rr = np.sqrt((y-y0)**2 + (x-x0)**2)
                thth = np.arctan2(y-y0, x-x0)
                df_lowmodes = df.query("(m==0 | m==1) & n==1")
                urec = np.nanmean(u)+pdu.reconstruct(rr/R, thth, df_lowmodes.set_index(['m', 'n','t']).to_dict()['coef'], normalized=True)
                urec[rr>R]=np.nan
                axes[1].pcolormesh(x, y, urec)
                axes[1].set_title(f'Besselscore: {polescore_bessel:.2f}')

                # thresholded image
                axes[2].pcolormesh(x, y, ub)

                ### indicate largest spot etc. on the right
                axes[2].contour(x, y, u_labeled==label_largest, colors='r')
                axes[2].set_title("Cells in largest/Cells total {:.3f}".format(cells_in_largest/ (np.nansum(u)*dx*dy)))

                #### distance transform
                axes[3].pcolormesh(x, y, distances)


                ### add peaks to the respective images

                for peaki_all, peaki_k, ax in zip([peak_indices_u, peak_indices_r, peak_indices_d], \
                                                            [peaks_to_keep_u, peaks_to_keep_r, peaks_to_keep_d], \
                                                            axes[[0,2,3]]):
                    ######### draw all
                    for xi,yi in peaki_all:
                        xp, yp = x[xi, yi], y[xi, yi]
                        ax.plot(xp, yp, 'or')
                    #### draw only those that were kept
                    for xi,yi in peaki_k:
                        xp, yp = x[xi, yi], y[xi, yi]
                        ax.plot(xp, yp, 'ok')
                    ### draw links to closest other
                    peak_coords = np.array([ [x[xi, yi], y[xi, yi]] for xi,yi in peaki_k])
                    if len(peak_coords)>0:        
                        dists = euclidean_distances(peak_coords)
                        
                        for k in range(dists.shape[0]):
                            if dists.shape[0]>1:
                                closest = np.argsort(dists[k])[1]
                                xxx, yyy = zip(peak_coords[k], peak_coords[closest])
                                ax.plot(xxx,yyy, 'k')
               

                fig.suptitle("{} parnumber {} run {}, R {}, time {}".format(run_number,param_number,run_iteration,R, t[j]))
                fig.savefig(output_figure_folder + 'finalstate_withpeaks_{}_par{}_run{}_frame{}.png'.format(run_number, param_number, run_iteration, j))
                plt.close()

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
df = pd.DataFrame(new_rows, columns=['iteration','time', 'rho_avg', 'dscore', 'besselscore', 'npeaks_u', 'avg_dist_to_closest_u', 'npeaks_r', 'avg_dist_to_closest_r', 'npeaks_d', 'avg_dist_to_closest_d', 'total_spot_area', 'total_cells_in_spots', 'area_largest_spot','cells_in_largest_spot'])
df['par_number'] = param_number

df.to_csv(output_data_folder+f'processeddata_{run_number}_{param_number}.csv')
