"""
Plot the significant spatio-temporal clusters of the evoked fractional occupancies
"""
import mne
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from config import (fname,MRI_dir)
from settings_hmm_beta import task


# Set plotting parameters
plt.rcParams['font.size'] = 10
width_mm = 100 # width in mm
height_mm = 60 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

# Load the clusters
stcs = []
for soi_i, state_of_int in enumerate(['state1','state2','state3','state4']):
    stc_cluster = mne.read_source_estimate(fname.stat_clust(state=state_of_int, task=task))
    stcs.append(stc_cluster)

# Read the csv into Pandas dataframe
csv_path = '/projects/HMM-beta/HMM_beta_sara/test_data/processed/spatial_clusters/cluster_times_'+ task +'.csv'
time_df = pd.read_csv(csv_path)

for soi_i, state_of_int in enumerate(['state1','state2','state3','state4']):
    state_stc = stcs[soi_i]
    stc_cluster_data = state_stc.data[:,1:]

    cluster_times = time_df.loc[time_df['state_index'] == soi_i+1].reset_index()

    # Loop over the clusters
    for i_r, row in cluster_times.iterrows():
        start_t = row['start_time']
        end_t = row['end_time']
        length = row['length']

        # Turn cluster values into percentages
        clust_i_data = (stc_cluster_data[:,i_r] / np.max(np.abs(stc_cluster_data[:,i_r])))

        # Check if the cluster is negative or positive
        if np.min(clust_i_data)<0:
            cmap = sns.color_palette("Blues", as_cmap=True)
            clust_i_data = np.abs(clust_i_data)
        else:
            cmap = sns.color_palette("YlOrBr", as_cmap=True)

        # Make stc of the percentage values
        stc_i = mne.SourceEstimate(clust_i_data,state_stc.vertices,tmin=0,tstep=1)

        # Get the maximum value in each hemisphere
        max_value_lh = stc_i.data[stc_i.get_peak(hemi='lh')[0], 0]
        max_value_rh = stc_i.data[len(stc_i.vertices[0])+stc_i.get_peak(hemi='rh')[0], 0]

        # Make the plot
        clim= {'kind': 'value' ,'lims':[0.6,0.8,1]}
        brain = stc_i.plot(subject='fsaverage',
            subjects_dir=MRI_dir,
            clim=clim,
            hemi='both',
            colormap=cmap,
            background='white',
            views='dorsal',
            colorbar=False,
            surface='smoothwm',
            transparent=True)

        screenshot = brain.screenshot()
        brain.close()

        nonwhite_pix = (screenshot != 255).any(-1)
        nonwhite_row = nonwhite_pix.any(1)
        nonwhite_col = nonwhite_pix.any(0)
        cropped_screenshot = screenshot[nonwhite_row][:, nonwhite_col]

        # Then create one figure for all plots (finally add boxplot from certain label)
        fig2, axes2 = plt.subplots(nrows=1, ncols=1, figsize=(10, 10))
                
        im1 = axes2.imshow(cropped_screenshot)
        axes2.imshow(cropped_screenshot)

        for r in [0,1]:
            axes2.spines['top'].set_visible(False)
            axes2.spines['right'].set_visible(False)
            axes2.spines['bottom'].set_visible(False)
            axes2.spines['left'].set_visible(False)
            axes2.tick_params(left=False, bottom=False)
            axes2.set_xticklabels([])
            axes2.set_yticklabels([])

        fig2.subplots_adjust(right=0.8)
        cbar_ax = fig2.add_axes([0.8, 0.25, 0.02, 0.5])
        cbar = mne.viz.plot_brain_colorbar(cbar_ax, clim,colormap=cmap)
        cbar.set_label('% of the cluster length')

        clust_text = str(np.round(start_t,2)).replace('.', '') + '-' + str(np.round(end_t,2)).replace('.', '')

plt.show()
