"""
Plot FO fluctuations during task
"""
import numpy as np
import matplotlib.pyplot as plt
import mne
import seaborn as sns
import pandas as pd

from config import (MRI_dir)
from settings_hmm_beta import (task, task_parameters)
from mne.stats import permutation_cluster_1samp_test
from scipy import stats as stats
from A_manuscript_results.plot_evoked_FOs_different_areas.get_mean_FO_path import get_mean_FO


# Read the subjects
df_subjects = pd.read_csv("subject_text_files/list_of_subjects.txt", names=["subject"])

# Set the colors
myColors = sns.color_palette("rocket_r", 4).as_hex()

# Read the parcels
aparc_sub_parcels = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# Set the labels we are interested in
labels = [
    'rostralmiddlefrontal_1-rh',
    'superiorfrontal_17-rh',
    'precentral_12-rh',
    'postcentral_8-rh',
    'superiorparietal_6-rh',
    'precentral_6-lh',
    'postcentral_6-lh',]

# Get the parcel objects and their respective index
parcels_interest = []
sens_ids = []

for parcel in labels:
    index = [1 if par.name == parcel else 0 for par in aparc_sub_parcels].index(1)
    parcels_interest.append(aparc_sub_parcels[index])
    sens_ids.append('sens' + str(index+1))


gamp_great_sum = get_mean_FO(df_subjects, labels, sens_ids)


####################################################################
#################### PLOTS AND STATISTICS ##########################
####################################################################

# Set the figure parameters here
plt.rcParams['font.size'] = 10
width_mm = 80 # width in mm
height_mm = 55 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4


###############################################################
# COMPARE ALL 4 STATES TO BL: ONLY SHIFT BASELINE TO THE ZERO #
###############################################################

# Plotting routine
fig, axes = plt.subplots( nrows=1, ncols=1, figsize=(width_in, height_in) )
t_ax = np.linspace(task_parameters[task]['epo_tmin'],task_parameters[task]['epo_tmax'],task_parameters[task]['n_of_tp'])

# Set the state you want to plot
state_idx = 3

# Other parameters
stat_bar_pos = 0
line_widths = [0.1,0.1,1,1,0.1,0.1,0.1]
line_styles = ['-','-','-','-','-',':',':']
aparc_colors_rh = sns.color_palette("rocket_r", 5).as_hex()
colors_rh_lh = [0,1,2,3,4,2,3]


curve_labels = ['RH frontal',
                'RH SMA',
                'RH pre-central',
                'RH post-central',
                'RH parietal',
                'LH pre-central',
                'LH post-central',
                ]

for area in range(0,len(labels)):

    # Take mean over the subjects
    area_data = np.mean(gamp_great_sum[labels[area]][:,:,state_idx],axis=0)
    
    # Plot different areas with different configurations
    if area > 4:
        axes.plot(t_ax,area_data, color=aparc_colors_rh[colors_rh_lh[area]],linewidth=1,linestyle=':',label=curve_labels[area])
    elif area > 1 or area < 4:
        axes.plot(t_ax,area_data, aparc_colors_rh[colors_rh_lh[area]],linewidth=1,label=curve_labels[area])
    else:
        axes.plot(t_ax,area_data, aparc_colors_rh[colors_rh_lh[area]],label=curve_labels[area],linewidth=0.1)
    
    # If right side precentral parcel, plot the baseline line
    if labels[area] =='precentral_12-rh':
        bl_mean = np.mean(gamp_great_sum[labels[area]][:,:,state_idx][:,0:task_parameters[task]['n_of_bl_tp']],axis=1)

    # Now do the statistics
    X = gamp_great_sum[labels[area]][:,:,state_idx] - bl_mean[:, np.newaxis]

    p_threshold = 0.001
    df = len(df_subjects) - 1 
    t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)

    T_obs, clusters, cluster_p_values, H0 = clu = permutation_cluster_1samp_test(
        X,
        n_jobs=None,
        threshold=t_threshold,
        buffer_size=None,
        verbose=True,
        seed = 93
    )

    if len(cluster_p_values)>0:
        for pi, p_val in enumerate(cluster_p_values):
            if p_val <= 0.001:
                cluster_positions = clusters[pi][0]
                axes.plot([t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]]],
                        [stat_bar_pos-0.01*area, stat_bar_pos-0.01*area],
                        color =  aparc_colors_rh[colors_rh_lh[area]],
                        linewidth=2,
                        linestyle=line_styles[area]
                        )

axes.set_xlim(-1,6)
axes.set_xlabel('Time (s)')
axes.set_ylabel('Occupancy')
axes.axvline(x=0,linestyle='--', color='black')
axes.axvline(x=2,linestyle='--', color='black')
axes.axhline(y=bl_mean,linestyle='--', color='gray')

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()

##################################################
# COMPARE LOW STATE TO ZERO: NOT SHIFTED TO ZERO #
##################################################

# Plotting routine
fig, axes = plt.subplots( nrows=1, ncols=1, figsize=(width_in, height_in) )
t_ax = np.linspace(task_parameters[task]['epo_tmin'],
                    task_parameters[task]['epo_tmax'],
                    task_parameters[task]['n_of_tp'])

# We look only low state in the pre-central area
state_idx = 2
area = 'precentral_12-rh'
aparc_colors_rh = sns.color_palette("rocket_r", 4).as_hex()

# Take the data
area_data = np.mean(gamp_great_sum[area][:,:,state_idx],axis=0)
axes.plot(t_ax,area_data, aparc_colors_rh[state_idx],linewidth=1)

# Do statistics
X = gamp_great_sum['precentral_12-rh'][:,:,state_idx]

p_threshold = 0.001
df = len(df_subjects) - 1  # degrees of freedom for the test
t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)

T_obs, clusters, cluster_p_values, H0 = clu = permutation_cluster_1samp_test(
    X,
    n_jobs=None,
    threshold=t_threshold,
    buffer_size=None,
    verbose=True,
    seed = 93
)

if len(cluster_p_values)>0:
    for pi, p_val in enumerate(cluster_p_values):
        if p_val <= 0.001:
            cluster_positions = clusters[pi][0]
            axes.axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.2, color='grey')

axes.set_xlim(-1,6)
axes.set_xlabel('Time (s)')
axes.set_ylabel('Occupancy')
axes.axvline(x=0,linestyle='--', color='black')
axes.axvline(x=2,linestyle='--', color='black')
axes.axhline(y=bl_mean,linestyle='--', color='gray')

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


###############################################################
# COMPARE THE DIFFERENCE BETWEEN NORMALIZED LOW AND HIGH BETA #
###############################################################

# Plotting routine
fig, axes = plt.subplots( nrows=1, ncols=1, figsize=(width_in, height_in) )
t_ax = np.linspace(task_parameters[task]['epo_tmin'],
                    task_parameters[task]['epo_tmax'],
                    task_parameters[task]['n_of_tp'])

# Set the area wr are interested in
area = 'precentral_12-rh'

X_both = []

# Loop over states
for state_idx in [0,1,2,3]:
    
    area_data = np.mean(gamp_great_sum[area][:,:,state_idx],axis=0)
    bl_mean = np.mean(area_data[0:task_parameters[task]['n_of_tp']])
    
    curve_plot = (area_data-bl_mean)/ bl_mean

    axes.plot(t_ax,curve_plot, color=aparc_colors_rh[state_idx],linewidth=1)

    if state_idx == 0 or state_idx == 2:
        subs_state_data = gamp_great_sum[area][:,:,state_idx]
        sub_bl_mean = np.mean(gamp_great_sum[area][:,:,state_idx][:,0:task_parameters[task]['n_of_tp']],axis=1)
        append_data = (subs_state_data - sub_bl_mean[:, np.newaxis]) / sub_bl_mean[:,np.newaxis]
        X_both.append(append_data)

# Take the difference between state 1 and state 3
X = X_both[0]- X_both[1]

p_threshold = 0.001
df = len(df_subjects) - 1  # degrees of freedom for the test
t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)

# Now let's actually do the clustering.
T_obs, clusters, cluster_p_values, H0 = clu = permutation_cluster_1samp_test(
    X,
    n_jobs=None,
    threshold=t_threshold,
    buffer_size=None,
    verbose=True,
    seed = 93
)

if len(cluster_p_values)>0:
    for pi, p_val in enumerate(cluster_p_values):
        if p_val <= 0.001:
            cluster_positions = clusters[pi][0]
            axes.axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.2, color='grey')


axes.set_xlim(-1,6)
axes.set_xlabel('Time (s)')
axes.set_ylabel('Occupancy')
axes.axvline(x=0,linestyle='--', color='black')
axes.axvline(x=2,linestyle='--', color='black')
axes.axhline(y=0,linestyle='--', color='gray')

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()
