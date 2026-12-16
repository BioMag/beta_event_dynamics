"""
Plot rate fluctuations during task, using sliding window
"""
import numpy as np
import scipy
import pandas as pd
import os
import scipy
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import mne

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(parent_dir)

from config import fname, MRI_dir
from functions_make_characteristics import SLT_per_event
from settings_hmm_beta import (state_mapping, lag, task, task_parameters, job_id, session, sfreq)
from mne.stats import permutation_cluster_1samp_test
from scipy import stats as stats


# Load the subjects
df_subjects = pd.read_csv(parent_dir + "/subject_text_files/list_of_subjects.txt", names=["subject"])

# Sorted mapping
sorted_map = sorted(state_mapping.items(), key=lambda x: x[1])
myColors = sns.color_palette("rocket_r", 4).as_hex()

# Aparc_sub parcellation
parcels = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# Make empty dictionary for state characteristics
all_states_disp = np.zeros((len(df_subjects),4,len(parcels),task_parameters[task]['n_of_tp']))

for i, row in df_subjects.iterrows():
    subject = row["subject"]
    print(subject)

    hmm_dual_path = fname.hmm_dual(
        subject = subject,
        ses = session,
        job_id = job_id,
        task = task)

    if os.path.exists(hmm_dual_path):
        # Load the hmm dual
        hmm_dual_dict = scipy.io.loadmat( hmm_dual_path )
        length = len(hmm_dual_dict["output"]["sens1"][0][0]["viterbi"][0][0])
        
        for parcel_i in range(0,len(parcels)):
            # Make the sensor id and take the viterbi-path
            sens_id = "sens" + str(parcel_i + 1)
            vmap_sens = hmm_dual_dict["output"][sens_id][0][0]["viterbi"][0][0]
            vmap_sens = np.squeeze(vmap_sens)[:]

            # Make the sequences
            state_seq, idx_seq = SLT_per_event(vmap_sens)

            waiting_times = np.zeros((4,2,len(vmap_sens)))

            for seq_i, present_state in enumerate(state_seq):
                t_i = idx_seq[seq_i][0]

                next_i = next((k for k, x in enumerate(state_seq[seq_i+1:], seq_i+1) if x == present_state), None)
                prev_i = next((k for k in range(seq_i-1, -1, -1) if state_seq[k] == present_state), None)

                # Time to the next and previous
                if next_i is not None and prev_i is not None:
                    waiting_times[present_state-1,0,t_i] = idx_seq[next_i][0] - t_i
                    waiting_times[present_state-1,1,t_i] = t_i - idx_seq[prev_i][0]

                    #print(idx_seq[next_i][0]-t_i)
                    #print('waiting time to next')
                    #print(idx_seq[next_i][0] - t_i)

            # Cut first and last epoch away
            waiting_times = waiting_times[:,:,(task_parameters[task]['n_of_tp']-lag):-(task_parameters[task]['n_of_tp']-lag)]
            n_of_epochs = int(waiting_times.shape[2]/task_parameters[task]['n_of_tp'])

            waiting_times_epo = waiting_times.reshape((4,2,n_of_epochs,task_parameters[task]['n_of_tp']))
            
            mean_waiting_time_nz = np.ma.masked_equal(waiting_times_epo, 0).mean(axis=2).filled(0)

            inst_disp = np.nan_to_num( 2*np.abs(mean_waiting_time_nz[:,0,:]-mean_waiting_time_nz[:,1,:])
                                        /(mean_waiting_time_nz[:,0,:]+mean_waiting_time_nz[:,1,:]), nan=0)

            all_states_disp[i, :, parcel_i, :] = inst_disp

######################################
### PLOT MOVING AVERAGE WITH STATS ###
######################################

# Post and precentral labels from right and left
labels = [
    'precentral_12-rh',]

parcels_interest = []
parcels_interest_idx = []

for parcel in labels:
    index = [1 if par.name == parcel else 0 for par in parcels].index(1)
    parcels_interest.append(parcels[index])
    parcels_interest_idx.append(index)

# Moving rate plot
window_length = 20 # in time points
overlap = 5 # in timepoints
scaling_factor = (sfreq/window_length)

starts = np.arange(0, task_parameters[task]['n_of_tp'] - window_length, (window_length-overlap))  # Start positions
ends = starts + window_length  # Calculate end positions
box_indices = list(zip(starts, ends))
box_bl = 13 # Number of windows in the baseline

t_ax = np.linspace(task_parameters[task]['epo_tmin'],task_parameters[task]['epo_tmax'],len(box_indices))

aparc_colors_rh = sns.color_palette("rocket_r", len(labels)).as_hex()

# Set the figure parameters here
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 0.5
width_mm = 80 # width in mm
height_mm = 55 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

curve_labels = [
    'RH pre-central',]


for disp_i in range(0,4):
    for parcel_i, parc in enumerate(parcels_interest):
        fig, axes = plt.subplots(ncols=1, nrows=1,figsize=(width_in,height_in))
        df_bxplt = pd.DataFrame(columns=['time','disp','state'])

        subject_normed = np.zeros((len(df_subjects),len(box_indices)))
        
        for lhi, (l_i, h_i) in enumerate(box_indices):
            state_disp_list = all_states_disp[:,disp_i,parcels_interest_idx[parcel_i],l_i:h_i]

            masked_arr = np.ma.masked_equal(state_disp_list, 0)  # Mask zeros
            disp_nonzeromean = np.ma.mean(masked_arr, axis=1)

            subject_normed[:,lhi] = disp_nonzeromean

            for disp_sub in disp_nonzeromean:
                df_bxplt.loc[len(df_bxplt)] = [t_ax[lhi], disp_sub, disp_i]


        df_bxplt['disp'] = df_bxplt['disp'].apply(lambda x: np.nan if np.ma.is_masked(x) else x)
        df_bxplt = df_bxplt.dropna(subset=['disp'])

        # Calculate mean and standard error per time
        grouped = df_bxplt.groupby('time')['disp']
        mean_vals = grouped.mean()
        sem_vals = grouped.sem()
        time_vals = mean_vals.index

        # Plot all individual points
        axes.scatter(df_bxplt['time'].values,
                df_bxplt['disp'].values,
                color='gray', alpha=0.2, s=2)
    
        # Plot means
        axes.plot(time_vals, mean_vals, color=aparc_colors_rh[parcel_i], label = curve_labels[parcel_i])
        #axes.plot(t_ax, np.mean(subject_normed,axis=0), color=aparc_colors_rh[parcel_i], label = curve_labels[parcel_i])
        axes.fill_between(time_vals, mean_vals+sem_vals, mean_vals-sem_vals, color=aparc_colors_rh[parcel_i], alpha=0.4)

        # Add vertical lines
        axes.axvline(x=0, color='black', linestyle='--' )
        axes.axvline(x=2, color='black', linestyle='--')

        axes.grid()
        axes.set_xlim(-1,6)
        axes.set_ylim(0,2)
    
        # Make the statistics
        subject_normed_mean = np.mean(subject_normed[:,0:box_bl],axis=1)
        X = subject_normed - subject_normed_mean[:, np.newaxis]

        p_threshold = 0.05
        df = len(df_subjects) - 1  # degrees of freedom for the test
        t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)

        # Now let's actually do the clustering. This can take a long time...
        print("Clustering.")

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
                    axes.axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.5, color='grey')

             
        plt.legend()
        plt.show()


#############################################
###   PLOT AVERAGE X PREVIOUS WITH STATS  ###
#############################################

# Post and precentral labels from right and left
labels = [
    'precentral_12-rh',]

parcels_interest = []
parcels_interest_idx = []

for parcel in labels:
    index = [1 if par.name == parcel else 0 for par in parcels].index(1)
    parcels_interest.append(parcels[index])
    parcels_interest_idx.append(index)

# Number of previous used in average
n_of_previous = 5 # in time points

t_ax = np.linspace(task_parameters[task]['epo_tmin'],task_parameters[task]['epo_tmax'],task_parameters[task]['n_of_tp'])

aparc_colors_rh = sns.color_palette("rocket_r", len(labels)).as_hex()
low_high_colors = sns.color_palette("rocket_r", 4).as_hex()

# Set the figure parameters here
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 0.5
width_mm = 80 # width in mm
height_mm = 55 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

curve_labels = [
    'RH pre-central',]

fig_low_high, axes_lh = plt.subplots(ncols=1, nrows=1,figsize=(width_in,height_in))
subject_mean_prev_high = np.zeros((len(df_subjects),task_parameters[task]['n_of_tp']))

for disp_i in range(0,4):
    for parcel_i, parc in enumerate(parcels_interest):
        fig, axes = plt.subplots(ncols=1, nrows=1,figsize=(width_in,height_in))
        df_bxplt = pd.DataFrame(columns=['subject','time','disp','state'])
        df_bxplt_scatter = pd.DataFrame(columns=['subject','time','disp','state'])
        
        subject_mean_prev = np.zeros((len(df_subjects),task_parameters[task]['n_of_tp']))
            
        for sub_j, row in df_subjects.iterrows():
            subject = row["subject"]
            subject_disps = state_disp_list = all_states_disp[sub_j,disp_i,parcels_interest_idx[parcel_i],:]

            for n_tp in range(0,task_parameters[task]['n_of_tp']):
                if n_tp > n_of_previous:
                    prev_x = subject_disps[np.flatnonzero(subject_disps != 0)[:np.searchsorted(np.flatnonzero(subject_disps != 0), n_tp, side='left')]][-n_of_previous:]
                    if len(prev_x)==5:
                        #print(prev_x)
                        subject_mean_prev[sub_j,n_tp] = np.mean(prev_x)
                        df_bxplt.loc[len(df_bxplt)] = [subject, t_ax[n_tp], np.mean(prev_x), disp_i]

                        if len(df_bxplt)>1:
                            if bool(df_bxplt.loc[len(df_bxplt)-2]['disp'] != np.mean(prev_x)):
                                df_bxplt_scatter.loc[len(df_bxplt_scatter)] = [subject, t_ax[n_tp], np.mean(prev_x), disp_i]
                        

        df_bxplt['disp'] = df_bxplt['disp'].apply(lambda x: np.nan if np.ma.is_masked(x) else x)
        df_bxplt = df_bxplt.dropna(subset=['disp'])

        # Calculate mean and standard error per time
        grouped = df_bxplt.groupby('time')['disp']
        mean_vals = grouped.mean()
        sem_vals = grouped.sem()
        time_vals = mean_vals.index

        # Plot all individual points
        # If in different DF
        df_bxplt_scatter['disp'] = df_bxplt_scatter['disp'].apply(lambda x: np.nan if np.ma.is_masked(x) else x)
        df_bxplt_scatter = df_bxplt_scatter.dropna(subset=['disp'])

        axes.scatter(df_bxplt_scatter['time'].values,
                df_bxplt_scatter['disp'].values,
                color='gray', alpha=0.1, s=2)
    
        # Plot means
        axes.plot(time_vals, mean_vals, color=aparc_colors_rh[parcel_i], label = curve_labels[parcel_i])
        axes.fill_between(time_vals, mean_vals+sem_vals, mean_vals-sem_vals, color=aparc_colors_rh[parcel_i], alpha=0.4)

        if disp_i == 0 or disp_i==2:
            axes_lh.plot(time_vals, mean_vals, color=low_high_colors[disp_i], label = curve_labels[parcel_i])
            axes_lh.fill_between(time_vals, mean_vals+sem_vals, mean_vals-sem_vals, color=low_high_colors[disp_i], alpha=0.4)

        # Add vertical lines
        axes.axvline(x=0, color='black', linestyle='--' )
        axes.axvline(x=2, color='black', linestyle='--')

        axes.grid()
        axes.set_xlim(-1,6)
        axes.set_ylim(0,2.5)
    
        # Make the statistics
        masked_bl = np.ma.masked_equal(subject_mean_prev[:,0:200], 0)
        subject_normed_mean = np.ma.mean(masked_bl,axis=1)
        X = subject_mean_prev - subject_normed_mean[:, np.newaxis]

        p_threshold = 0.05
        df = len(df_subjects) - 1  # degrees of freedom for the test
        t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)

        # Now let's actually do the clustering. This can take a long time...
        print("Clustering.")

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
                    axes.axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.5, color='grey')

        if disp_i == 0:
            subject_mean_prev_high = subject_mean_prev

            if len(cluster_p_values)>0:
                for pi, p_val in enumerate(cluster_p_values):
                    if p_val <= 0.001:
                        cluster_positions = clusters[pi][0]
                        axes_lh.axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.5, color='grey')
            
        if disp_i==2:
            X = subject_mean_prev - subject_mean_prev_high

            p_threshold = 0.05
            df = len(df_subjects) - 1  # degrees of freedom for the test
            t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)

            # Now let's actually do the clustering. This can take a long time...
            print("Clustering.")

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
                        axes_lh.axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.5, color='grey')

            # Add vertical lines
            axes_lh.axvline(x=0, color='black', linestyle='--' )
            axes_lh.axvline(x=2, color='black', linestyle='--')

            axes_lh.grid()
            axes_lh.set_xlim(-1,6)
            axes_lh.set_ylim(0,2.5)

    save_name = ['high', 'gamma', 'low', 'bl']
    fig.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/additional_figures/dispersion/dispersion_5tpmean_'+save_name[disp_i]+'.svg')
#fig_low_high.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/additional_figures/dispersion/dispersion_5tpmean_low_high.svg')
                           
plt.legend()
plt.show()