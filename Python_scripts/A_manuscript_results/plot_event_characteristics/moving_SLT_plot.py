"""
Plot SLT fluctuations during task, using sliding window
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
from settings_hmm_beta import (state_mapping, lag, task, task_parameters, job_id, session)
from mne.stats import permutation_cluster_1samp_test
from scipy import stats as stats


# Load the subjects
df_subjects = pd.read_csv("subject_text_files/list_of_subjects.txt", names=["subject"])

# Sorted mapping
sorted_map = sorted(state_mapping.items(), key=lambda x: x[1])
myColors = sns.color_palette("rocket_r", 4).as_hex()

# Aparc_sub parcellation
parcels = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# Make empty dictionary for state characteristics
all_states_dict = {'s1':np.zeros((len(df_subjects),len(parcels),task_parameters[task]['n_of_tp'])),
                 's2':np.zeros((len(df_subjects),len(parcels),task_parameters[task]['n_of_tp'])),
                 's3':np.zeros((len(df_subjects),len(parcels),task_parameters[task]['n_of_tp'])),
                 's4':np.zeros((len(df_subjects),len(parcels),task_parameters[task]['n_of_tp'])),}

# Loop over subejcts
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
        
        # Loop over parcels
        for parcel_i in range(0,len(parcels)):
            # Make the sensor id and take the viterbi-path
            sens_id = "sens" + str(parcel_i + 1)
            vmap_sens = hmm_dual_dict["output"][sens_id][0][0]["viterbi"][0][0]
            vmap_sens = np.squeeze(vmap_sens)[:]

            # Cut first and last epoch away
            vmap_sens = vmap_sens[(task_parameters[task]['n_of_tp']-lag):-(task_parameters[task]['n_of_tp']-lag)]
            n_of_epochs = int(len(vmap_sens)/task_parameters[task]['n_of_tp'])

            # Make the sequences
            state_seq, idx_seq = SLT_per_event(vmap_sens)

            # Calculate the length of each index sequence
            idx_seq_len = [len(x_seq) for x_seq in idx_seq]

            s_seq_len = list(zip(state_seq,idx_seq_len))
            s1_lens = [slen[1] for slen in s_seq_len if slen[0] == 1]

            # Make empty dictionary for each time point
            SLTs_per_seq = {'s'+str(si): {'i'+str(ii):[] for ii in range(0,task_parameters[task]['n_of_tp'])} for si in range(1,5)}

            # Insert SLT value
            for i_seq, state in enumerate(state_seq):
                SLT_seq_ = (idx_seq[i_seq][-1]-idx_seq[i_seq][0])*5
                SLTs_per_seq['s'+str(state)]['i'+str(idx_seq[i_seq][0]%task_parameters[task]['n_of_tp'])].append( SLT_seq_)

            state_slt_dict = {'s1':np.zeros(task_parameters[task]['n_of_tp']),
                                's2':np.zeros(task_parameters[task]['n_of_tp']),
                                's3':np.zeros(task_parameters[task]['n_of_tp']),
                                's4':np.zeros(task_parameters[task]['n_of_tp'])}

            # Mean over the found SLT values
            for state in SLTs_per_seq:
                SLT_state = SLTs_per_seq[state]
                for tp_i,tp in enumerate(SLT_state):
                    tp_l = SLT_state[tp]
                    if tp_l:
                        state_slt_dict[state][tp_i] = np.mean(tp_l)

            # Add to the dictionary
            for state in SLTs_per_seq:
                all_states_dict[state][i,parcel_i,:] = state_slt_dict[state]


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

# Moving SLT plot
window_length = 20 # in time points
overlap = 5 # in timepoints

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

ylims = [(0,300),(-10,3000),(0,300),(0,300)]

for s_i, state_SLTs in enumerate(all_states_dict):
    for parcel_i, parc in enumerate(parcels_interest):
        fig, axes = plt.subplots(ncols=1, nrows=1,figsize=(width_in,height_in))

        df_bxplt = pd.DataFrame(columns=['time','SLT','state'])

        subject_normed = np.zeros((len(df_subjects),len(box_indices)))
        
        for lhi, (l_i, h_i) in enumerate(box_indices):
            state_SLT_list = all_states_dict[state_SLTs][:,parcels_interest_idx[parcel_i],l_i:h_i]
        
            masked_arr = np.ma.masked_equal(state_SLT_list, 0)  # Mask zeros
            SLT_nonzeromean = np.ma.mean(masked_arr, axis=1)

            subject_normed[:,lhi] = SLT_nonzeromean

            for SLT_sub in SLT_nonzeromean:
                df_bxplt.loc[len(df_bxplt)] = [t_ax[lhi], SLT_sub, state_SLTs]
                
        df_bxplt['SLT'] = df_bxplt['SLT'].apply(lambda x: np.nan if np.ma.is_masked(x) else x)
        df_bxplt = df_bxplt.dropna(subset=['SLT'])
        
        # Calculate mean and standard error per time
        grouped = df_bxplt.groupby('time')['SLT']
        mean_vals = grouped.mean()
        sem_vals = grouped.sem()
        time_vals = mean_vals.index

        # Plot all individual points
        axes.scatter(df_bxplt['time'].values,
                        df_bxplt['SLT'].values,
                    color='gray', alpha=0.2, s=2)
     
        # Plot means
        axes.plot(time_vals, mean_vals, color=aparc_colors_rh[parcel_i], label = curve_labels[parcel_i])
        axes.fill_between(time_vals, mean_vals+sem_vals, mean_vals-sem_vals, color=aparc_colors_rh[parcel_i], alpha=0.4)

        # Add vertical lines
        axes.axvline(x=0, color='black', linestyle='--' )
        axes.axvline(x=2, color='black', linestyle='--')

        axes.grid()
        axes.set_xlim(-1,6)
        axes.set_ylim(ylims[s_i][0],ylims[s_i][1])
        
        # Make the statistics   
        subject_normed_mean = np.mean(subject_normed[:,0:box_bl],axis=1)
        X = subject_normed - subject_normed_mean[:, np.newaxis]

        p_threshold = 0.05
        df = len(df_subjects) - 1  # degrees of freedom for the test
        t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)

        # Now let's actually do the clustering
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
                    axes.axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.3, color='grey')

        plt.legend()
        
plt.show()
        
