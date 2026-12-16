"""
Count the transitions over the task and plot them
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

from functions_make_characteristics import SLT_per_event
from config import fname, MRI_dir
from settings_hmm_beta import (state_mapping, task, task_parameters, job_id, session, lag)
from mne.stats import permutation_cluster_1samp_test
from scipy import stats as stats

# Read the subjects
df_subjects = pd.read_csv(parent_dir + "/subject_text_files/list_of_subjects.txt", names=["subject"])

# Sorted mapping
sorted_map = sorted(state_mapping.items(), key=lambda x: x[1])

# Aparc_sub parcellation
parcellation = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# Collect the transitions here
all_states_dict = np.zeros((len(df_subjects),len(parcellation),4, 4, task_parameters[task]['n_of_tp']))

for i, row in df_subjects.iterrows():
    subject = row["subject"]
    print(subject)

    hmm_dual_path = fname.hmm_dual(
        subject = subject,
        ses = session,
        job_id = job_id,
        task = task)

    if os.path.exists(hmm_dual_path):
        
        # Load the dual model
        hmm_dual_dict = scipy.io.loadmat( hmm_dual_path )
        length = len(hmm_dual_dict["output"]["sens1"][0][0]["viterbi"][0][0])
        
        for parcel_i in range(0,len(parcellation)):
            # Make the sensor id and take the viterbi-path
            sens_id = "sens" + str(parcel_i + 1)
            vmap_sens = hmm_dual_dict["output"][sens_id][0][0]["viterbi"][0][0]
            vmap_sens = np.squeeze(vmap_sens)[:]

            # Cut first and last epoch away
            vmap_sens = vmap_sens[(task_parameters[task]['n_of_tp']-lag):-(task_parameters[task]['n_of_tp']-lag)]
            n_of_epochs = int(len(vmap_sens)/task_parameters[task]['n_of_tp'])
            
            # Make the sequences
            state_seq, idx_seq = SLT_per_event(vmap_sens)

            for state_seq_i in range(0,len(state_seq)-1):
                state_from = state_seq[state_seq_i]
                state_to = state_seq[state_seq_i+1]

                change_time = idx_seq[state_seq_i][-1]%task_parameters[task]['n_of_tp']

                all_states_dict[i,parcel_i,state_from-1,state_to-1,change_time] += 1
            
            all_states_dict[i,parcel_i,:,:,:] /= n_of_epochs

# Pick only the interesting areas
labels = ['precentral_12-rh',]

label_indices = []

for lab in labels:
    index = [1 if par.name == lab else 0 for par in parcellation].index(1)
    label_indices.append(index)
    parcels_interest = parcellation[index]

transition_matrix = {}

for lab_i, label in enumerate(labels):
    transition_matrix[label] =  all_states_dict[:,label_indices[lab_i],:,:,:]


##############################################
# Plotting routine - STACKED PLOT FROM
##############################################
# Set the figure parameters here
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 1
width_mm = 300 # width in mm
height_mm = 150 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

fig, axes = plt.subplots( nrows=3, ncols=4, figsize=(width_in, height_in) )
line_colors = sns.color_palette("rocket_r", 4).as_hex()
region_interest = 'precentral_12-rh'

# Define sliding window parameters
window_length = 20 # in time points
overlap = 5 # in timepoints

starts = np.arange(0, task_parameters[task]['n_of_tp'] - window_length, (window_length-overlap))  # Start positions
ends = starts + window_length  # Calculate end positions
box_indices = list(zip(starts, ends))
box_bl = 13

# Make the FROM plot
for from_s in range(0,4):
    axes[0,from_s].set_title('FROM: ' + sorted_map[from_s][0])

    from_to_counts = transition_matrix[region_interest][:,from_s,:,:]
    subject_counts = np.zeros((len(df_subjects),4,len(box_indices)))

    for lhi, (l_i, h_i) in enumerate(box_indices):
        transitions_sec = np.sum(from_to_counts[:,:,l_i:h_i],axis=2) / window_length
        subject_counts[:,:,lhi] = transitions_sec
        
    t_ax = np.linspace(task_parameters[task]['epo_tmin'],task_parameters[task]['epo_tmax'],len(box_indices))

    axes[0,from_s].stackplot(t_ax, np.mean(subject_counts,axis=0), colors = line_colors, alpha = 0.9,baseline='zero')
    axes[0,from_s].axvline(x=0, color='black', linestyle='--' )
    axes[0,from_s].axvline(x=2, color='black', linestyle='--')
    axes[0,from_s].set_xlim(-1,6)
    axes[0,from_s].set_ylim(0,0.012)
    axes[0,from_s].grid()

# Make the TO plot
for to_s in range(0,4):
    axes[1,to_s].set_title('TO: ' + sorted_map[to_s][0])

    from_to_counts = transition_matrix[region_interest][:,:,to_s,:]
    subject_counts = np.zeros((len(df_subjects),4,len(box_indices)))

    for lhi, (l_i, h_i) in enumerate(box_indices):
        transitions_sec = np.sum(from_to_counts[:,:,l_i:h_i],axis=2) / window_length
        subject_counts[:,:,lhi] = transitions_sec
    
    axes[1,to_s].stackplot(t_ax, np.mean(subject_counts,axis=0), colors = line_colors, alpha = 0.9,baseline='zero')
    axes[1,to_s].axvline(x=0, color='black', linestyle='--' )
    axes[1,to_s].axvline(x=2, color='black', linestyle='--')
    axes[1,to_s].set_xlim(-1,6)
    axes[1,to_s].set_ylim(0,0.012)
    axes[1,to_s].grid()


# Make the direction plot with statistics
for from_to_s in range(0,4):
    
    from_to_counts = transition_matrix[region_interest][:,from_to_s,:,:]
    subject_counts = np.zeros((len(df_subjects),4,len(box_indices)))

    to_from_counts = transition_matrix[region_interest][:,:,from_to_s,:]
    subject_counts_to = np.zeros((len(df_subjects),4,len(box_indices)))

    for lhi, (l_i, h_i) in enumerate(box_indices):
        transitions_sec = np.sum(from_to_counts[:,:,l_i:h_i],axis=2) / window_length
        subject_counts[:,:,lhi] = transitions_sec

        transitions_sec_to = np.sum(to_from_counts[:,:,l_i:h_i],axis=2) / window_length
        subject_counts_to[:,:,lhi] = transitions_sec_to
    
    # Difference between to and from state transitions
    subtracted_to_from = subject_counts_to -subject_counts

    subtract_mean = np.mean(subtracted_to_from,axis=0)

    subtracted_neg = np.where(subtract_mean <= 0, subtract_mean, 0)
    subtracted_pos = np.where(subtract_mean >= 0, subtract_mean, 0)

    # make the statistics
    p_threshold = 0.05
    df = len(df_subjects) - 1  # degrees of freedom for the test
    t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)

    for stat_i in range(0,4):
        if stat_i != from_to_s:
            stat_X = subtracted_to_from[:,stat_i,:]

            T_obs, clusters, cluster_p_values, H0 = clu = permutation_cluster_1samp_test(
                stat_X,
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
                        axes[2,from_to_s].axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.5, color=line_colors[stat_i])

    axes[2,from_to_s].stackplot(t_ax, subtracted_neg, colors = line_colors, alpha = 0.9,baseline='zero')
    axes[2,from_to_s].stackplot(t_ax, subtracted_pos, colors = line_colors, alpha = 0.9,baseline='zero')
    
    
    axes[2,from_to_s].axvline(x=0, color='black', linestyle='--' )
    axes[2,from_to_s].axvline(x=2, color='black', linestyle='--')
    axes[2,from_to_s].set_xlim(-1,6)
    axes[2,from_to_s].set_ylim(-0.005,0.005)
    axes[2,from_to_s].grid()

fig.tight_layout()
fig.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/FIG4_transitions/transitions_task_leftmotor.svg')
plt.show()