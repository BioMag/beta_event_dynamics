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
from settings_hmm_beta import (state_mapping, task, job_id, session)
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
all_states_dict = np.zeros((len(df_subjects),len(parcellation),4, 4))

for i, row in df_subjects.iterrows():
    subject = row["subject"]
    print(subject)

    hmm_dual_path = fname.hmm_dual(
        subject = subject,
        ses = session,
        job_id = job_id,
        task = task)

    if os.path.exists(hmm_dual_path):
        print('found dual')
        # Load the dual model
        hmm_dual_dict = scipy.io.loadmat( hmm_dual_path )
        length = len(hmm_dual_dict["output"]["sens1"][0][0]["viterbi"][0][0])
        
        for parcel_i in range(0,len(parcellation)):
            # Make the sensor id and take the viterbi-path
            sens_id = "sens" + str(parcel_i + 1)
            vmap_sens = hmm_dual_dict["output"][sens_id][0][0]["viterbi"][0][0]
            vmap_sens = np.squeeze(vmap_sens)[:]
            
            # Make the sequences
            state_seq, idx_seq = SLT_per_event(vmap_sens)

            for state_seq_i in range(0,len(state_seq)-1):
                state_from = state_seq[state_seq_i]
                state_to = state_seq[state_seq_i+1]

                all_states_dict[i,parcel_i,state_from-1,state_to-1] += 1

            all_states_dict[i,parcel_i,:,:] = all_states_dict[i,parcel_i,:,:]/len(vmap_sens)


# Pick only the interesting areas
labels = ['precentral_12-rh',]

label_indices = []

for lab in labels:
    index = [1 if par.name == lab else 0 for par in parcellation].index(1)
    label_indices.append(index)
    parcels_interest = parcellation[index]

transition_matrix = {}

for lab_i, label in enumerate(labels):
    transition_matrix[label] =  all_states_dict[:,label_indices[lab_i],:,:]


##############################################
# Plotting routine - STACKED PLOT FROM, TO, NET
##############################################
# Set the figure parameters here
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 1
width_mm = 100 # width in mm
height_mm = 150 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

fig, axes = plt.subplots( nrows=3, ncols=4, figsize=(width_in, height_in) )
line_colors = sns.color_palette("rocket_r", 4).as_hex()
region_interest = 'precentral_12-rh'

# Make the FROM plot
for from_s in range(0,4):
    axes[0,from_s].set_title('FROM: ' + sorted_map[from_s][0])

    from_to_counts = np.mean(transition_matrix[region_interest][:,from_s,:,], axis=0)
        
    axes[0,from_s].bar('A', from_to_counts[0], color = line_colors[0])
    axes[0,from_s].bar('A', from_to_counts[1], bottom=from_to_counts[0], color = line_colors[1])
    axes[0,from_s].bar('A', from_to_counts[2], bottom=from_to_counts[0]+from_to_counts[1], color = line_colors[2])
    axes[0,from_s].bar('A', from_to_counts[3], bottom=from_to_counts[0]+from_to_counts[1]+from_to_counts[2], color = line_colors[3])

    axes[0,from_s].set_ylim(0,0.012)
    #axes[0,from_s].grid()

# Make the TO plot
for to_s in range(0,4):
    axes[1,to_s].set_title('TO: ' + sorted_map[to_s][0])

    from_to_counts = np.mean(transition_matrix[region_interest][:,:,to_s,], axis=0)

    axes[1,to_s].bar('A', from_to_counts[0], color = line_colors[0])
    axes[1,to_s].bar('A', from_to_counts[1], bottom=from_to_counts[0], color = line_colors[1])
    axes[1,to_s].bar('A', from_to_counts[2], bottom=from_to_counts[0]+from_to_counts[1], color = line_colors[2])
    axes[1,to_s].bar('A', from_to_counts[3], bottom=from_to_counts[0]+from_to_counts[1]+from_to_counts[2], color = line_colors[3])

    axes[1,to_s].set_ylim(0,0.012)


# Make the direction plot with statistics
for from_to_s in range(0,4):
    
    from_to_counts =  transition_matrix[region_interest][:,from_to_s,:]
    to_from_counts = transition_matrix[region_interest][:,:,from_to_s]
    
    # Difference between to and from state transitions
    subtracted_to_from = to_from_counts - from_to_counts

    subtract_mean = np.mean(subtracted_to_from,axis=0)

    subtracted_neg = np.where(subtract_mean <= 0, subtract_mean, 0)
    subtracted_pos = np.where(subtract_mean >= 0, subtract_mean, 0)

    axes[2,from_to_s].bar('A', subtracted_neg[0], color = line_colors[0])
    axes[2,from_to_s].bar('A', subtracted_neg[1], bottom=subtracted_neg[0], color = line_colors[1])
    axes[2,from_to_s].bar('A', subtracted_neg[2], bottom=subtracted_neg[0]+subtracted_neg[1], color = line_colors[2])
    axes[2,from_to_s].bar('A', subtracted_neg[3], bottom=subtracted_neg[0]+subtracted_neg[1]+subtracted_neg[2], color = line_colors[3])

    axes[2,from_to_s].bar('A', subtracted_pos[0], color = line_colors[0])
    axes[2,from_to_s].bar('A', subtracted_pos[1], bottom=subtracted_pos[0], color = line_colors[1])
    axes[2,from_to_s].bar('A', subtracted_pos[2], bottom=subtracted_pos[0]+subtracted_pos[1], color = line_colors[2])
    axes[2,from_to_s].bar('A', subtracted_pos[3], bottom=subtracted_pos[0]+subtracted_pos[1]+subtracted_pos[2], color = line_colors[3])


    axes[2,from_to_s].set_ylim(-0.005,0.005)

fig.tight_layout()
fig.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/FIG4_transitions/transitions_restEO.svg')
plt.show()