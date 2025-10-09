"""This saves coincidences between different areas in the aparc_sub parcellation.
    Coincidences during suppression and rebound are calculated separately here.
"""

import numpy as np
import pandas as pd
import os
import sys
import seaborn as sns
import mne
import pickle
import scipy

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))
sys.path.append(parent_dir)

from config import fname, MRI_dir, spacing
from settings_hmm_beta import (state_mapping, job_id, session, task_parameters, task, lag)

# Load the subjects
df_subjects = pd.read_csv("subject_text_files/list_of_subjects.txt", names=["subject"])

# Sorted mapping
sorted_map = sorted(state_mapping.items(), key=lambda x: x[1])
myColors = sns.color_palette("rocket_r", 4).as_hex()

# Aparc_sub parcellation
parcellation = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# Read the source space
fname_src = fname.src( subject='fsaverage', ses=session, spacing=spacing)
src = mne.read_source_spaces(fname_src)

# (n_of_subjects, suppression/rebound, from_parcel, to_parcel, shift)
all_states_dict = {'s1':np.zeros((len(df_subjects),2,len(parcellation),len(parcellation))),
                    's2':np.zeros((len(df_subjects),2,len(parcellation),len(parcellation))),
                    's3':np.zeros((len(df_subjects),2,len(parcellation),len(parcellation))),
                    's4':np.zeros((len(df_subjects),2,len(parcellation),len(parcellation)))}


time_indices = list(zip(np.linspace(task_parameters[task]['epo_tmin'],
                        task_parameters[task]['epo_tmax'],
                        task_parameters[task]['n_of_tp']),
                        np.linspace(0,task_parameters[task]['n_of_tp']-1,
                        task_parameters[task]['n_of_tp']).astype(int)))

# Take the suppression and rebound indices
SUP_ind = [tup[1] for tup in time_indices if 0 <= tup[0] <= 3]
REB_ind = [tup[1] for tup in time_indices if 3 < tup[0] <= 6]

# Loop over the subjects
for i, row in df_subjects.iterrows():
    subject = row["subject"]
    print(subject)

    hmm_dual_path = fname.hmm_dual(
        subject = subject,
        ses = session,
        job_id = job_id,
        task = task)

    if os.path.exists(hmm_dual_path):
        print("found dual")
        hmm_dual_dict = scipy.io.loadmat( hmm_dual_path )
        
        for state_interest in [1,2,3,4]:
            print('state of interest: ', str(state_interest))
            
            for seed_parc_i in range(0,len(parcellation)):

                vmap_seed = hmm_dual_dict["output"]['sens'+str(seed_parc_i+1)][0][0]["viterbi"][0][0]
                vmap_seed = np.squeeze(vmap_seed)[:]

                seed_viterbi = (vmap_seed == state_interest).astype(int)

                # Cut first and last epoch away
                seed_viterbi = seed_viterbi[(task_parameters[task]['n_of_tp']-lag):-(task_parameters[task]['n_of_tp']-lag)]
                n_of_epochs = len(seed_viterbi)/task_parameters[task]['n_of_tp']

                # Similarity sections should be taken between 0-3s/3-6s

                # SUP indices (0-3s -> 200-8)
                SUP_seed_section_indices = [np.array(SUP_ind)+(task_parameters[task]['n_of_tp']*i_epo) for i_epo in range(0,int(n_of_epochs))]
                # Now the epochs are in separate arrays -> concatenate those together
                SUP_seed_indices = np.hstack(SUP_seed_section_indices)
                SUP_viterbi = seed_viterbi[SUP_seed_indices]

                # REB indices
                REB_seed_section_indices = [np.array(REB_ind)+(task_parameters[task]['n_of_tp']*i_epo) for i_epo in range(0,int(n_of_epochs))]
                REB_seed_indices = np.hstack(REB_seed_section_indices)
                REB_viterbi = seed_viterbi[REB_seed_indices]

                sup_reb_indices = [SUP_seed_indices,REB_seed_indices]
                # Go through the rebound and suppression
                for sr_i, SUP_REB_vipath in enumerate([SUP_viterbi,REB_viterbi]):
                    
                    n_tp_viterbi = len(SUP_REB_vipath)

                    for target_parc_i in range(0,len(parcellation)):
                        # Make the sensor id and take the viterbi-path
                        vmap_targ = hmm_dual_dict["output"]["sens" + str(target_parc_i + 1)][0][0]["viterbi"][0][0]
                        vmap_targ = np.squeeze(vmap_targ)[:]

                        # Make the target viterbi path for certain state
                        target_viterbi = (vmap_targ == state_interest).astype(int)
                        target_viterbi = target_viterbi[(task_parameters[task]['n_of_tp']-lag):-(task_parameters[task]['n_of_tp']-lag)]

                        target_vi_SUBREB = target_viterbi[sup_reb_indices[sr_i]]

                        sum_viterbi = SUP_REB_vipath + target_vi_SUBREB
                        sum_viterbi = np.sum((sum_viterbi==2).astype(int))

                        jaccard_i = (sum_viterbi / n_tp_viterbi)

                        # (n_of_subjects, suppression/rebound, from_parcel, to_parcel, shift)
                        all_states_dict['s'+str(state_interest)][i,sr_i,seed_parc_i,target_parc_i] = jaccard_i


dictionary_name = fname.coincidence(task = task)
# Save dictionary as a pickle file
with open(dictionary_name, 'wb') as file:
    pickle.dump(all_states_dict, file)

