"""This saves coincidences between different areas in the
    aparc_sub parcellation during resting measurement.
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
from settings_hmm_beta import (state_mapping, job_id, session)

# Load the subjects
df_subjects = pd.read_csv("subject_text_files/list_of_subjects.txt", names=["subject"])
task = 'restEO'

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

# (n_of_subjects, from_parcel, to_parcel)
similar_rest_dict = {'s1':np.zeros((len(df_subjects),len(parcellation),len(parcellation))),
                    's2':np.zeros((len(df_subjects),len(parcellation),len(parcellation))),
                    's3':np.zeros((len(df_subjects),len(parcellation),len(parcellation))),
                    's4':np.zeros((len(df_subjects),len(parcellation),len(parcellation)))}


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

            # Seed parcel for te coincidence
            for seed_parc_i in range(0,len(parcellation)):

                vmap_seed = hmm_dual_dict["output"]['sens'+str(seed_parc_i+1)][0][0]["viterbi"][0][0]
                vmap_seed = np.squeeze(vmap_seed)[:]

                seed_viterbi = (vmap_seed == state_interest).astype(int)
                n_tp_viterbi = len(seed_viterbi)

                 # Target parcel for te coincidence
                for target_parc_i in range(0,len(parcellation)):
                    # Make the sensor id and take the viterbi-path
                    vmap_targ = hmm_dual_dict["output"]["sens" + str(target_parc_i + 1)][0][0]["viterbi"][0][0]
                    vmap_targ = np.squeeze(vmap_targ)[:]

                    target_viterbi = (vmap_targ == state_interest).astype(int)

                    sum_viterbi = seed_viterbi + target_viterbi
                    sum_viterbi = np.sum((sum_viterbi==2).astype(int))
                    
                    # Overlapping segments
                    jaccard_i = (sum_viterbi / n_tp_viterbi)

                    # (n_of_subjects, from_parcel, to_parcel)
                    similar_rest_dict['s'+str(state_interest)][i,seed_parc_i,target_parc_i] = jaccard_i


dictionary_name = fname.coincidence(task = task)# Save dictionary as a pickle file
with open(dictionary_name, 'wb') as file:
    pickle.dump(similar_rest_dict, file)
