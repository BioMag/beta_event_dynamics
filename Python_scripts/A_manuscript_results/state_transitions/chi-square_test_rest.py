"""
Make chi-square test between low-beta and gamma states
"""
import numpy as np
import scipy
import pandas as pd
import os
import scipy
import sys
import mne

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(parent_dir)

from functions_make_characteristics import SLT_per_event
from config import fname, MRI_dir
from settings_hmm_beta import (state_mapping, job_id, task, session)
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

# Make empty dictionary for transitions and fractional occupancies (during suppression and rebound)
all_states_dict = np.zeros((len(df_subjects),len(parcellation),4, 4,))
FO_states_dict = np.zeros((len(df_subjects),len(parcellation),2,4))

# Loop over sessions, so that only one csv per session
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

            # Make the sequences
            state_seq, idx_seq = SLT_per_event(vmap_sens)

            for state_seq_i in range(0,len(state_seq)-1):
                state_from = state_seq[state_seq_i]
                state_to = state_seq[state_seq_i+1]

                all_states_dict[i,parcel_i,state_from-1,state_to-1] += 1
            
            #all_states_dict[i,parcel_i,:,:] /= len(vmap_sens)
            
            # Calculate the FO during rest for each state:
            for state in range(1,5):
                count_sup = np.count_nonzero(vmap_sens == state)

                FO_states_dict[i, parcel_i, 0, state-1] = count_sup/len(vmap_sens)


labels = [
    'precentral_12-rh',]

label_indices = []

for lab in labels:
    index = [1 if par.name == lab else 0 for par in parcellation].index(1)
    label_indices.append(index)
    parcels_interest = parcellation[index]


### FROM STATE ###
FROM_STATE = 1 # 1=gamma, 2=low-beta
TAKE_STATES = [0,2,3]

# Observed transitions
obs_transitions = np.mean(all_states_dict[:,label_indices[0],:,:],axis=0)[FROM_STATE,:]

# Expected transitions during suppression
FO_states = np.mean(FO_states_dict[:,label_indices[0],0],axis = 0)
FO_states[FROM_STATE] = 0
relative_FO_states = FO_states /np.sum(FO_states)

tot_fromtrans = np.sum( obs_transitions, axis = 0)

exp_transitions = tot_fromtrans*relative_FO_states

chisq = stats.chisquare(obs_transitions[TAKE_STATES], exp_transitions[TAKE_STATES])

print(' FROM GAMMA STATE:')
print('observed: ', obs_transitions)
print('expected: ', exp_transitions)
print(chisq)


### FROM STATE ###
FROM_STATE = 2 # 1=gamma, 2=low-beta
TAKE_STATES = [0,1,3]

# Observed transitions
obs_transitions = np.mean(all_states_dict[:,label_indices[0],:,:],axis=0)[FROM_STATE,:]

# Expected transitions during suppression
FO_states = np.mean(FO_states_dict[:,label_indices[0],0],axis = 0)
FO_states[FROM_STATE] = 0
relative_FO_states = FO_states /np.sum(FO_states)

tot_fromtrans_sup = np.sum( obs_transitions, axis = 0)

exp_transitions = tot_fromtrans_sup*relative_FO_states

chisq = stats.chisquare(obs_transitions[TAKE_STATES], exp_transitions[TAKE_STATES])


print(' FROM LOW STATE:')
print('observed: ', obs_transitions)
print('expected: ', exp_transitions)
print(chisq)

