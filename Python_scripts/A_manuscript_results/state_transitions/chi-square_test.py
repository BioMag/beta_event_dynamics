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
from settings_hmm_beta import (state_mapping, job_id, task, task_parameters, session, lag)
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
all_states_dict = np.zeros((len(df_subjects),len(parcellation),4, 4, task_parameters[task]['n_of_tp']))
FO_states_dict = np.zeros((len(df_subjects),len(parcellation),3,4))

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
            
            # Calculate the FO during suppression and rebound for each state:
            vmap_epochs = vmap_sens.reshape(n_of_epochs, task_parameters[task]['n_of_tp'])

            total_FO_in_tp = 600*n_of_epochs #600 = 3s
            vamp_epo_sup = vmap_epochs[:,200:800]
            vamp_epo_reb = vmap_epochs[:,800:1401]

            total_blFO_in_tp = 200*n_of_epochs #600 = 3s
            vamp_epo_bl = vmap_epochs[:,0:200]

            # Count the FO during suppression and rebound separately
            for state in range(1,5):
                count_bl = np.count_nonzero(vamp_epo_bl == state)
                count_sup = np.count_nonzero(vamp_epo_sup == state)
                count_reb = np.count_nonzero(vamp_epo_reb == state)

                FO_states_dict[i, parcel_i, 0, state-1] = count_sup/total_FO_in_tp
                FO_states_dict[i, parcel_i, 1, state-1] = count_reb/total_FO_in_tp
                FO_states_dict[i, parcel_i, 2, state-1] = count_bl/total_blFO_in_tp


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

# Observed transitions during suppression
obs_suppression = np.sum( np.mean(all_states_dict[:,label_indices[0],:,:,200:800],axis=0), axis=2 )[FROM_STATE,:]

# Expected transitions during suppression
FO_states_sup = np.mean(FO_states_dict[:,label_indices[0],0,:],axis = 0)
FO_states_sup[FROM_STATE] = 0
relative_FO_states_sup = FO_states_sup /np.sum(FO_states_sup)

tot_fromtrans_sup = np.sum( obs_suppression, axis = 0)

exp_suppression = tot_fromtrans_sup*relative_FO_states_sup

chisq_sup = stats.chisquare(obs_suppression[TAKE_STATES], exp_suppression[TAKE_STATES])

# Observed transitions during rebound
obs_rebound = np.sum( np.mean(all_states_dict[:,label_indices[0],:,:,800:1401],axis=0), axis=2 )[FROM_STATE,:]

# Expected transitions during rebound
FO_states_reb = np.mean(FO_states_dict[:,label_indices[0],1,:],axis = 0)
FO_states_reb[FROM_STATE] = 0
relative_FO_states_reb = FO_states_reb /np.sum(FO_states_reb)

tot_fromtrans_reb = np.sum( obs_rebound, axis = 0)

exp_rebound = tot_fromtrans_reb*relative_FO_states_reb

chisq_reb = stats.chisquare(obs_rebound[TAKE_STATES], exp_rebound[TAKE_STATES])

# Observed transitions during bl
obs_bl = np.sum( np.mean(all_states_dict[:,label_indices[0],:,:,0:200],axis=0), axis=2 )[FROM_STATE,:]

# Expected transitions during rebound
FO_states_bl = np.mean(FO_states_dict[:,label_indices[0],2,:],axis = 0)
FO_states_bl[FROM_STATE] = 0
relative_FO_states_bl = FO_states_bl /np.sum(FO_states_bl)

tot_fromtrans_bl = np.sum( obs_bl, axis = 0)

exp_bl = tot_fromtrans_bl*relative_FO_states_bl

chisq_bl = stats.chisquare(obs_bl[TAKE_STATES], exp_bl[TAKE_STATES])


print(' FROM GAMMA STATE, SUPPRESSION:')
print('observed: ', obs_suppression)
print('expected: ', exp_suppression)
print(chisq_sup)


print(' FROM GAMMA STATE, REBOUND:')
print('observed: ', obs_rebound)
print('expected: ', exp_rebound)
print(chisq_reb)

print(' FROM GAMMA STATE, BASELINE:')
print('observed: ', obs_bl)
print('expected: ', exp_bl)
print(chisq_bl)


### FROM STATE ###
FROM_STATE = 2 # 1=gamma, 2=low-beta
TAKE_STATES = [0,1,3]

# Observed transitions during suppression
obs_suppression = np.sum( np.mean(all_states_dict[:,label_indices[0],:,:,200:800],axis=0), axis=2 )[FROM_STATE,:]

# Expected transitions during suppression
FO_states_sup = np.mean(FO_states_dict[:,label_indices[0],0,:],axis = 0)
FO_states_sup[FROM_STATE] = 0
relative_FO_states_sup = FO_states_sup /np.sum(FO_states_sup)

tot_fromtrans_sup = np.sum( obs_suppression, axis = 0)

exp_suppression = tot_fromtrans_sup*relative_FO_states_sup

chisq_sup = stats.chisquare(obs_suppression[TAKE_STATES], exp_suppression[TAKE_STATES])

# Observed transitions during rebound
obs_rebound = np.sum( np.mean(all_states_dict[:,label_indices[0],:,:,800:1401],axis=0), axis=2 )[FROM_STATE,:]

# Expected transitions during rebound
FO_states_reb = np.mean(FO_states_dict[:,label_indices[0],1,:],axis = 0)
FO_states_reb[FROM_STATE] = 0
relative_FO_states_reb = FO_states_reb /np.sum(FO_states_reb)

tot_fromtrans_reb = np.sum( obs_rebound, axis = 0)

exp_rebound = tot_fromtrans_reb*relative_FO_states_reb

chisq_reb = stats.chisquare(obs_rebound[TAKE_STATES], exp_rebound[TAKE_STATES])

# Observed transitions during bl
obs_bl = np.sum( np.mean(all_states_dict[:,label_indices[0],:,:,0:200],axis=0), axis=2 )[FROM_STATE,:]

# Expected transitions during rebound
FO_states_bl = np.mean(FO_states_dict[:,label_indices[0],2,:],axis = 0)
FO_states_bl[FROM_STATE] = 0
relative_FO_states_bl = FO_states_bl /np.sum(FO_states_bl)

tot_fromtrans_bl = np.sum( obs_bl, axis = 0)

exp_bl = tot_fromtrans_bl*relative_FO_states_bl

chisq_bl = stats.chisquare(obs_bl[TAKE_STATES], exp_bl[TAKE_STATES])


print(' FROM LOW STATE, SUPPRESSION:')
print('observed: ', obs_suppression)
print('expected: ', exp_suppression)
print(chisq_sup)


print(' FROM LOW STATE, REBOUND:')
print('observed: ', obs_rebound)
print('expected: ', exp_rebound)
print(chisq_reb)

print(' FROM LOW STATE, BASELINE:')
print('observed: ', obs_bl)
print('expected: ', exp_bl)
print(chisq_bl)

