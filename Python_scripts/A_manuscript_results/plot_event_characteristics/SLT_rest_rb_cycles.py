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
from scipy import stats as stats
from scipy.stats import ttest_ind


# Load the subjects
df_subjects = pd.read_csv(parent_dir + "/subject_text_files/list_of_subjects.txt", names=["subject"])

# Load the dispersion csv
SLT_features_df = pd.read_csv(fname.feature_csv(feature = 'SLT',job_id=job_id, task='restEO'))

# Sorted mapping
sorted_map = sorted(state_mapping.items(), key=lambda x: x[1])
myColors = sns.color_palette("rocket_r", 4).as_hex()

# Aparc_sub parcellation
parcels = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# SLT DURING REST
# Make columns to take from the df
columns = []
for sens in range(0,len(parcels)):
    columns.append('sens' + str(sens+1))

# Plot the dispersion in M1
labels = ['precentral_12-rh',]
label_indices = []

for lab in labels:
    index = [1 if par.name == lab else 0 for par in parcels].index(1)
    label_indices.append(index)
    parcels_interest = parcels[index]

# Find low- and high-beta state dispersion values
SLT_values_low_rest = np.zeros((len(df_subjects), len(parcels)))

for i,row in df_subjects.iterrows():
    subject = row["subject"]
    subject_df = SLT_features_df.loc[
        SLT_features_df['subject']==subject].loc[
        SLT_features_df['state_id']=="low"].loc[
        SLT_features_df['session']==int(session[1])]

    sens_values = subject_df[columns].values[0]*5
    SLT_values_low_rest[i,:] = np.array(sens_values)

SLT_values_low_rest = SLT_values_low_rest[:,label_indices[0]]

SLT_values_high_rest = np.zeros((len(df_subjects), len(parcels)))

for i,row in df_subjects.iterrows():
    subject = row["subject"]
    subject_df = SLT_features_df.loc[
        SLT_features_df['subject']==subject].loc[
        SLT_features_df['state_id']=="high"].loc[
        SLT_features_df['session']==int(session[1])]

    sens_values = subject_df[columns].values[0]*5
    SLT_values_high_rest[i,:] = np.array(sens_values)

SLT_values_high_rest = SLT_values_high_rest[:,label_indices[0]]

#############################
# SLT DURING REBOUND


# Make empty dictionary for state characteristics
all_states_SLTs = {'s1':np.zeros((len(df_subjects),len(parcels),task_parameters[task]['n_of_tp'])),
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
                all_states_SLTs[state][i,parcel_i,:] = state_slt_dict[state]


# Get low- and high-beta state SLTs
low_rb_slts = all_states_SLTs['s3'][:,label_indices[0],800:1401]
high_rb_slts = all_states_SLTs['s1'][:,label_indices[0],800:1401]

# Since there might be still zeros, make masked mean over the rebound period
masked_low = np.ma.masked_equal(low_rb_slts, 0)  # Mask zeros
SLT_nonzeromean_low = np.ma.mean(masked_low, axis=1)

masked_high = np.ma.masked_equal(high_rb_slts, 0)  # Mask zeros
SLT_nonzeromean_high = np.ma.mean(masked_high, axis=1)

#############################
###        PLOT           ###
#############################

df_plot = pd.concat([
    pd.DataFrame({"SLT": SLT_values_low_rest, "l_h": "low_r"}),
    pd.DataFrame({"SLT": SLT_values_high_rest, "l_h": "high_r"}),
    pd.DataFrame({"SLT": SLT_nonzeromean_low, "l_h": "low_rb"}),
    pd.DataFrame({"SLT": SLT_nonzeromean_high, "l_h": "high_rb"}),
], ignore_index=True)

width_mm = 100 # width in mm
height_mm = 60 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

fig, axes = plt.subplots( nrows=1, ncols=1, figsize=(width_in,height_in) )

sns.boxplot(data=df_plot, x='l_h', y='SLT', ax=axes)
sns.swarmplot(x="l_h", y="SLT", data=df_plot, alpha=0.5)

#axes.set_ylim(0,2.5)
plt.show()

# Then convert to cycles:
df_plot_cycles = pd.concat([
    pd.DataFrame({"cycles": SLT_values_low_rest*(16/1000), "l_h": "low_r"}),
    pd.DataFrame({"cycles": SLT_values_high_rest*(22/1000), "l_h": "high_r"}),
    pd.DataFrame({"cycles": SLT_nonzeromean_low*(16/1000), "l_h": "low_rb"}),
    pd.DataFrame({"cycles": SLT_nonzeromean_high*(22/1000), "l_h": "high_rb"}),
], ignore_index=True)


fig, axes = plt.subplots( nrows=1, ncols=1, figsize=(width_in,height_in) )

sns.boxplot(data=df_plot_cycles, x='l_h', y='cycles', ax=axes)
sns.swarmplot(x="l_h", y="cycles", data=df_plot_cycles, alpha=0.5)

#axes.set_ylim(0,2.5)
plt.show()


t, p_values_low_high_rest = ttest_ind(a=SLT_values_low_rest, b=SLT_values_high_rest, axis=0, equal_var=False)
print('LOW-HIGH: REST', p_values_low_high_rest)
#fig.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/additional_figures/dispersion/dispersion_M1_rebound_rest.svg')

t, p_values_low_high_task = ttest_ind(a=SLT_nonzeromean_low, b=SLT_nonzeromean_high, axis=0, equal_var=False)
print('LOW-HIGH: TASK', p_values_low_high_task)

t, p_values_low_low = ttest_ind(a=SLT_nonzeromean_low, b=SLT_values_low_rest, axis=0, equal_var=False)
print('LOW-LOW:',p_values_low_low)

t, p_values_high_high = ttest_ind(a=SLT_values_high_rest, b=SLT_nonzeromean_high, axis=0, equal_var=False)
print('HIGH-HIGH:',p_values_low_high_rest)


print('CYCLE LENGTHS')
t, p_values_low_high_rest = ttest_ind(a=SLT_values_low_rest*(16/1000), b=SLT_values_high_rest*(22/1000), axis=0, equal_var=False)
print('LOW-HIGH: REST', p_values_low_high_rest)
#fig.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/additional_figures/dispersion/dispersion_M1_rebound_rest.svg')

t, p_values_low_high_task = ttest_ind(a=SLT_nonzeromean_low*(16/1000), b=SLT_nonzeromean_high*(22/1000), axis=0, equal_var=False)
print('LOW-HIGH: TASK', p_values_low_high_task)

t, p_values_low_low = ttest_ind(a=SLT_nonzeromean_low*(16/1000), b=SLT_values_low_rest*(16/1000), axis=0, equal_var=False)
print('LOW-LOW:',p_values_low_low)

t, p_values_high_high = ttest_ind(a=SLT_values_high_rest*(22/1000), b=SLT_nonzeromean_high*(22/1000), axis=0, equal_var=False)
print('HIGH-HIGH:',p_values_low_high_rest)