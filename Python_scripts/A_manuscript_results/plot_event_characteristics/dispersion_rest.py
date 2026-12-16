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
from functions_make_characteristics import cut_ones_into_list
from settings_hmm_beta import (state_mapping, lag, task, task_parameters, job_id, session)
from scipy import stats as stats
from scipy.stats import ttest_ind


# Load the subjects
df_subjects = pd.read_csv(parent_dir + "/subject_text_files/list_of_subjects.txt", names=["subject"])

# Load the dispersion csv
dispersion_features_df = pd.read_csv(fname.feature_csv(feature = 'dispersion',job_id=job_id, task='restEO'))

# Sorted mapping
sorted_map = sorted(state_mapping.items(), key=lambda x: x[1])
myColors = sns.color_palette("rocket_r", 4).as_hex()

# Aparc_sub parcellation
parcels = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# DISPERSION DURING REST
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
disp_values_low_rest = np.zeros((len(df_subjects), len(parcels)))

for i,row in df_subjects.iterrows():
    subject = row["subject"]
    subject_df = dispersion_features_df.loc[
        dispersion_features_df['subject']==subject].loc[
        dispersion_features_df['state_id']=="low"].loc[
        dispersion_features_df['session']==int(session[1])]

    sens_values = subject_df[columns].values[0]
    disp_values_low_rest[i,:] = np.array(sens_values)

disp_values_low_rest = disp_values_low_rest[:,label_indices[0]]

disp_values_high_rest = np.zeros((len(df_subjects), len(parcels)))

for i,row in df_subjects.iterrows():
    subject = row["subject"]
    subject_df = dispersion_features_df.loc[
        dispersion_features_df['subject']==subject].loc[
        dispersion_features_df['state_id']=="high"].loc[
        dispersion_features_df['session']==int(session[1])]

    sens_values = subject_df[columns].values[0]
    disp_values_high_rest[i,:] = np.array(sens_values)

disp_values_high_rest = disp_values_high_rest[:,label_indices[0]]

df_plot = pd.concat([
    pd.DataFrame({"disp": disp_values_low_rest, "l_h": "low"}),
    pd.DataFrame({"disp": disp_values_high_rest, "l_h": "high"}),
], ignore_index=True)

width_mm = 30 # width in mm
height_mm = 50 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

fig, axes = plt.subplots( nrows=1, ncols=1, figsize=(width_in,height_in) )

sns.boxplot(data=df_plot, x='l_h', y='disp', ax=axes)
sns.swarmplot(x="l_h", y="disp", data=df_plot, alpha=0.5)

axes.set_ylim(0,2.5)
plt.show()

t, p_values_low_high_rest = ttest_ind(a=disp_values_low_rest, b=disp_values_high_rest, axis=0, equal_var=False)
print(p_values_low_high_rest)
#fig.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/additional_figures/dispersion/dispersion_M1_rebound_rest.svg')