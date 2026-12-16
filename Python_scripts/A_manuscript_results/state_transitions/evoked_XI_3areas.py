import scipy
import numpy as np
import matplotlib.pyplot as plt
import mne
import seaborn as sns
import pandas as pd
import sys
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(parent_dir)

from config import (MRI_dir, fname)
from settings_hmm_beta import (state_mapping, lag, task, task_parameters, job_id, session, sfreq)
from matplotlib import font_manager 
from scipy import stats as stats
from mne.stats import permutation_cluster_1samp_test


# Load the subjects
df_subjects = pd.read_csv(parent_dir + "/subject_text_files/list_of_subjects.txt", names=["subject"])


sorted_map = sorted(state_mapping.items(), key=lambda x: x[1])

# Read the parcels
aparc_sub_parcels = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

labels = [
    'precentral_12-rh',
    'postcentral_8-rh',]


parcels_interest = []
sens_ids = []

for parcel in labels:
    index = [1 if par.name == parcel else 0 for par in aparc_sub_parcels].index(1)
    parcels_interest.append(aparc_sub_parcels[index])
    sens_ids.append('sens' + str(index+1))

# Sum over the subjects, pre-central in the first,
# post-central in the second
XI_great_sum = {area_name:np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],4,4)) for area_name in labels}

for i, row in df_subjects.iterrows():
    subject = row["subject"]
    #fig, axes = plt.subplots(nrows=len(labels), ncols=1, figsize=(5, 6))
    print(subject)
    
    Xi_path_fname = fname.XI_dual(
        subject = subject,
        ses = '01',
        task = task)
    
    xi_dict = scipy.io.loadmat( Xi_path_fname )
    
    for i_s, s_id in enumerate(sens_ids):

        xi_path = xi_dict["output"][s_id][0][0]["Xi"][0][0]
        
        # Remove the first and last epoch from the xi_path
        xi_path = xi_path[(task_parameters[task]['n_of_tp']-8):-(task_parameters[task]['n_of_tp']-8),:,:]
        
        # Sum 3 standard events before and after the deviant event
        sum_xipath = np.zeros((task_parameters[task]['n_of_tp'],4,4))
        n_of_epochs = xi_path.shape[0]/task_parameters[task]['n_of_tp']
        
        f_i = 0
        l_i = f_i + task_parameters[task]['n_of_tp']

        while l_i < xi_path.shape[0]:

            sum_xipath += xi_path[f_i:l_i,:,:]
            f_i = l_i
            l_i = l_i + task_parameters[task]['n_of_tp']

            
        # Divide by the number of epochs
        sum_xipath = sum_xipath/n_of_epochs #len(indices_of_ones)
        
        XI_great_sum[labels[i_s]][i,:,:,:] = sum_xipath




##########################################################
####################  PLOTTING  ##########################
##########################################################
# COMPARE ALL 4 STATES TO BL: ONLY SHIFT BASELINE TO THE ZERO
# Set the figure parameters here
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['lines.linewidth'] = 1
width_mm = 300 # width in mm
height_mm = 300 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

# Plotting routine
fig, axes = plt.subplots( nrows=4, ncols=4, figsize=(width_in, height_in) )
t_ax = np.linspace(-1,6,task_parameters[task]['n_of_tp'])
colors_active = sns.color_palette("rocket_r", 4).as_hex()
state_name = ['high-beta', 'gamma', 'low-beta', 'sub-beta']

curve_labels = ['RH MI',
                'RH SI',]
areas_ = [0]

color_mix = np.array([['#f69c73','#EF6E59','#CC5B67','#A15D5F'],
                    ['#EF6E59','#e83f3f','#C52D4D','#9A2E45'],
                    ['#CC5B67','#C52D4D','#a11a5b','#771C53'],
                    ['#A15D5F','#9A2E45','#771C53','#4c1d4b']])

for area in areas_:#range(0,len(labels)):

    area_data = np.mean(XI_great_sum[labels[area]],axis=0)
    area_data_std = np.std(XI_great_sum[labels[area]],axis=0)

    for from_s in range(0,4):
        axes[from_s, 0].set_ylabel(state_name[from_s])
        axes[0, from_s].set_title(state_name[from_s])

        for to_s in range(0,4):
            color = color_mix[from_s, to_s]

            axes[from_s, to_s].plot(t_ax,area_data[:,from_s, to_s], color= color,linewidth=1)

            axes[from_s, to_s].fill_between(t_ax,
                                            area_data[:,from_s, to_s]+area_data_std[:,from_s, to_s],
                                            area_data[:,from_s, to_s]-area_data_std[:,from_s, to_s],
                                            color=color,
                                            alpha=0.4)

            if from_s != to_s:
                axes[from_s, to_s].set_ylim(-0.001,0.0175)

            axes[from_s, to_s].set_xlim(-1,6)
            axes[from_s, to_s].set_xlabel('Time (s)')

            axes[from_s, to_s].axvline(x=0,linestyle='--', color='black')
            axes[from_s, to_s].axvline(x=2,linestyle='--', color='grey')
            axes[from_s, to_s].grid()

            # Statistics

            for tail, col in [(-1,'blue'), (1,'red')]:
                X = XI_great_sum[labels[area]][:,:,from_s,to_s] - np.mean(XI_great_sum[labels[area]][:,0:task_parameters[task]['n_of_tp'],from_s,to_s])
                
                p_threshold = 0.05
                df = len(df_subjects) - 1  # degrees of freedom for the test
                    
                if tail == -1:
                    t_threshold = stats.distributions.t.ppf(p_threshold, df=df)
                else:
                    t_threshold = stats.distributions.t.ppf(1-p_threshold, df=df)

                # Now let's actually do the clustering. This can take a long time...
                print("Clustering.")

                T_obs, clusters, cluster_p_values, H0 = clu = permutation_cluster_1samp_test(
                    X,
                    n_jobs=None,
                    threshold=t_threshold,
                    buffer_size=None,
                    verbose=True,
                    n_permutations=10000,
                    seed = 93,
                    tail=tail
                )

                if len(cluster_p_values)>0:
                    for pi, p_val in enumerate(cluster_p_values):
                        if p_val <= 0.001:
                            cluster_positions = clusters[pi][0]
                            axes[from_s, to_s].axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.5, color=col)#'grey')

plt.legend()
plt.tight_layout()
plt.show()


