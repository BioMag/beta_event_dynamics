"""
Plot AE fluctuations during task, using sliding window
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
from functions_make_characteristics import beta_amplitude_envelope, amplitude_envelope, AE_per_event
from settings_hmm_beta import (state_mapping, lfreq, hfreq, lag, task, task_parameters, job_id, sessions, sfreq)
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

# Set amplitude percentage limit
cut_percentage = 75

# Loop over sessions, so that only one csv per session
for j, session in enumerate(sessions):
    for i, row in df_subjects.iterrows():
        subject = row["subject"]
        print(subject)

        hmm_dual_path = fname.hmm_dual(
            subject = subject,
            ses = session,
            job_id = job_id,
            task = task)
        
        data_path = fname.data_mat(
            subject=subject,
            ses=session,
            l_freq=str(lfreq),
            h_freq=str(hfreq),
            task = task)

        # CHeck if both data file and hmm dual exists
        if os.path.exists(hmm_dual_path) and os.path.exists(data_path):
            
            # Load the data and hmm dual model
            data = scipy.io.loadmat(data_path)
            data = data["x"].T
            data = data[:,lag:-lag]

            hmm_dual_dict = scipy.io.loadmat( hmm_dual_path )
            length = len(hmm_dual_dict["output"]["sens1"][0][0]["viterbi"][0][0])

            # Time frequency transform of data.
            power, freqs = beta_amplitude_envelope(
                data, sfreq, lower_freq=lfreq, upper_freq=hfreq
            )

            # Make amplitude envelope for the specified frequency range
            # This results into (n_channels, n_timepoints) shaped array
            # Meaning one amplitude envelope for one channel
            amp_envelope = amplitude_envelope(lfreq, hfreq, freqs, power)
            amp_envelope = amp_envelope[:,(task_parameters[task]['n_of_tp']-lag):]

            # Loop over the parcels
            for parcel_i in range(0,len(parcels)):
                # Make the sensor id and take the viterbi-path
                sens_id = "sens" + str(parcel_i + 1)
                vmap_sens = hmm_dual_dict["output"][sens_id][0][0]["viterbi"][0][0]
                vmap_sens = np.squeeze(vmap_sens)[:]

                # Cut first and last epoch away
                vmap_sens = vmap_sens[(task_parameters[task]['n_of_tp']-lag):-(task_parameters[task]['n_of_tp']-lag)]
                
                # Take amplitude envelope from one parcel
                ae = amp_envelope[parcel_i,0:vmap_sens.shape[0]]

                # Number of epochs
                n_of_epochs = int(len(vmap_sens)/task_parameters[task]['n_of_tp'])

                # Make the sequences (sequencies of the states, amplitude in the sequencies, indices of the sequencies)
                state_seq, AE_seq, idx_seq = AE_per_event(vmap_sens, ae)

                # Make empty dictionary for amplitudes in different time points
                AEs_per_seq = {'s'+str(si): {'i'+str(ii):[] for ii in range(0,task_parameters[task]['n_of_tp'])} for si in range(1,5)}

                # Calculate the quantiles
                # The quantiles should be calculated to each event separately
                cut_values = [np.quantile(non_env, cut_percentage/100) for non_env in AE_seq]

                # Insert AE value
                for i_seq, state in enumerate(state_seq):
                    AE_seq_mean =np.mean(AE_seq[i_seq][AE_seq[i_seq] >= cut_values[i_seq]])
                    #AE_seq_mean = np.mean(AE_seq[i_seq])
                    AEs_per_seq['s'+str(state)]['i'+str(idx_seq[i_seq][0]%task_parameters[task]['n_of_tp'])].append( AE_seq_mean)

                state_ae_dict = {'s1':np.zeros(task_parameters[task]['n_of_tp']),
                                 's2':np.zeros(task_parameters[task]['n_of_tp']),
                                 's3':np.zeros(task_parameters[task]['n_of_tp']),
                                 's4':np.zeros(task_parameters[task]['n_of_tp'])}
                
                state_ae_cut_dict = {'s1':np.zeros(task_parameters[task]['n_of_tp']),
                                 's2':np.zeros(task_parameters[task]['n_of_tp']),
                                 's3':np.zeros(task_parameters[task]['n_of_tp']),
                                 's4':np.zeros(task_parameters[task]['n_of_tp'])}

                # Mean over the found AE values
                for state in AEs_per_seq:
                    for tp_i,tp in enumerate(AEs_per_seq[state]):
                        if AEs_per_seq[state][tp]:
                            state_ae_dict[state][tp_i] = np.mean(AEs_per_seq[state][tp])

                # Add to the dictionary
                for state in AEs_per_seq:
                    all_states_dict[state][i,parcel_i,:] = state_ae_dict[state]


######################################
### PLOT MOVING AVERAGE WITH STATS ###
######################################

# Labels we are interested in
labels = [
    'precentral_12-rh',]

parcels_interest = []
parcels_interest_idx = []

for parcel in labels:
    index = [1 if par.name == parcel else 0 for par in parcels].index(1)
    parcels_interest.append(parcels[index])
    parcels_interest_idx.append(index)

# Moving window AE plot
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

ylims = [(0.3e-10,5e-10),(0.5e-10,3e-10),(0e-9,0.75e-9),(0.1e-10,5.5e-10)]

for s_i, state_AEs in enumerate(all_states_dict):
    if s_i >= 0:
        for parcel_i, parc in enumerate(parcels_interest):
            fig, axes = plt.subplots(ncols=1, nrows=1,figsize=(width_in,height_in))
        
            df_bxplt = pd.DataFrame(columns=['time','AE','state'])

            subject_normed = np.zeros((len(df_subjects),len(box_indices)))
            
            for lhi, (l_i, h_i) in enumerate(box_indices):
                state_AE_list = all_states_dict[state_AEs][:,parcels_interest_idx[parcel_i],l_i:h_i]
            
                masked_arr = np.ma.masked_equal(state_AE_list, 0)  # Mask zeros
                AE_nonzeromean = np.ma.mean(masked_arr, axis=1)

                subject_normed[:,lhi] = AE_nonzeromean

                for AE_sub in AE_nonzeromean:
                    df_bxplt.loc[len(df_bxplt)] = [t_ax[lhi], AE_sub, state_AEs]
                    
            df_bxplt['AE'] = df_bxplt['AE'].apply(lambda x: np.nan if np.ma.is_masked(x) else x)
            df_bxplt = df_bxplt.dropna(subset=['AE'])
            
            # Calculate mean and standard error per time
            grouped = df_bxplt.groupby('time')['AE']
            mean_vals = grouped.mean()
            sem_vals = grouped.sem()
            time_vals = mean_vals.index
            
            # Plot all individual points
            axes.scatter(df_bxplt['time'].values,
                    df_bxplt['AE'].values,
                    color='gray', alpha=0.2, s=2)
            
            # Plot mean value amd sem deviation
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
                        axes.axvspan(t_ax[cluster_positions[0]], t_ax[cluster_positions[-1]], alpha=0.5, color='grey')

            plt.legend()
            
plt.show()
            