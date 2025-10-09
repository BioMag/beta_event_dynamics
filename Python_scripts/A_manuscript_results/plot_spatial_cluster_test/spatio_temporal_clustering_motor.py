"""
Make the spatio-temporal clustering for the evoked fractional occupancy data
"""
import scipy
import numpy as np
import mne
import pandas as pd
import os
import csv

from config import (MRI_dir, fname, spacing)
from mne.stats import (spatio_temporal_cluster_1samp_test, summarize_clusters_stc)
from scipy import stats as stats
from settings_hmm_beta import (task, task_parameters, lag, session, job_id, sfreq)


# Read the subjects
df_subjects = pd.read_csv("subject_text_files/list_of_subjects.txt", names=["subject"])

# Aparc_sub parcellation
parcellation = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# Read the source space
fname_src = fname.src(subject='fsaverage', ses='01', spacing=spacing)
src = mne.read_source_spaces(fname_src)


n_time_points = src[0]['nuse']
# Empty dictionary for different states
all_states_dict = {'state1':np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],len(parcellation))),
                   'state2':np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],len(parcellation))),
                   'state3':np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],len(parcellation))),
                   'state4':np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],len(parcellation)))}

# Iterate over subjects
for i, row in df_subjects.iterrows():
    subject = row["subject"]
    print(subject)

    gamma_path_fname = fname.hmm_dual(
        subject = subject,
        ses = session,
        job_id = job_id,
        task = task)
    
    if os.path.exists(gamma_path_fname):
        hmm_dual_dict = scipy.io.loadmat( gamma_path_fname )
            
        for i_s in range(0, len(parcellation)):
            gam_path = hmm_dual_dict["output"]['sens'+str(i_s+1)][0][0]["gamma"][0][0]

            # Take first and last epochs away
            gam_path = gam_path[(task_parameters[task]['n_of_tp']-lag):-(task_parameters[task]['n_of_tp']-lag),:]
            
            n_epochs = int( gam_path.shape[0] / task_parameters[task]['n_of_tp'] )

            f_i = 0
            l_i = task_parameters[task]['n_of_tp']

            sum_gampath = np.zeros((task_parameters[task]['n_of_tp'],4))

            for _ in range(0,n_epochs):
                sum_gampath += gam_path[f_i:l_i,:]
                f_i += task_parameters[task]['n_of_tp']
                l_i += task_parameters[task]['n_of_tp']

            # Divide by the number of epochs
            sum_gampath = sum_gampath/n_epochs

            # Remove the baseline from the averaged signal
            sum_gampath -= np.mean(sum_gampath[0:task_parameters[task]['n_of_bl_tp'],:],axis=0)

            # Add the gamma paths to the dictionary 
            for idx_s in range(0,4):
                state_id = 'state' + str(idx_s+1)
                all_states_dict[state_id][i,:,i_s] = sum_gampath[:,idx_s]


# Empty dictionary for source space data
n_source_points = src[0]['nuse']*2
source_space_dict = {'state1':np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],n_source_points)),
                   'state2':np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],n_source_points)),
                   'state3':np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],n_source_points)),
                   'state4':np.zeros((len(df_subjects),task_parameters[task]['n_of_tp'],n_source_points))}

# Transform label time series into source space
for idx_s in range(0,4):
    state_id = 'state' + str(idx_s+1) # state id
    state_data = all_states_dict[state_id] #get the state data

    # Transform all subjects separately
    for isub, row_sub in df_subjects.iterrows():
        data_sub = state_data[isub,:,:].T

        parc_stc = mne.labels_to_stc(
            labels=parcellation,
            values=np.nan_to_num(np.array(data_sub)),
            src=src)
        
        source_space_dict[state_id][isub,:,:] = parc_stc.data.T
                

# Statistics for the specified state
all_states_t_motor = []
all_states_stcs_motor = []
motor_states = []
for soi_i, state_of_int in enumerate(['state1','state2','state3','state4']):

    X = source_space_dict[state_of_int]

    p_threshold = 0.001
    df = len(df_subjects) - 1  # degrees of freedom for the test
    t_threshold = stats.distributions.t.ppf(1 - p_threshold / 2, df=df)
    adjacency = mne.spatial_src_adjacency(src)

    # Now we do the clustering
    T_obs, clusters, cluster_p_values, H0 = clu = spatio_temporal_cluster_1samp_test(
        X,
        adjacency=adjacency,
        n_jobs=None,
        threshold=t_threshold,
        buffer_size=None,
        verbose=True,
        seed = 93
    )

    good_cluster_inds = np.where(cluster_p_values < 0.001)[0]
    print(good_cluster_inds)

    if len(good_cluster_inds)>0:
        # Calculate the good clusters t-span
        t_inds = [(sorted(list(set(clusters[clust][0])))[0],sorted(list(set(clusters[clust][0])))[-1]) for clust in good_cluster_inds]
        t_secs = [(t_vals[0]/sfreq-(task_parameters[task]['n_of_bl_tp']/sfreq), t_vals[1]/sfreq-(task_parameters[task]['n_of_bl_tp']/sfreq)) for t_vals in t_inds]

        # Select the clusters that are statistically significant at p < 0.05
        tstep = 1/sfreq
        fsave_vertices = [s["vertno"] for s in src]

        stc_all_cluster_vis = summarize_clusters_stc(
            clu,
            p_thresh=0.001,
            tstep=tstep,
            vertices=fsave_vertices,
            subject="fsaverage")
        
        all_states_t_motor.append(t_secs)
        all_states_stcs_motor.append(stc_all_cluster_vis)
        motor_states.append(state_of_int)
        # blue blobs are for condition A < condition B, red for A > B
        brain = stc_all_cluster_vis.plot(subject = 'fsaverage',hemi="both",subjects_dir=MRI_dir, surface='smoothwm',background='white')

# Save the significant clusters as source Estimate objects
for soi_i, state_of_int in enumerate(['state1','state2','state3','state4']):
    all_states_stcs_motor[soi_i].save(fname.stat_clust(state=state_of_int, task=task))

# Open a CSV file for writing
csv_path = '/projects/HMM-beta/HMM_beta_sara/processed/spatial_clusters/cluster_times_'+ task +'.csv'
with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)

    # Write headers
    writer.writerow(['state_index', 'start_time', 'end_time','length'])

    # Write data
    for list_index, sublist in enumerate(all_states_t_motor):
        for start_time, end_time in sublist:
            writer.writerow([list_index + 1, start_time, end_time, end_time-start_time])
