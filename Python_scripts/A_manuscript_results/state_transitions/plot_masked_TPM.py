import scipy
import numpy as np
import matplotlib.pyplot as plt
import mne
import seaborn as sns
import pandas as pd
import sys
import os
import networkx as nx
from matplotlib.lines import Line2D

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(parent_dir)

from config import (MRI_dir, fname)
from settings_hmm_beta import (state_mapping, task, task_parameters, job_id, lag)
from scipy import stats as stats
from statsmodels.stats.multitest import multipletests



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
TPM_all_subjects = {area_name:np.zeros((len(df_subjects),3,4,4)) for area_name in labels}
TPM_rest_all_subjects = {area_name:np.zeros((len(df_subjects),4,4)) for area_name in labels}

FO_task_all_subjects = {area_name:np.zeros((len(df_subjects),3,4)) for area_name in labels}
FO_rest_all_subjects = {area_name:np.zeros((len(df_subjects),4)) for area_name in labels}


for i, row in df_subjects.iterrows():
    subject = row["subject"]
    print(subject)

    # Get the masked TPM for the task
    TPM_path_fname = fname.TPM_masked(
        subject = subject,
        ses = '01',
        task = task,
        job_id=job_id)
    
    tpm_dict = scipy.io.loadmat( TPM_path_fname )

    hmm_dual_task = fname.hmm_dual(
        subject = subject,
        ses = '01',
        job_id = job_id,
        task = task)

    hmm_task = scipy.io.loadmat( hmm_dual_task )

    # Get the TPM for rest
    hmm_dual_rest = fname.hmm_dual(
        subject = subject,
        ses = '01',
        job_id = job_id,
        task = 'restEO')

    hmm_rest = scipy.io.loadmat( hmm_dual_rest )

    for a_i, area in enumerate(labels):
        TPM_bl = tpm_dict['output'][sens_ids[a_i]][0][0]['mTPM_bl'][0][0]
        np.fill_diagonal(TPM_bl,0)
        TPM_bl_norm = (TPM_bl.T / np.sum(TPM_bl,axis=1)).T

        TPM_sup = tpm_dict['output'][sens_ids[a_i]][0][0]['mTPM_sup'][0][0]
        np.fill_diagonal(TPM_sup,0)
        TPM_sup_norm = (TPM_sup.T / np.sum(TPM_sup,axis=1)).T

        TPM_reb = tpm_dict['output'][sens_ids[a_i]][0][0]['mTPM_reb'][0][0]
        np.fill_diagonal(TPM_reb,0)
        TPM_reb_norm = (TPM_reb.T / np.sum(TPM_reb,axis=1)).T
        
        TPM_all_subjects[area][i,0,:,:] = TPM_bl_norm
        TPM_all_subjects[area][i,1,:,:] = TPM_sup_norm
        TPM_all_subjects[area][i,2,:,:] = TPM_reb_norm

        TPM_rest = hmm_rest["output"][sens_ids[0]][0][0]['hmm'][0][0]['P'][0][0]
        np.fill_diagonal(TPM_rest,0)
        TPM_rest_norm = (TPM_rest.T / np.sum(TPM_rest,axis=1)).T
        TPM_rest_all_subjects[area][i,:,:] = TPM_rest_norm

        viterbi_rest = hmm_rest["output"][sens_ids[0]][0][0]['viterbi'][0][0].flatten()
        FO_rest = np.array([(viterbi_rest == v).sum() for v in [1,2,3,4]]) / viterbi_rest.size

        viterbi_task = hmm_task["output"][sens_ids[0]][0][0]['viterbi'][0][0].flatten()

        # Cut first and last epoch away
        viterbi_task = viterbi_task[(task_parameters[task]['n_of_tp']-lag):-(task_parameters[task]['n_of_tp']-lag)]
        n_of_epochs = int(len(viterbi_task)/task_parameters[task]['n_of_tp'])

        # Find suppression and rebound vmaps separately
        vmap_epochs = viterbi_task.reshape(n_of_epochs, task_parameters[task]['n_of_tp'])

        vamp_epo_bl = vmap_epochs[:,0:200].flatten()
        vamp_epo_sup = vmap_epochs[:,200:800].flatten()
        vamp_epo_reb = vmap_epochs[:,800:1401].flatten()

        FO_bl = np.array([(vamp_epo_bl == v).sum() for v in [1,2,3,4]]) / vamp_epo_bl.size
        FO_sup = np.array([(vamp_epo_sup == v).sum() for v in [1,2,3,4]]) / vamp_epo_sup.size
        FO_reb = np.array([(vamp_epo_reb == v).sum() for v in [1,2,3,4]]) / vamp_epo_reb.size

        FO_task_all_subjects[area][i,:,:] = [FO_bl, FO_sup, FO_reb]
        FO_rest_all_subjects[area][i,:] = FO_rest



# Plot the TPM and masked TPM as graph
# Plot rest, bl, supression and rebpund

area = 'precentral_12-rh'
K = 4
node_colors = sns.color_palette("rocket_r", 4)


fig, ax = plt.subplots(nrows=1, ncols=4,figsize=(15, 3))

# Graph
G = nx.DiGraph()
for i in range(K):
    G.add_node(i)

# Positions
pos = nx.circular_layout(G)

TPM_prev = np.zeros((22,4,4))
for tpm_fo_i, (TPM, FO) in enumerate([(TPM_rest_all_subjects[area], FO_rest_all_subjects[area]),
                                      (TPM_all_subjects[area][:,0,:,:], FO_task_all_subjects[area][:,0,:]),
                                      (TPM_all_subjects[area][:,1,:,:], FO_task_all_subjects[area][:,1,:]),
                                      (TPM_all_subjects[area][:,2,:,:], FO_task_all_subjects[area][:,2,:])]):
    TPM_mean = np.mean(TPM, axis=0)
    FO_mean = np.mean(FO, axis=0)

    print(TPM_mean-np.mean(TPM_all_subjects[area][:,0,:,:],axis=0))

    # Edge list for i != j,
    edges = []
    weights = []
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            else:
                p = TPM_mean[i, j]

                edges.append((i, j))
                weights.append(p)

    # Node size scaling from staying probability (diagonal)
    node_sizes = 1000*FO_mean

    # Nodes
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, ax=ax[tpm_fo_i])

    # Edges
    # Color edges by weight too (optional)
    scaled_weights = ((np.array(weights) - np.min(weights)) / (np.max(weights) - np.min(weights)) )
    scaled_weights = 0.2 + 0.8*scaled_weights


    ec = plt.cm.get_cmap('Greys')(scaled_weights)
    ec_red = plt.cm.get_cmap('Reds')(scaled_weights)
    ec_blue = plt.cm.get_cmap('Blues')(scaled_weights)

    scaled_weights += 0.1

    if tpm_fo_i >=2:
        tstat, pval = scipy.stats.ttest_1samp(TPM-TPM_all_subjects[area][:,0,:,:],popmean=0, keepdims = True)
  
        valid = ~np.isnan(pval)
        p_val_corrected = np.full(pval.shape, np.nan)

        p_val_corrected[valid] = multipletests(pval[valid], alpha=0.001, method="fdr_bh")[1]

        i_j_idx = 0
        for i in range(K):
            for j in range(K):
                if i == j:
                    continue
                p_val = pval[0][i, j]
                t_val = tstat[0][i,j]

                if (p_val < 0.001 and t_val < 0):
                    N=nx.draw_networkx_edges(G,
                        pos,
                        edgelist=[(i, j)],
                        width=np.array(scaled_weights[i_j_idx])*2,
                        edge_color=ec_blue[i_j_idx],
                        arrows=True,
                        arrowstyle='-|>',
                        arrowsize=15,
                        connectionstyle='arc3,rad=0.15', ax=ax[tpm_fo_i])
                    
                elif (p_val < 0.001 and t_val > 0):
                    print('red')
                    N=nx.draw_networkx_edges(G,
                        pos,
                        edgelist=[(i, j)],
                        width=np.array(scaled_weights[i_j_idx])*2,
                        edge_color=ec_red[i_j_idx],
                        arrows=True,
                        arrowstyle='-|>',
                        arrowsize=15,
                        connectionstyle='arc3,rad=0.15', ax=ax[tpm_fo_i])
                i_j_idx += 1    
    else:
        N=nx.draw_networkx_edges(G,
                    pos,
                    edgelist=edges,
                    width=np.array(scaled_weights)*2,
                        edge_color=ec,
                        arrows=True,
                        arrowstyle='-|>',
                        arrowsize=15,
                        connectionstyle='arc3,rad=0.15', ax=ax[tpm_fo_i])
    
    ax[tpm_fo_i].spines['top'].set_visible(False)
    ax[tpm_fo_i].spines['right'].set_visible(False)
    ax[tpm_fo_i].spines['bottom'].set_visible(False)
    ax[tpm_fo_i].spines['left'].set_visible(False)
    ax[tpm_fo_i].tick_params(left=False, bottom=False)

fig.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/REV_figures/transition_probabilities/TPM_change_plot.svg')
plt.tight_layout()


fig_cbar, axes_cbar = plt.subplots(nrows=1, ncols=3,figsize=(3, 3))

from matplotlib.colors import LinearSegmentedColormap

greys = plt.get_cmap("Greys")
truncated_greys = LinearSegmentedColormap.from_list(
    "truncated_greys",
    greys(np.linspace(0.2, 1.0, 256)),
)

blues = plt.get_cmap("Blues")
truncated_blues = LinearSegmentedColormap.from_list(
    "truncated_blues",
    blues(np.linspace(0.2, 1.0, 256)),
)

reds = plt.get_cmap("Reds")
truncated_reds = LinearSegmentedColormap.from_list(
    "truncated_reds",
    reds(np.linspace(0.2, 1.0, 256)),
)

cbar = mne.viz.plot_brain_colorbar(axes_cbar[0], {'kind': 'value' ,'lims':[0.2, 0.6, 1]},colormap=truncated_greys,transparent=False)
cbar = mne.viz.plot_brain_colorbar(axes_cbar[1], {'kind': 'value' ,'lims':[0.2, 0.6, 1]},colormap=truncated_blues,transparent=False)
cbar = mne.viz.plot_brain_colorbar(axes_cbar[2], {'kind': 'value' ,'lims':[0.2, 0.6, 1]},colormap=truncated_reds,transparent=False)

plt.show()
fig_cbar.savefig('/Users/saratuomaala/Documents/Work/HMM_beta/HMM_neuro/Figures/REV_figures/transition_probabilities/TPM_colorbars.svg')

