"""Visualize areas where events are highly synchronized over the aparc_sup parcels.
"""
import numpy as np
import os
import sys
import mne
import pickle
import matplotlib as mpl
import matplotlib.pyplot as plt

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(parent_dir)

from config import fname, MRI_dir, spacing
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu
from settings_hmm_beta import session

# Plot connections using Nilearn
from nilearn.plotting import (
    plot_connectome,
    show,
)

# Read the connection dictionary:
dictionary_name = fname.coincidence(task = 'leftmotor')
dictionary_name_rest = fname.coincidence(task = 'restEO')

# Load pickle file into a dictionary
with open(dictionary_name, 'rb') as file:
    all_states_dict = pickle.load(file)

# Load pickle file into a dictionary
with open(dictionary_name_rest, 'rb') as file:
    all_states_rest = pickle.load(file)

# Read the source space
fname_src = fname.src(subject='fsaverage',ses=session, spacing=spacing)
src = mne.read_source_spaces(fname_src)

# Aparc_sub parcellation
parcellation = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)


# Make one common parcel mask for suppression and rebound similarities
con_state = ['state1', 'state3']
clust_names = ['rh_reb','lh_sup1','rh_sup','lh_sup2']

con_indices = np.zeros(len(parcellation))

for con_si, con_state in enumerate(con_state):
    for cl_n_i, clust_name in enumerate(clust_names):
        con_stc = mne.read_source_estimate(fname.coincidence_areas(state=con_state, side_effect=clust_name, perc='30')
        )
        label_ones = mne.extract_label_time_course(con_stc, parcellation ,src, mode="max", allow_empty=True )
        con_indices += np.hstack(label_ones)

con_indices = (con_indices >= 1).astype(int)
con_index_ar = [ii for ii, ii_val in enumerate(con_indices) if ii_val==1]

# Before that, mask subjects having connectivity values of nan to 0 -> (nan=no connections)
con_map_task = {'s1':np.zeros((2,len(parcellation),len(parcellation))),
                's2':np.zeros((2,len(parcellation),len(parcellation))),
                's3':np.zeros((2,len(parcellation),len(parcellation))),
                's4':np.zeros((2,len(parcellation),len(parcellation)))}

con_map_rest = {'s1':np.zeros((len(parcellation),len(parcellation))),
                's2':np.zeros((len(parcellation),len(parcellation))),
                's3':np.zeros((len(parcellation),len(parcellation))),
                's4':np.zeros((len(parcellation),len(parcellation)))}

for fn, state_ave in enumerate(all_states_dict):
    # Nan values to 0 and mean over subjects
    con_map_task[state_ave][:,:,:] = np.mean(np.nan_to_num(all_states_dict[state_ave][:,:,:,:],nan=0),axis=0)
    con_map_rest[state_ave][:,:] = np.mean(np.nan_to_num(all_states_rest[state_ave][:,:,:],nan=0),axis=0)

    np.fill_diagonal(con_map_task[state_ave][0,:,:], 0)
    np.fill_diagonal(con_map_task[state_ave][1,:,:], 0)
    np.fill_diagonal(con_map_rest[state_ave][:,:], 0)



### APARC_SUB PARCELLATION ###
# Plot the connections between the aparc_sub parcels
black_names = ['precentral','postcentral']
col_black_inds = np.array([1 if (black_names[0] in ln.name) or (black_names[1] in ln.name) else 0 for ln in parcellation])
labels_col_inds = col_black_inds[con_index_ar]

colors = ['grey', 'black']
labels_colors = [colors[col] for col in labels_col_inds]

# Set the figure parameters here
plt.rcParams['font.size'] = 10
width_mm = 70 # width in mm
height_mm = 70 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4

# Plotting the connections with Nilearn
for state_i, state in enumerate(['s1']):
    
    norm = con_map_rest[state][con_index_ar,:][:,con_index_ar]
    
    matrix = con_map_task[state][0,:,:][con_index_ar,:][:,con_index_ar]
    sel_mat = (matrix-norm) / norm
    sel_mat = np.nan_to_num(sel_mat, nan=0.0)
    
    matrix2 = con_map_task[state][1,:,:][con_index_ar,:][:,con_index_ar]
    sel_mat2 = (matrix2-norm) / norm
    sel_mat2 = np.nan_to_num(sel_mat2, nan=0.0)
        
    sub_reb = ['sup','reb']

    for mat_i, mat in enumerate([sel_mat,sel_mat2]):
        for pos_neg in range(0,2): #Decreasing 0, increasing 1
            print(sub_reb[mat_i],str(pos_neg))
            if pos_neg == 0:
                mat_c = mat.copy()
                mat_c[mat_c > 0] = 0
                mat_c = -mat_c
                col_map = mpl.colormaps.get_cmap('Blues')
                col_map = mpl.colors.ListedColormap(col_map(np.linspace(0, 1, 10)))
            else:
                mat_c = mat.copy()
                mat_c[mat_c < 0] = 0
                col_map = mpl.colormaps.get_cmap('Reds')
                col_map = mpl.colors.ListedColormap(col_map(np.linspace(0, 1, 10)))

            vmin = np.percentile(mat_c, 90) #Change back to 90
            vmax = np.max(mat_c)

            # Get region coordinates (centroids of aparc_sub labels)
            center_of_mass_vrtx = np.array([label.center_of_mass(subjects_dir=MRI_dir) for label in parcellation])
            center_of_mass_hemi = np.array([0 if label.hemi=='lh' else 1 for label in parcellation])

            # Apply the transformation to get MNI coordinates
            mni_coords = mne.vertex_to_mni(center_of_mass_vrtx,center_of_mass_hemi,subject='fsaverage',subjects_dir=MRI_dir)
            mni_coords = mni_coords[con_index_ar,:] 
            distances = cdist(mni_coords, mni_coords)

            edge_kwargs = {'linewidth':1.5}#,'arrow_size':0.1}
            # Plot the strongest connections
            if np.sum((mat_c>0).astype(int)):
                
                fig, axes = plt.subplots(ncols=1,nrows=1, figsize=(width_in, height_in))
                
                axes.spines['top'].set_visible(False)
                axes.spines['right'].set_visible(False)
                axes.spines['bottom'].set_visible(False)
                axes.spines['left'].set_visible(False)
                axes.tick_params(left=False, bottom=False)
                axes.set_xticklabels([])
                axes.set_yticklabels([])

                view = plot_connectome(mat_c,
                                mni_coords,
                                node_size=10,
                                display_mode='z',
                                figure = fig,
                                node_color=labels_colors, 
                                edge_threshold=vmin,
                                colorbar=True,
                                edge_vmin = vmin,
                                edge_vmax = vmax,
                                edge_kwargs = edge_kwargs,
                                edge_cmap= col_map
                                )
            
                show()


#########################################################
#################### STATISTICS #########################
#########################################################
# COMPARISON GROUPS:
# Rest vs.task - (suppression) - LOW:X, HIGH: X
# Rest vs.task - (rebound) - LOW:X, HIGH: X
# Ratio high vs. low - SUP: X, REB: X


# Rest vs.task - (suppression) - LOW: p<0.001
state = 's3'

rest = con_map_rest[state][con_index_ar,:][:,con_index_ar]
flattened_rest = rest.flatten()
non_zero_rest = flattened_rest[flattened_rest != 0]

task_sup = con_map_task[state][0,:,:][con_index_ar,:][:,con_index_ar]
flattened_task = task_sup.flatten()
non_zero_task = flattened_task[flattened_task != 0]

U1, p2 = mannwhitneyu(non_zero_rest, non_zero_task, method="auto")

print('Rest vs.task - (suppression) - LOW:', p2)

plt.hist(non_zero_rest, bins=50, edgecolor='black')
plt.hist(non_zero_task, bins=50, edgecolor='blue')
plt.show()

    

# Rest vs.task - (rebound) - LOW: p<0.001
state = 's3'
rest = con_map_rest[state][con_index_ar,:][:,con_index_ar]
flattened_rest = rest.flatten()
non_zero_rest = flattened_rest[flattened_rest != 0]

task_reb = con_map_task[state][1,:,:][con_index_ar,:][:,con_index_ar]
flattened_task = task_reb.flatten()
non_zero_task = flattened_task[flattened_task != 0]

U1, p2 = mannwhitneyu(non_zero_rest, non_zero_task, method="auto")

print('Rest vs.task - (rebound) - LOW:', p2)


plt.hist(non_zero_rest, bins=50, edgecolor='black')
plt.hist(non_zero_task, bins=50, edgecolor='blue')
plt.show()

# Rest vs.task - (suppression) - HIGH: p<0.001
state = 's1'

rest = con_map_rest[state][con_index_ar,:][:,con_index_ar]
flattened_rest = rest.flatten()
non_zero_rest = flattened_rest[flattened_rest != 0]

task_sup = con_map_task[state][0,:,:][con_index_ar,:][:,con_index_ar]
flattened_task = task_sup.flatten()
non_zero_task = flattened_task[flattened_task != 0]

U1, p2 = mannwhitneyu(non_zero_rest, non_zero_task, method="auto")

print('Rest vs.task - (suppression) - HIGH:', p2)

plt.hist(non_zero_rest, bins=50, edgecolor='black')
plt.hist(non_zero_task, bins=50, edgecolor='blue')
plt.show()

# Rest vs.task - (rebound) - HIGH: p<0.001
state = 's1'
rest = con_map_rest[state][con_index_ar,:][:,con_index_ar]
flattened_rest = rest.flatten()
non_zero_rest = flattened_rest[flattened_rest != 0]

task_reb = con_map_task[state][1,:,:][con_index_ar,:][:,con_index_ar]
flattened_task = task_reb.flatten()
non_zero_task = flattened_task[flattened_task != 0]

U1, p2 = mannwhitneyu(non_zero_rest, non_zero_task, method="auto")

print('Rest vs.task - (rebound) - HIGH:', p2)

plt.hist(non_zero_rest, bins=50, edgecolor='black')
plt.hist(non_zero_task, bins=50, edgecolor='blue')
plt.show()



# Ratio high vs. low - SUP: X
norm1 = con_map_rest['s1'][con_index_ar,:][:,con_index_ar]
matrix1 = con_map_task['s1'][0,:,:][con_index_ar,:][:,con_index_ar]
sel_mat1 = (matrix1-norm1) / norm1
sel_mat1 = np.nan_to_num(sel_mat1, nan=0.0)

flattened_s1 = sel_mat1.flatten()
non_zero_s1 = flattened_s1[flattened_s1 != 0]


norm3 = con_map_rest['s3'][con_index_ar,:][:,con_index_ar]
matrix3 = con_map_task['s3'][0,:,:][con_index_ar,:][:,con_index_ar]
sel_mat3 = (matrix3-norm3) / norm3
sel_mat3 = np.nan_to_num(sel_mat3, nan=0.0)

flattened_s3 = sel_mat3.flatten()
non_zero_s3 = flattened_s3[flattened_s3 != 0]

U1, p2 = mannwhitneyu(non_zero_s1, non_zero_s3, method="auto",alternative='two-sided')


plt.hist(non_zero_s1, bins=50, edgecolor='black', alpha=0.5)
plt.hist(non_zero_s3, bins=50, edgecolor='blue', alpha=0.5)
plt.show()


# Ratio high vs. low - SUP: X
norm1 = con_map_rest['s1'][con_index_ar,:][:,con_index_ar]
matrix1 = con_map_task['s1'][1,:,:][con_index_ar,:][:,con_index_ar]
sel_mat1 = (matrix1-norm1) / norm1
sel_mat1 = np.nan_to_num(sel_mat1, nan=0.0)

flattened_s1 = sel_mat1.flatten()
non_zero_s1 = flattened_s1[flattened_s1 != 0]


norm3 = con_map_rest['s3'][con_index_ar,:][:,con_index_ar]
matrix3 = con_map_task['s3'][1,:,:][con_index_ar,:][:,con_index_ar]
sel_mat3 = (matrix3-norm3) / norm3
sel_mat3 = np.nan_to_num(sel_mat3, nan=0.0)

flattened_s3 = sel_mat3.flatten()
non_zero_s3 = flattened_s3[flattened_s3 != 0]

U1, p2 = mannwhitneyu(non_zero_s1, non_zero_s3, method="auto",alternative='two-sided')


plt.hist(non_zero_s1, bins=50, edgecolor='black', alpha=0.5)
plt.hist(non_zero_s3, bins=50, edgecolor='blue', alpha=0.5)
plt.show()

    