"""Visualize areas where events are highly synchronized over the aparc parcels.
"""
import numpy as np
import os
import sys
import seaborn as sns
import mne
import pickle
import matplotlib.pyplot as plt
import matplotlib as mpl
import itertools
import bisect

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))
sys.path.append(parent_dir)

from config import fname, MRI_dir, spacing
from settings_hmm_beta import session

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
fname_src = fname.src(subject='fsaverage', ses=session, spacing=spacing)
src = mne.read_source_spaces(fname_src)

# Aparc_sub parcellation
parcellation_aparc_sub = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc_sub',
    subjects_dir=MRI_dir)

# Read the aparc parcellation
parcellation_aparc = mne.read_labels_from_annot(
    subject = 'fsaverage',
    parc = 'aparc',
    subjects_dir=MRI_dir)


# Make one common parcel mask for suppression and rebound similarities
con_state = ['state1', 'state3']
clust_names = ['rh_reb','lh_sup1','rh_sup','lh_sup2']

con_indices = np.zeros(len(parcellation_aparc_sub))

for con_si, con_state in enumerate(con_state):
    for cl_n_i, clust_name in enumerate(clust_names):
        con_stc = mne.read_source_estimate(fname.coincidence_areas(state=con_state, side_effect=clust_name, perc='30')
        )
        label_ones = mne.extract_label_time_course(con_stc, parcellation_aparc_sub ,src, mode="max", allow_empty=True )
        con_indices += np.hstack(label_ones)
        
con_indices = (con_indices >= 1).astype(int)
con_index_ar = [ii for ii, ii_val in enumerate(con_indices) if ii_val==1]
con_index_ar_inv = [ii for ii, ii_val in enumerate(con_indices) if ii_val==0]


# Before that, mask subjects having connectivity values of nan to 0 -> (nan=no connections)
con_map_task = {'s1':np.zeros((2,len(parcellation_aparc_sub),len(parcellation_aparc_sub))),
                's2':np.zeros((2,len(parcellation_aparc_sub),len(parcellation_aparc_sub))),
                's3':np.zeros((2,len(parcellation_aparc_sub),len(parcellation_aparc_sub))),
                's4':np.zeros((2,len(parcellation_aparc_sub),len(parcellation_aparc_sub)))}

con_map_rest = {'s1':np.zeros((len(parcellation_aparc_sub),len(parcellation_aparc_sub))),
                's2':np.zeros((len(parcellation_aparc_sub),len(parcellation_aparc_sub))),
                's3':np.zeros((len(parcellation_aparc_sub),len(parcellation_aparc_sub))),
                's4':np.zeros((len(parcellation_aparc_sub),len(parcellation_aparc_sub)))}

for fn, state_ave in enumerate(all_states_dict):
    # Nan values to 0 and mean over subjects
    con_map_task[state_ave][:,:,:] = np.mean(np.nan_to_num(all_states_dict[state_ave][:,:,:,:],nan=0),axis=0)
    con_map_rest[state_ave][:,:] = np.mean(np.nan_to_num(all_states_rest[state_ave][:,:,:],nan=0),axis=0)

    np.fill_diagonal(con_map_task[state_ave][0,:,:], 0)
    np.fill_diagonal(con_map_task[state_ave][1,:,:], 0)
    np.fill_diagonal(con_map_rest[state_ave][:,:], 0)


### APARC PARCELLATION ###
# Transform from the 450 parc-> 69 parc (aparc_sub->aparc)
# We have to do the positive and negative separately
# (reb/sup), (neg/pos), (from), (to)
task_map_aparc = {'s1':np.zeros((2,2,len(parcellation_aparc),len(parcellation_aparc))),
                    's2':np.zeros((2,2,len(parcellation_aparc),len(parcellation_aparc))),
                    's3':np.zeros((2,2,len(parcellation_aparc),len(parcellation_aparc))),
                    's4':np.zeros((2,2,len(parcellation_aparc),len(parcellation_aparc)))}

limits_90 = {'s1':np.zeros((2,2)),
             's2':np.zeros((2,2)),
             's3':np.zeros((2,2)),
             's4':np.zeros((2,2))}

for fn, state_ave in enumerate(con_map_task):
    for sr in [0,1]:
        #Make the norm already here:
        matrix = con_map_task[state_ave][sr,:,:]
        norm = con_map_rest[state_ave]

        values_to_aparc = (matrix-norm) / norm

        for pos_neg in [0,1]:
            if pos_neg == 0:
                mat_neg_pos = values_to_aparc.copy()
                mat_neg_pos[mat_neg_pos > 0] = 0
                mat_neg_pos[con_index_ar_inv,:] = 0
                mat_neg_pos[:,con_index_ar_inv] = 0
            else:
                mat_neg_pos = values_to_aparc.copy()
                mat_neg_pos[mat_neg_pos < 0] = 0
                mat_neg_pos[con_index_ar_inv,:] = 0
                mat_neg_pos[:,con_index_ar_inv] = 0
            
            # Make the connection matrix to source points -> 5124 x 450
            stc_to = mne.labels_to_stc(labels=parcellation_aparc_sub, values=np.nan_to_num(mat_neg_pos,nan=0), src=src)
            
            # Then take those out as a large parcels -> 69 x 450
            larg_parc_to = mne.extract_label_time_course(stc_to,parcellation_aparc,src, mode="max", allow_empty=True ) 

            # Make the connection matrix back to source space -> 5124 x 69
            stc_from = mne.labels_to_stc(labels=parcellation_aparc_sub, values=larg_parc_to.T, src=src)
            
            # Then take those out as a large parcels -> 69 x 69
            aparc_parc_from = mne.extract_label_time_course(stc_from,parcellation_aparc,src, mode="max", allow_empty=True ) 

            # Then transpose back to from-to
            aparc_parc_from = aparc_parc_from.T
            task_map_aparc[state_ave][sr,pos_neg,:,:] = aparc_parc_from
            
            limits_90[state_ave][sr,pos_neg] = np.percentile(np.nan_to_num(np.abs(mat_neg_pos[con_index_ar,:][:,con_index_ar]),nan=0), 90)


# Plot the connections
hubs_coords = {
            'postcentral-lh':(0,[80,496]),
            'postcentral-rh':(1,[536,461]),
            'precentral-lh':(2,[113,390]),
            'precentral-rh':(3,[498,392]),
            'rostralmiddlefrontal-rh':(4,[475,119]),
            'superiorfrontal-rh':(5,[383,309]),
            'superiorparietal-rh':(6,[444,592])}

hubs_inds = np.array([ ln_i for ln_i,ln in enumerate(parcellation_aparc) if any(element in ln.name for element in hubs_coords)])
hubs_names = np.array([ln.name for ln in parcellation_aparc])

# Collect screenshots from the controls
labels_to_stc = mne.labels_to_stc(labels=parcellation_aparc, values=np.nan_to_num(np.ones(len(parcellation_aparc))), src=src)

sb_map= sns.color_palette('rocket', as_cmap=True)
brain = labels_to_stc.plot(
    subjects_dir=MRI_dir,
    clim= {'kind': 'value' ,'lims':[2,2.5,3]},
    surface='smoothwm',
    hemi='both',
    colormap='magma', 
    background='white', 
    views='dorsal',
    colorbar=False)

for nl_i, nl in enumerate(hubs_names[hubs_inds]):
    print(nl)
    lh_labels = [ lab for lab in parcellation_aparc if ( nl in lab.name ) ]
    brain.add_label(lh_labels[0],color='black', alpha=0.9,borders='black')

screenshot = brain.screenshot()
brain.close()

nonwhite_pix = (screenshot != 255).any(-1)
nonwhite_row = nonwhite_pix.any(1)
nonwhite_col = nonwhite_pix.any(0)
cropped_screenshot = screenshot[nonwhite_row][:, nonwhite_col]


# Set the figure parameters here
plt.rcParams['font.size'] = 10
width_mm = 70 # width in mm
height_mm = 70 # height in mm
width_in = width_mm / 25.4
height_in = height_mm / 25.4


for state_i, state in enumerate(['s1', 's3']):
    for pos_neg in range(0,2):
    
        matrix = task_map_aparc[state][0,pos_neg,:,:][hubs_inds,:][:,hubs_inds]
        sel_mat = np.nan_to_num(matrix, nan=0.0)
        
        matrix2 = task_map_aparc[state][1,pos_neg,:,:][hubs_inds,:][:,hubs_inds]
        sel_mat2 = np.nan_to_num(matrix2, nan=0.0)
            
        sub_reb = ['sup','reb']

        for mat_i, mat in enumerate([sel_mat,sel_mat2]):
            if pos_neg == 0:
                col_map = mpl.colormaps.get_cmap('Blues')
                col_map = mpl.colors.ListedColormap(col_map(np.linspace(0, 1, 10)))
                thicknes_lims = np.linspace(0.48,0.90,6)

            else:
                col_map = mpl.colormaps.get_cmap('Reds')
                col_map = mpl.colors.ListedColormap(col_map(np.linspace(0, 1, 10)))
                thicknes_lims = np.linspace(0.43,5.14,6)

            thicknesses = np.linspace(1,3,5)
            vmin = np.round(limits_90[state][mat_i,pos_neg],2)
            vmax = np.round(np.max(mat),2)
            vmid = np.round(vmin+((vmax-vmin)/2),2)

            # Then create one figure for all plots (finally add boxplot from certain label)
            fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(width_in, height_in))

            im1 = axes.imshow(cropped_screenshot)

            axes.spines['top'].set_visible(False)
            axes.spines['right'].set_visible(False)
            axes.spines['bottom'].set_visible(False)
            axes.spines['left'].set_visible(False)
            axes.tick_params(left=False, bottom=False)
            axes.set_xticklabels([])
            axes.set_yticklabels([])

            coords_list = [coords for _, coords in hubs_coords.values()]
            x_coords, y_coords = zip(*coords_list)
            axes.scatter(x_coords, y_coords, color=col_map(1), s=100, edgecolors='black')

            # Plot lines between all pairs
            for c1, c2 in itertools.combinations(hubs_coords, 2):
                if mat[hubs_coords[c1][0],hubs_coords[c2][0]]>vmin:
                    val = mat[hubs_coords[c1][0],hubs_coords[c2][0]]
                    norm_valu = (val - vmin) / (vmax - vmin) #Normalize values ranging between 0-1

                    index = bisect.bisect_left(thicknes_lims, val)
                    between_index = max(0, index - 1)
            
                    axes.plot([hubs_coords[c1][1][0], hubs_coords[c2][1][0]],
                               [hubs_coords[c1][1][1],hubs_coords[c2][1][1]],
                                 '-',
                                 color=col_map(norm_valu),
                                 linewidth = thicknesses[between_index] )  # Dashed blue lines

            fig.subplots_adjust(right=0.8)
            cbar_ax = fig.add_axes([0.8, 0.25, 0.02, 0.5])
            #clim= {'kind': 'value' ,'lims':[np.log(vmin),np.log(vmid),np.log(vmax)]}
            clim= {'kind': 'value' ,'lims':[vmin,vmid,vmax]}
            cbar = mne.viz.plot_brain_colorbar(cbar_ax, clim,colormap=col_map,transparent=False)
            cbar.set_label('Similarity ')
            
            plt.show()

    
