"""
Extract data as .mat format
"""
import mne
import pandas as pd
import os
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../'))
sys.path.append(parent_dir)

from settings_hmm_beta import (task, sessions, lfreq, hfreq)
from config import (fname, MRI_dir, spacing)
from scipy.io import savemat


# Read the subjects
df_subjects = pd.read_csv("subject_text_files/list_of_subjects.txt", names=["subject"])

# Get labels for FreeSurfer 'aparc_sub' cortical parcellation
labels_parc = mne.read_labels_from_annot(subject='fsaverage', parc='aparc_sub', subjects_dir=MRI_dir)

# Get source space
fname_src = fname.src(subject='fsaverage',ses='01', spacing=spacing)
src = mne.read_source_spaces(fname_src)

# Iterate over subjects and sessions
for i, row in df_subjects.iterrows():
    subject = row["subject"]
    print('Processing subject: ', subject)

    for ses in sessions:
        print('Processing session: ', ses)

        # Source estimate path
        stc_fname = fname.stc(subject=subject, ses=ses, task=task, lfreq=lfreq, hfreq=hfreq)

        if os.path.exists(stc_fname + '-lh.stc'):
             
            if not os.path.exists(fname.hmm_bids_dir(subject=subject, ses=ses) + '/data_mat/'):
                os.makedirs(fname.hmm_bids_dir(subject=subject, ses=ses) + '/data_mat/' )

            # Load the source estimate
            stc_ave = mne.read_source_estimate(stc_fname)
            
            # Extract the time courses in the label
            label_ts_fsaverage = mne.extract_label_time_course(
                stc_ave, labels_parc, src, mode="pca_flip", allow_empty=True
            )

            # Make the data to modulo 2 => otherwise gives error later
            if label_ts_fsaverage.shape[1] % 2 == 1:
                label_ts_fsaverage = label_ts_fsaverage[:,0:-1]

            # Save data mat
            savemat(fname.data_mat(
                        subject=subject,
                        ch_type="source-ave",
                        ses=ses,
                        l_freq=str(lfreq),
                        h_freq=str(hfreq),
                        task=task
                        ),
                        dict(x=label_ts_fsaverage.T),
                    )