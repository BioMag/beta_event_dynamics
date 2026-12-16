import pandas as pd
import os
import shutil
import sys

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(parent_dir)

from config import (fname)


# Read the peak channel csv
df_subjects = pd.read_csv(parent_dir + "/subject_text_files/list_of_subjects.txt", names=["subject"])


sessions = ["01"]#, "02", "03", "04", "05"]
tasks= ['restEO', 'leftmotor']

# Copy the data from the HMM_beta_sara folder to HMM_noise
for i, row in df_subjects.iterrows():
    subject = row["subject"]

    for task in tasks:
        print('Processing task: ', task)

        files_from = '/Volumes/LaCie/HMM-beta/data/Sara_new_results_more_ROIs/Xi_'+ subject + '_ses_01_task_'+task+'.mat'
        
        copy_to = fname.XI_dual(
        subject=subject,
        ses='01',
        task=task,)
        
        if os.path.exists(files_from):
            print('move')
            shutil.copy2( files_from, copy_to)





