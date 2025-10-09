"""
Function for getting the mean fractional occupancy during task
"""
import numpy as np
import scipy

from config import (fname)
from settings_hmm_beta import task, task_parameters, job_id, session, lag

def get_mean_FO(df_subjects,labels, sens_ids):
    """get_mean_FO functions gives averaged gamma paths for the given subjects in the given labels.

    Args:
        df_subjects (DataFrame): subjects included to the analysis
        labels (list): list of parcels we are interested in
        sens_ids (list): parcels' ids

    Returns:
        numpy array: (n_subjects, n_epoch_tps, n_states) array for each parcel, which has the task averaged gamma path
    """

    n_of_tp = task_parameters[task]['n_of_tp']
    # Sum over the subjects (subjects,epochs timepoints, 4 states)
    gamp_great_sum = {area_name:np.zeros((len(df_subjects),n_of_tp,4)) for area_name in labels}
    
    # Iterate over areas
    for i, row in df_subjects.iterrows():
        subject = row["subject"]
        print(subject)
        
        gamma_path_fname = fname.hmm_dual(
            subject = subject,
            ses = session,
            job_id = job_id,
            task = task)
        
        # Load the HMM dual
        hmm_dual_dict = scipy.io.loadmat( gamma_path_fname )
    
        for i_s, s_id in enumerate(sens_ids):

            # Take the gamma path
            gam_path = hmm_dual_dict["output"][s_id][0][0]["gamma"][0][0]

            # Skip the first and last epochs
            gam_path = gam_path[(n_of_tp-lag):-(n_of_tp-lag),:]

            n_epochs = int(gam_path.shape[0]/n_of_tp)

            f_i = 0
            l_i = n_of_tp

            sum_gampath = np.zeros((n_of_tp,4))

            for _ in range(0,n_epochs):
                sum_gampath += gam_path[f_i:l_i,:]
                f_i += n_of_tp
                l_i += n_of_tp

            # Divide by the number of epochs
            sum_gampath = sum_gampath/n_epochs
            gamp_great_sum[labels[i_s]][i,:,:] = sum_gampath

    return gamp_great_sum