
"""
===========
Settings file
===========

Configuration parameters for beta event characterization.
"""
# Task
task = "leftmotor"#"restEO"#"leftmotor"

# Session
sessions = ["01"]
session = '01'

# Model parameters:
lfreq = 13
hfreq = 30
sfreq = 200

n_labels = 450 # left: 226, right: 224, both: 450
lag = 8
job_id = "_job_source_2"
group_id = "group_model_1"
ch_type = 'source-ave'
side = "both"

# State mapping
state_mapping = {'low': 'state3',
                 'high': 'state1',
                 'gam': 'state2',
                 'bl': 'state4'}

# Task related parameters
task_parameters = {'leftmotor':{
                    'n_of_tp': 1401, # Number of timepoints in the epoch
                    'n_of_bl_tp': 200, # Baseline length in timepoints
                    'epo_tmin': -1, # Epoch start
                    'epo_tmax':6}} # Epoch end