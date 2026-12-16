% Add HMM-path
clear all

addpath(genpath("/Users/saratuomaala/Documents/GitHub/HMM-MAR"))
%addpath(genpath("/projects/HMM-beta/HMM_beta_sara/HMM-MAR"))

% Get paths defined in get_data_paths()
[HMM_path, HMM_derivatives, ~ , matlab_scripts_path]  = get_data_paths();

% Read subjects
subjects_path = strcat(matlab_scripts_path, 'list_of_subjects.txt');
subjects = importdata(subjects_path);
N_subjects = length(subjects);

ROIs=[266, 248, 439, 283, 243, 428]; %SI:248, MI: 266
dual_id = '_job_source_2'
task = 'leftmotor'
lags = 8
n_of_tp = 1401

for s = 1:N_subjects
    output = struct();
    
    for roi = ROIs
        
        dualhmm_path = strcat(HMM_derivatives, subjects{s});

        hmm_file = strcat(dualhmm_path, '/dual_hmm_ses_01',dual_id,'_task_',task,'.mat' );
        hmm_tmp = load(hmm_file);
        hmmroi = strcat('hmm_tmp.output.sens', num2str(roi));

        hmm_parc = eval(strcat(hmmroi,'.hmm')); % individual parcel hmm
        gamma_parc = eval(strcat(hmmroi,'.gamma')); 
        gamma_parc = gamma_parc(n_of_tp-lags+1:end-(n_of_tp-lags),:);

        xi_file = strcat(dualhmm_path, '/Xi_ses_01_task_', task, '.mat');
        xi_tmp = load(xi_file);
        Xi_parc = eval(strcat('xi_tmp.output.sens', num2str(roi), '.Xi'));
        Xi_parc = Xi_parc(n_of_tp-lags+1:end-(n_of_tp-lags),:);
        Xi_parc_rs = reshape(Xi_parc,[], hmm_parc.K, hmm_parc.K);

        T = size(gamma_parc,1) + 2*lags;
        n_of_epochs = T/n_of_tp;

        % Mask for baseline:
        Masks_bl = arrayfun(@(k) (1:200) + k*n_of_tp, 0:(n_of_epochs-1), 'UniformOutput', false);

        maskedP = getMaskedTransProbMats([] , T,hmm_parc,Masks_bl,gamma_parc,Xi_parc_rs);
        mean_bl = mean(cat(3, maskedP{:}), 3);

        % Mask for supression:
        Masks_sup = arrayfun(@(k) (201:800) + k*n_of_tp, 0:(n_of_epochs-1), 'UniformOutput', false);

        maskedPsup = getMaskedTransProbMats([] , T,hmm_parc,Masks_sup,gamma_parc,Xi_parc_rs);
        mean_sup = mean(cat(3, maskedPsup{:}), 3);

        % Mask for rebound:
        Masks_reb = arrayfun(@(k) (801:1401) + k*n_of_tp, 0:(n_of_epochs-1), 'UniformOutput', false);

        maskedPreb = getMaskedTransProbMats([] , T,hmm_parc,Masks_reb,gamma_parc,Xi_parc_rs);
        mean_reb = mean(cat(3, maskedPreb{:}), 3);

        % Save
        sens_id = append('sens', int2str(roi));
        output.(sens_id).mTPM_bl = mean_bl;
        output.(sens_id).mTPM_sup = mean_sup;
        output.(sens_id).mTPM_reb = mean_reb;
    
    end
    
    save_file = strcat(HMM_derivatives, subjects{s}, '/masked_TPM_ses-01',dual_id,'_task_',task,'.mat' );
    save(save_file,'output')

end
