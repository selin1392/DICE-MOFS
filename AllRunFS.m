%% ========================================================================
%  DICE-MOFS Main Execution Script
%  This script sets up data parameters, selects objectives, classification
%  methods, and executes the feature selection algorithms (DICE-MOFS vs MOFS).
% ========================================================================

clc;
clear;
close all;

%% 1. Objective Selector Configuration
% Configure which objectives to optimize (1: active, 0: inactive)
% Objectives mapping:
% [1: Acc, 2: Sen, 3: Spe, 4: Per, 5: F1s, 6: Auc, 7: Gmn, 8: NSF]
Objs = [0, 1, 1, 1, 0, 0, 0, 1]; 
nObjectives = {'Objs:', 'Acc', 'Sen', 'Spe', 'Per', 'F1s', 'Auc', 'Gmn', 'NSF'};

%% 2. Classification Engine Selection
ClassificationMethods = {'Knn2w', 'KNN', 'oneKNN', 'XGBoost2W'};
ClassificationMethod = ClassificationMethods{4}; % Default: XGBoost2W

%% 3. Global Hyper-parameter Settings
% Population configurations per dataset benchmark
MX = [100, 200, 300, 200, 300, 300, 300, 200, 200, 300, 300, 300, 300, 200, 300];
nR = 1; % Number of independent runs

Global.MaxIt = 200;                  % Maximum iterations (generations)
Global.Sim = 0.8;                    % Dice Similarity threshold
Global.M = sum(Objs);                % Total number of objectives
Global.Show = 1;                     % Visual log indicator
Global.Objs = Objs;                  
Global.Objectives = nObjectives;
Global.ClassificationMethod = ClassificationMethod;

%% 4. Algorithm & Dataset Execution Setup
FS_Algorithms = {'DIC_MOFS'};
namemk = 'Result';

for v = 1:numel(FS_Algorithms)
    FS_Algorithm = FS_Algorithms{v};
    
    % Fetch datasets directory
    Options = dir('DataSets\');
    Options(1:2) = []; % Remove "." and ".." directories
    Options = natsortfilesStruct(Options); % Custom natural sort structure function
    
    % Run benchmarking loop for selected dataset indices (Example: dataset 6)
    for n = 10:10
        Global.N = MX(n); % Population size assigned based on dataset configuration
        SelectData = Options(n);
        Global.SelectData = SelectData;
        
        Test = ['FS--', SelectData.name(1:end)];
        disp(['Algorithm: ', FS_Algorithm, ' | Experiment: ', Test, ' | Executing Many-Objective FS...']);
        disp(nObjectives([1, Objs] > 0.5));
        
        Global.Name = Test;
        Time = zeros(1, nR); % Preallocate execution time tracker
        
        %% 5. Optimization Runs
        for r = 1:nR
            Global.Run = r;
            tic;
            
            % Model-specific pre-processing and initialization
            switch FS_Algorithm
                case 'DIC_MOFS'
                    Global.ClassificationMethod = ClassificationMethods{1};
                    Global = SelctKnn2WModel(Global);
                    [BestSolotion, EP] = DIC_MOFS(Global);
                    
                case 'MOFS'
                    Global.ClassificationMethod = ClassificationMethods{4};
                    Global = SelctKnn2WModel(Global);
                    [BestSolotion, EP] = JISEMO1(Global);
            end
            
            Time(r) = toc;
            
            %% 6. Test Evaluation on Selected Features (Abstention Testing)
            for i = 1:numel(BestSolotion)
                % Identify indices of selected features
                BestSolotion(i).OptimalSubset = find(BestSolotion(i).Position);
                S = BestSolotion(i).OptimalSubset;
                
                % Evaluate features using the selected classification model
                switch ClassificationMethod
                    case 'KNN'
                        class = MyKnn(Global.Data.Inputs(:, S), Global.Data.Targets, ...
                            Global.TestData(:, S), Global.Data.Knn);
                    case 'Knn2w'
                        class = Knn2W(Global.Data.Inputs(:, S), Global.Data.Targets, ...
                            Global.TestData(:, S), Global.Data.Knn, Global.Data.W);
                    case 'oneKNN'
                        class = MyKnn(Global.Data.Inputs(:, S), Global.Data.Targets, ...
                            Global.TestData(:, S), 1);
                    case 'XGBoost2W'
                        class = XGBoost2W(Global.Data.Inputs(:, S), Global.Data.Targets, ...
                            Global.TestData(:, S), Global.Data.Knn, Global.Data.W);
                end
                
                % Compute Performance Metrics
                CM = confusionmat(Global.TestData(:, end), class);
                [O, Result] = ClassificationMetrics(CM);
                
                % Store metrics in solution structure
                BestSolotion(i).TestCM = CM;
                BestSolotion(i).TestObjectives = O;
                BestSolotion(i).TestResults = Result;
                BestSolotion(i).Time = Time(r);
            end
            
            % Save evaluation results per run
            Res(r).NB = BestSolotion;
            Evoltio(r).EP = EP;
        end
        
        %% 7. Command Window Logging
        disp(['Selected Feature Count: ', num2str(BestSolotion(1).NFS)]);
    end
end