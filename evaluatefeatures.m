function [z, Results] = evaluatefeatures(s, data)
% EVALUATEFEATURES - Evaluate selected features using cross-validation and
% KNN-based classifiers.
%
% Inputs:
%   s     - binary selection mask (solutions x features)
%   data  - dataset structure
%
% Outputs:
%   z        - objective values for each solution
%   Results  - detailed result structure

    s = s > 0.5;              % Ensure binary mask
    [nSol, nFeat] = size(s);

    Objs = data.Objs;
    Objs = Objs > 0.5;

    W             = data.W;
    % Normalize string for case-insensitivity
    ClassificationMethod = upper(data.ClassificationMethod);

    for sol = 1:nSol

        if sum(s(sol, :)) == 0
            % No features selected → infeasible solution
            z(sol, :)                = inf(1, sum(Objs));
            Results(sol).Objectives  = 0.5;
            Results(sol).AllObjectives = 0.5;
            continue;
        end

        % ---------------------- Extract Selected Features ----------------------
        Selected       = s(sol, :);
        TrainFeatures  = data.Inputs(:, Selected);
        TrainTargets   = data.Targets;

        numSelected = size(TrainFeatures, 2);
        kf          = data.kf;
        knn         = data.Knn;
        CVI         = data.CVI;

        % ---------------------- Cross-Validation ----------------------
        % Get the metric vector size dynamically
        tempCM = confusionmat(TrainTargets(CVI==1), TrainTargets(CVI==1));
        numMetrics = numel(ClassificationMetrics(tempCM));
        Oi = zeros(kf, numMetrics); 

        for fold = 1:kf
            TrainF = TrainFeatures(CVI ~= fold, :);
            TrainL = TrainTargets(CVI ~= fold);

            ValidF = TrainFeatures(CVI == fold, :);
            ValidL = TrainTargets(CVI == fold);

            switch ClassificationMethod
                case 'KNN'
                    Class = MyKnn(TrainF, TrainL, ValidF, knn);
                case 'KNN2W'
                    Class = Knn2W(TrainF, TrainL, ValidF, knn, W(CVI ~= fold));
                case 'ONEKNN'
                    Class = MyKnn(TrainF, TrainL, ValidF, 1);
                otherwise
                    % Safety fallback to standard KNN if method name is unrecognized
                    Class = MyKnn(TrainF, TrainL, ValidF, knn);
            end

            CM = confusionmat(ValidL, Class);
            Oi(fold, :) = ClassificationMetrics(CM);
        end

        % Remove NaN
        Oi(isnan(Oi)) = 0;

        OTest = mean(Oi, 1);

        % ---------------------- Final Objectives ----------------------
        penalty = (nFeat - numSelected) / nFeat;

        % Combine objectives
        O = 1 - [OTest, penalty];

        if any(isnan(O))
            oi      = O(Objs);
            z(sol, :) = ones(size(oi));
        else
            z(sol, :) = O(Objs);
        end

        % ---------------------- Store Detailed Results ----------------------
        Results(sol).Objectives        = 1 - z(sol, :);
        Results(sol).SelectedFeatures  = find(Selected);
        Results(sol).NSelectedFeatures = numSelected;
        Results(sol).TestMetrics       = OTest;
        Results(sol).ClassificationMethod = ClassificationMethod;
        Results(sol).NameMetrics       = ['Acc','Sen','Spe','Per','F1s','Auc','Gmn','NSF'];
        Results(sol).AllObjectives     = [Oi, ones(kf,1)*penalty];
    end
end
