function Global = SelctXGBoost2WModel(Global)
% Load Data
Name = Global.SelectData;
load(['DataSets\',Name.name]);


TestData = data(idTest,:);
data = data(idTrain,:);
W = W(idTrain);
Label =  data(:,end);

Data.W = W;
Data.Inputs = data(:,1:end-1);
Data.Targets = Label;
Data.Objs = Global.Objs;
Data.CVI = CVI;
% Data.CVI = CrosValIndex(Data.Targets,kf);
Data.kf = max(CVI);
Data.Knn = 2;
Global.Data = Data;
Data.ClassificationMethod = Global.ClassificationMethod;
Global.CostFunction = @(s) evaluatefeatures(s,Data);
Global.D = size(Data.Inputs,2);
Global.Evaluate = @(CM)ClassificationMetrics(CM);
Global.TestData = TestData;
Global.Th = .98;
end

function [z,Results] = evaluatefeatures(s,data)
s = s>0.5;
Objs = data.Objs;
ClassificationMethod = data.ClassificationMethod;
Objs = Objs>0.5;
W = data.W;
%% Classification Usin Decision Tree
[s1,s2] = size(s);
for ii = 1:s1
    if sum(s(ii,:))>0
        TrainFeaturs = data.Inputs(:,s(ii,:));
        TrainTargets = data.Targets;
        numFeatures = size(TrainFeaturs,2);
        %% Train the Classifier
        kf = data.kf;
        knn = data.Knn;
        CVI = data.CVI;
        for i = 1:kf

            TrainF = TrainFeaturs(CVI~=i,:);
            TrainL = TrainTargets(CVI~=i);

            ValidF = TrainFeaturs(CVI==i,:);
            ValidL = TrainTargets(CVI==i);
            switch ClassificationMethod
                case 'KNN'
                    Class = MyKnn(TrainF,TrainL,ValidF, knn);
                case 'Knn2w'
                    Class = Knn2W(TrainF,TrainL,ValidF, knn,W(CVI~=i));
                case 'oneKNN'
                    Class = MyKnn(TrainF,TrainL,ValidF, 1);
                case 'XGBoost2W'
                    params.num_round = 50;
                    params.eta = 0.1;
                    params.lambda = 1;
                    params.max_depth = 3;
                    Class =XGBoost2W(TrainF,TrainL,ValidF, knn,W(CVI~=i));
                 
            end
            CM(i).CMV = confusionmat(ValidL, Class);
            Oi(i,:) = ClassificationMetrics(CM(i).CMV); %#ok

            % Test data


        end
        Oi(isnan(Oi)) = 0;
        OTest = mean(Oi);


        %         OiTr(isnan(OiTr)) = 0;
        %         OTrain = mean(OiTr);

        %
        % %         You can delete these two lines
        %         OTest = mean([OTest;OTrain]);


        % Objectives
        O = 1 - [OTest,(s2- numFeatures)/s2];
        if sum(isnan(O))>0
        oi =O(Objs); 
        z(ii,:) = ones(size(oi)); %#ok
        else
                      oi = [O([2,3,4]),O(end)];
        z(ii,:) = oi;
%         z(ii,:) = O(Objs); %#ok
        end
        AllObjective = [Oi,ones(kf,1)*(s2- numFeatures)/s2];

        Results(ii).Objectives = 1 - z;%#ok
        Results(ii).SelectedFeatures = find(s(ii,:));%#ok
        Results(ii).NSelectedFeatures = numel(find(s(ii,:)));%#ok

        Results(ii).TestMetrics = OTest;
        Results(ii).ClassificationMethod = ClassificationMethod;
        Results(ii).NameMetrics = ['Acc', 'Sen', 'Sep', 'Per', 'F1s', 'Auc', 'Gmn', 'NSF'];
        Results(ii).AllObjectives = AllObjective;
    else
        z(ii,:) = inf(1,sum(Objs)); %#ok
        Results(ii).Objectives = 0.5;%#ok
        Results(ii).AllObjectives = 0.5;%#ok
    end
end
end


function indices = CrosValIndex(Group,kf)
flag = 0;
while flag == 0
    indices = crossvalind('Kfold',numel(Group),kf);
    for i = 1:kf
        Test = (indices == i);
        Train = ~Test;
        if sum(Group(Test))==numel(Group(Test)) || sum(Group(Train))==numel(Group(Train))
            flag = 0;
            break;
        else
            flag = 1;
        end
    end
end
end