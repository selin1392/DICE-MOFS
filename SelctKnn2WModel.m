function Global = SelctKnn2WModel(Global)
% SELCTKNN2WMODEL - Prepare dataset, validation structure, and the
% cost-evaluation function for feature selection using KNN, weighted-KNN
% (KNN2W), or one-NN methods.
%
% This function performs:
%   1. Loading dataset
%   2. Splitting into training/testing sets
%   3. Extracting inputs, labels, weights
%   4. Preparing cross-validation folds
%   5. Generating the CostFunction for the evolutionary algorithm
%
% Inputs:
%   Global   - global configuration structure
%
% Outputs:
%   Global   - updated structure with:
%                .Data
%                .CostFunction
%                .D (dimension)
%                .Evaluate
%                .TestData
%                .Th (Dice threshold)

    % ---------------------- Load Dataset ----------------------
    Name = Global.SelectData;
    load(['DataSets\', Name.name]);

    TestData      = data(idTest,:);
    TrainData     = data(idTrain,:);
    W             = W(idTrain);
    Label         = TrainData(:, end);

    % -------------------- Prepare Data Structure --------------------
    Data.W        = W;
    Data.Inputs   = TrainData(:, 1:end-1);
    Data.Targets  = Label;
    Data.Objs     = Global.Objs;
    Data.CVI      = CVI;
    Data.kf       = max(CVI);
    Data.Knn      = 2;
    Data.ClassificationMethod = Global.ClassificationMethod;

    % Store in Global
    Global.Data       = Data;
    Global.CostFunction = @(s) evaluatefeatures(s, Data);
    Global.D            = size(Data.Inputs, 2);
    Global.Evaluate     = @(CM) ClassificationMetrics(CM);
    Global.TestData     = TestData;
    Global.Th           = 0.98;
end
