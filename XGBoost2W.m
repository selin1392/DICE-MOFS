function [Classes, Scores] = XGBoost2W(trainX, trainY, testZ, k, W)
% XGBoost multi-class with sample weights W
% Input:
%   trainX  - Training features (n x d)
%   trainY  - Training labels (1..nC)
%   testZ   - Test features (m x d)
%   k       - Max boosting rounds
%   W       - Sample weights (n x 1)
% Output:
%   Classes - Predicted class labels (m x 1)
%   Scores  - Class probabilities (m x nC)

params.eta = 0.1;
params.lambda = 1;
params.max_depth = 3;
params.early_stop_rounds = 5;

W = W(:);
classLabels = unique(trainY);
nC = numel(classLabels);
nTrain = size(trainX, 1);
nTest = size(testZ, 1);
Scores = zeros(nTest, nC);

for c = 1:nC
    % Create binary labels: one-vs-all
    y = double(trainY == classLabels(c));
    
    % Initial log-odds
    eps = 1e-6;
    p0 = (sum(y .* W) + eps) / (sum(W) + 2*eps);
    F = log(p0 / (1 - p0)) * ones(nTrain, 1);
    
    bestLoss = inf;
    rounds_no_improve = 0;
    
    trees = {};
    leafW = {};
    
    for t = 1:k
        p = 1 ./ (1 + exp(-F));
        g = W .* (p - y);
        h = W .* (p .* (1 - p));

        target = -g ./ (h + eps);

        tree = fitrtree(trainX, target, ...
            'Weights', h, ...
            'MaxNumSplits', 2^params.max_depth - 1, ...
            'MinLeafSize', 1);

        [~,~,leafID] = unique(predict(tree, trainX));
        numLeaves = max(leafID);
        leafWeight = zeros(numLeaves, 1);
        for i = 1:numLeaves
            idx = leafID == i;
            G = sum(g(idx));
            H = sum(h(idx));
            leafWeight(i) = -G / (H + params.lambda);
        end

        % Boost
        pred = leafWeight(leafID);
        F = F + params.eta * pred;

        % Early stopping (optional)
        valLoss = sum(W .* ((y - 1 ./ (1 + exp(-F))).^2));
        if valLoss < bestLoss - 1e-4
            bestLoss = valLoss;
            rounds_no_improve = 0;
        else
            rounds_no_improve = rounds_no_improve + 1;
            if rounds_no_improve >= params.early_stop_rounds
                break;
            end
        end
        
        trees{end+1} = tree;
        leafW{end+1} = leafWeight;
    end
    
    % Final prediction for class c
    F_test = log(p0 / (1 - p0)) * ones(nTest,1);
    for t = 1:numel(trees)
        [~,~,leafID] = unique(predict(trees{t}, testZ));
        pred = leafW{t}(leafID);
        F_test = F_test + params.eta * pred;
    end
    
    Scores(:,c) = 1 ./ (1 + exp(-F_test));  % probability for class c
end

% Pick class with highest score
[~, classIdx] = max(Scores, [], 2);
Classes = classLabels(classIdx);
end