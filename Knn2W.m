function [Classes,Scores] = Knn2W(trainX, trainY,testZ, k,W)

% Classify using the Weighted Nearest neighbor algorithm

class               = unique(trainY);
nC = numel(class);
N                   = size(testZ, 1);
Classes              = zeros(N, 1);
Scores               = zeros(N, nC);

% [mIdx,mD] = knnsearch(trainX,testZ,'K',k,'Distance','seuclidean');
% if sum(sum(isnan(mD)))>1
[mIdx,mD] = knnsearch(trainX,testZ,'K',k,'Distance','euclidean');
% end
w1 = (mD.^(-2));
% w1 = w1./sum(w1,2);/sum((w2))
W = W.^2;
for i = 1:N
    w2 = (W(mIdx(i,:)))';
    w = (0.1*w2 + 1*w1(i,:));
    ClassesNeg = trainY(mIdx(i,:));
    vote = zeros(1,nC);
    for x = 1:nC % number of classes
         vote(x) = sum(w(ClassesNeg == x));
    end
    [~,Classes(i)] = max(vote);
    Scores(i,:) = vote;
end

end