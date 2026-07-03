function [Classes,Scores] = MyKnn(trainX, trainclassY,testZ, k)

% Classify using the Nearest neighbor algorithm

class               = unique(trainclassY);
N                   = size(testZ, 1);
Classes              = zeros(N, 1);
Scores               = zeros(N, 1);

mIdx = knnsearch(trainX,testZ,'K',k,'Distance','euclidean');
for i = 1:N
histclass       = hist(trainclassY(mIdx(i,:)), class);
[~, best]       = max(histclass);
Classes(i)       = class(best);

end



end



