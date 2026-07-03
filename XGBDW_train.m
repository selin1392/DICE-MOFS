function model = XGBDW_train(trainX, trainY, W, k, alpha, beta, ...
                             xgbParams, numRound, distance)
% XGBDW_TRAIN  –  آموزش XGBoost با وزن دوگانه (global + local-kNN)
%
% INPUTS:
%   trainX     : (M×d)  ویژگی‌های آموزشی
%   trainY     : (M×1)  برچسب‌ها (عددی یا رشته‌ای)
%   W          : (M×1)  وزن بیرونی هر نمونه (مثلاً کیفیت یا اهمیت)
%   k          : تعداد همسایه‌ها برای بخش kNN
%   alpha      : ضریب وزن بیرونی  w = alpha*w2 + beta*w1   (پیش‌فرض 0.1)
%   beta       : ضریب وزن فاصله                            (پیش‌فرض 1)
%   xgbParams  : ساختار حاوی پارامترهای XGBoost
%   numRound   : تعداد دورهای Boosting                      (پیش‌فرض 200)
%   distance   : متریک فاصله برای kNN (پیش‌فرض 'euclidean')
%
% OUTPUT:
%   model      : ساختار شامل اشیای لازم برای پیش‌بینی

% ------ پیش‌فرض‌ها ------
if nargin < 9 || isempty(distance),  distance  = 'euclidean'; end
if nargin < 8 || isempty(numRound),  numRound  = 200;         end
if nargin < 7, xgbParams = struct;                            end
if nargin < 6 || isempty(beta),      beta      = 1;           end
if nargin < 5 || isempty(alpha),     alpha     = 0.1;         end

% اطمینان از شکل ستون‌ـبردار
trainY = trainY(:);
W      = W(:);

% --------- نگاشت برچسب‌ها به 1..C ----------
[labels, ~, trainYIdx] = unique(trainY, 'stable');   % trainYIdx ∈ {1..C}
nC = numel(labels);

% --------- آماده‌سازی داده برای XGBoost ----------
dtrain = xgb.DMatrix(single(trainX), 'label', single(trainYIdx-1), ...
                                      'weight', single(W.^2));  % W² مثل knn2w

% پارامترهای پایهٔ XGBoost برای چندکلاسه (softprob)
baseParams = struct('objective', 'multi:softprob', ...
                    'num_class', nC, ...
                    'eval_metric', 'mlogloss');
params = catstruct(baseParams, xgbParams);  %# requires Mapping Toolbox; یا خودتان merge کنید

% --------- آموزش ----------
bst = xgb.train(params, dtrain, numRound);

% --------- بسته‌بندی خروجی ----------
model.bst       = bst;
model.labels    = labels;
model.nC        = nC;
model.W2        = W.^2;
model.trainX    = single(trainX);
model.trainYIdx = trainYIdx;
model.k         = k;
model.alpha     = alpha;
model.beta      = beta;
model.distance  = distance;
end

function [Classes, Scores] = XGBDW_predict(model, testZ, gamma)
% XGBDW_PREDICT  –  ترکیب احتمال XGBoost و رأی kNN دووزنی
%
% INPUTS:
%   model  : خروجی XGBDW_train
%   testZ  : (N×d) نمونه‌های آزمون
%   gamma  : ضریب ترکیب (γ·P_xgb + (1-γ)·P_knn)   (پیش‌فرض 0.5)
%
% OUTPUTS:
%   Classes : (N×1) برچسب نهایی
%   Scores  : (N×C) احتمال هر کلاس

if nargin < 3 || isempty(gamma), gamma = 0.5; end

N   = size(testZ,1);
nC  = model.nC;

% ---------- احتمال XGBoost ----------
dtest = xgb.DMatrix(single(testZ));
p_xgb = predict(model.bst, dtest);           % بردار طول N*C
p_xgb = reshape(p_xgb, nC, N)';              % (N×C)

% ---------- احتمال kNN وزندار ----------
[Idx, Dist] = knnsearch(model.trainX, single(testZ), ...
                        'K', model.k, 'Distance', model.distance);
w1 = 1./(Dist + eps).^2;                     % w₁ = 1/d²
w2 = model.W2(Idx);                          % (N×k) وزن بیرونی مربّع
w  = model.alpha*w2 + model.beta*w1;         % ترکیب α و β

p_knn = zeros(N, nC, 'single');
for i = 1:N
    lbl = model.trainYIdx(Idx(i,:));         % برچسب همسایه‌ها (1..C)
    p_knn(i,:) = accumarray(lbl', w(i,:)', [nC 1], [], 0)'; %#ok<*AGROW>
end
p_knn = p_knn ./ sum(p_knn,2);

% ---------- ترکیب ----------
Scores = gamma * p_xgb + (1-gamma) * p_knn;
[~, idx] = max(Scores, [], 2);
Classes   = model.labels(idx);
end
