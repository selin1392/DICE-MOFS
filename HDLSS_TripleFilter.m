function [Train_new, Test_new, idx] = HDLSS_TripleFilter(Inputs, Targets, TestData, percent)
% ------------------------------------------------------------------
% Hybrid HDLSS Filter: Welch-t + Fisher Score + ReliefF + Rank Fusion
% Ultra-stable for 2k–20k feature genomics datasets
% No fuzzy logic, fully vectorized where possible
% ------------------------------------------------------------------

X = Inputs;          % N × D
Y = Targets;

nFeat = size(X,2);
K = max(1, round(percent*nFeat));

%% ---------------------------------------------------------------
%% 1) Welch t-test (vectorized)
%% ---------------------------------------------------------------
X1 = X(Y==1,:);
X0 = X(Y==0,:);

n1 = size(X1,1);
n0 = size(X0,1);

m1 = mean(X1,1);
m0 = mean(X0,1);

v1 = var(X1,0,1);
v0 = var(X0,0,1);

t_stat = abs(m1 - m0) ./ sqrt(v1./n1 + v0./n0 + eps);
score_t = t_stat ./ max(t_stat);

%% ---------------------------------------------------------------
%% 2) Fisher Score (vectorized)
%% ---------------------------------------------------------------
mu_all = mean(X,1);

fisher = ((m1 - mu_all).^2 + (m0 - mu_all).^2) ./ ...
         (v1 + v0 + eps);

score_fisher = fisher ./ max(fisher);

%% ---------------------------------------------------------------
%% 3) ReliefF (fast version for HDLSS)
%% ---------------------------------------------------------------
% Choose 20 random samples to approximate ReliefF
numRef = min(20, size(X,1));

ref_idx = randperm(size(X,1), numRef);
score_relief = zeros(1,nFeat);

for i = 1:numRef
    xi = X(ref_idx(i),:);
    yi = Y(ref_idx(i));

    % Nearest hit (same class)
    same = find(Y==yi);
    same(same==ref_idx(i)) = [];
    if isempty(same), continue; end
    [~,h] = min(sum((X(same,:) - xi).^2,2));
    hit = X(same(h),:);

    % Nearest miss (other class)
    other = find(Y~=yi);
    [~,m] = min(sum((X(other,:) - xi).^2,2));
    miss = X(other(m),:);

    score_relief = score_relief + (abs(miss - xi) - abs(hit - xi));
end

score_relief = score_relief ./ (max(abs(score_relief)) + eps);

%% ---------------------------------------------------------------
%% 4) Rank fusion (Borda Count)
%% ---------------------------------------------------------------
% Convert scores to ranks
[~, r1] = sort(score_t, 'descend');
[~, r2] = sort(score_fisher, 'descend');
[~, r3] = sort(score_relief, 'descend');

r_t     = zeros(1,nFeat); r_t(r1) = 1:nFeat;
r_f     = zeros(1,nFeat); r_f(r2) = 1:nFeat;
r_rel   = zeros(1,nFeat); r_rel(r3) = 1:nFeat;

% Borda fusion (lower score = better)
RankFusion = r_t + r_f + r_rel;

% final ranking
[~, idxRank] = sort(RankFusion, 'ascend');

idx = idxRank(1:K);

%% ---------------------------------------------------------------
%% 5) Apply selection
%% ---------------------------------------------------------------
Train_new = [Inputs(:, idx) Targets];
Test_new  = [TestData(:, idx) TestData(:, end)];

end
