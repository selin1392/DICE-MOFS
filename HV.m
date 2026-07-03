function [Score, Obj] = HV(Obj, PF)
% HV: Calculates the Hypervolume indicator to evaluate the quality of 
% the obtained non-dominated Pareto front.
%
% Reference:
%   Calculates exact HV for M < 4 using objective slicing, 
%   and estimates HV using Monte Carlo simulation with GPU acceleration for M >= 4.
%
% Inputs:
%   Obj - Matrix of objective values of the obtained front [N x M]
%   PF  - True Pareto Front (or reference boundary point) [1 x M]
% Output:
%   Score - Calculated Hypervolume metric value
%   Obj   - Normalized objective matrix

    %% Normalize the population according to the reference point
    [N, M] = size(Obj);
    fmin   = min(min(Obj, [], 1), zeros(1, M));
    fmax   = max(PF, [], 1) * 1.1;
    
    % Avoid division by zero if fmax equals fmin
    range = fmax - fmin;
    range(range == 0) = 1; 
    
    Obj = (Obj - repmat(fmin, N, 1)) ./ repmat(range, N, 1);
    Obj(any(Obj > 1, 2), :) = []; % Remove dominated solutions exceeding reference boundaries
    
    % Reference point is normalized to (1, 1, ..., 1)
    RefPoint = ones(1, M);
    
    if isempty(Obj)
        Score = 0;
    elseif M < 4
        %% Exact HV Calculation for M < 4
        pl = sortrows(Obj);
        S  = {1, pl};
        for k = 1 : M-1
            S_ = {};
            for i = 1 : size(S, 1)
                Stemp = Slice(cell2mat(S(i, 2)), k, RefPoint);
                for j = 1 : size(Stemp, 1)
                    temp(1) = {cell2mat(Stemp(j, 1)) * cell2mat(S(i, 1))};
                    temp(2) = Stemp(j, 2);
                    S_      = Add(temp, S_);
                end
            end
            S = S_;
        end
        Score = 0;
        for i = 1 : size(S, 1)
            p     = Head(cell2mat(S(i, 2)));
            Score = Score + cell2mat(S(i, 1)) * abs(p(M) - RefPoint(M));
        end
    else
        %% Monte Carlo Estimation for High Dimensions (M >= 4)
        SampleNum = 1000000;
        MaxValue  = RefPoint;
        MinValue  = min(Obj, [], 1);
        
        % Fast alternative to unifrnd using standard rand
        Samples = repmat(MinValue, SampleNum, 1) + ...
                  rand(SampleNum, M) .* repmat(MaxValue - MinValue, SampleNum, 1);
        
        % Enable GPU acceleration if compatible hardware is available
        if gpuDeviceCount > 0
            Samples = gpuArray(single(Samples));
            Obj     = gpuArray(single(Obj));
        end
        
        % Vectorized containment check
        for i = 1 : size(Obj, 1)
            drawnow();
            domi = true(size(Samples, 1), 1);
            m    = 1;
            while m <= M && any(domi)
                domi = domi & (Obj(i, m) <= Samples(:, m));
                m    = m + 1;
            end
            Samples(domi, :) = [];
        end
        
        % Estimate hypervolume based on fraction of non-dominated sample space
        Score = prod(MaxValue - MinValue) * (1 - size(Samples, 1) / SampleNum);
        
        % Bring score back to CPU if it was on GPU
        if isa(Score, 'gpuArray')
            Score = gather(Score);
        end
    end
end

%% ========================================================================
%  Helper Functions for Exact Slicing (M < 4)
%  ========================================================================

function S = Slice(pl, k, RefPoint)
    p  = Head(pl);
    pl = Tail(pl);
    ql = [];
    S  = {};
    while ~isempty(pl)
        ql  = Insert(p, k+1, ql);
        p_  = Head(pl);
        cell_(1, 1) = {abs(p(k) - p_(k))};
        cell_(1, 2) = {ql};
        S   = Add(cell_, S);
        p   = p_;
        pl  = Tail(pl);
    end
    ql = Insert(p, k+1, ql);
    cell_(1, 1) = {abs(p(k) - RefPoint(k))};
    cell_(1, 2) = {ql};
    S  = Add(cell_, S);
end

function ql = Insert(p, k, pl)
    flag1 = 0;
    flag2 = 0;
    ql    = [];
    hp    = Head(pl);
    while ~isempty(pl) && hp(k) < p(k)
        ql = [ql; hp];
        pl = Tail(pl);
        hp = Head(pl);
    end
    ql = [ql; p];
    m  = length(p);
    while ~isempty(pl)
        q = Head(pl);
        for i = k : m
            if p(i) < q(i)
                flag1 = 1;
            else
                if p(i) > q(i)
                    flag2 = 1;
                end
            end
        end
        if ~(flag1 == 1 && flag2 == 0)
            ql = [ql; Head(pl)];
        end
        pl = Tail(pl);
    end  
end

function p = Head(pl)
    if isempty(pl)
        p = [];
    else
        p = pl(1, :);
    end
end

function ql = Tail(pl)
    if size(pl, 1) < 2
        ql = [];
    else
        ql = pl(2:end, :);
    end
end

function S_ = Add(cell_, S)
    n = size(S, 1);
    m = 0;
    for k = 1 : n
        if isequal(cell_(1, 2), S(k, 2))
            S{k, 1} = cell2mat(S(k, 1)) + cell2mat(cell_(1, 1));
            m = 1;
            break;
        end
    end
    if m == 0
        S(n+1, :) = cell_(1, :);
    end
    S_ = S;     
end