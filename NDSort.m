function [FrontNo, MaxFNo] = NDSort(PopObj, N)
% NDSORT - Non-dominated sorting based on efficient non-dominated sort (ENS).
%
%   FrontNo = NDSort(PopObj, N) performs non-dominated sorting on PopObj,
%   where PopObj is the matrix of objective values (each row corresponds to
%   an individual), and N is the minimum number of individuals to be sorted.
%   FrontNo(i) represents the front number of the i-th individual.
%   Individuals that remain unsorted are assigned a front number of inf.
%
%   [FrontNo, MaxFNo] = NDSort(...) also returns the maximum front number
%   identified during sorting (excluding inf).
%
%   This implementation selects between:
%     1) ENS-SS (Sequential Search) for lower dimensions or smaller populations.
%     2) T-ENS (Tree-based ENS) for high-dimensional many-objective spaces.
%
% References:
%   [1] X. Zhang, Y. Tian, R. Cheng, and Y. Jin, "An efficient approach to
%       nondominated sorting for evolutionary multiobjective optimization,"
%       IEEE Transactions on Evolutionary Computation, 2015, 19(2): 201-213.
%   [2] X. Zhang, Y. Tian, R. Cheng, and Y. Jin, "A decision variable
%       clustering based evolutionary algorithm for large-scale many-objective
%       optimization," IEEE Transactions on Evolutionary Computation, 2018.

    nSort = N;
    [N, M] = size(PopObj);
    
    % Select sorting strategy based on population size and objective count
    if M < 3 || N < 500
        % Use efficient non-dominated sort with sequential search (ENS-SS)
        [FrontNo, MaxFNo] = ENS_SS(PopObj, nSort);
    else
        % Use tree-based efficient non-dominated sort (T-ENS)
        [FrontNo, MaxFNo] = T_ENS(PopObj, nSort);
    end
end

%% ========================================================================
%  Local Function 1: ENS_SS (Efficient Non-dominated Sort - Sequential Search)
%  ========================================================================
function [FrontNo, MaxFNo] = ENS_SS(PopObj, nSort)
% Sequential search-based non-dominated sorting optimized for low-dimensional spaces.

    % Remove duplicate solutions to avoid redundant comparisons
    [PopObj, ~, Loc] = unique(PopObj, 'rows');
    
    % Calculate frequency of unique solutions using modern histcounts
    Table = histcounts(Loc, 1:(max(Loc) + 1));
    [N, M] = size(PopObj);
    FrontNo = inf(1, N);
    MaxFNo = 0;
    
    % Sequentially assign fronts until sorted count reaches nSort
    while sum(Table(FrontNo < inf)) < min(nSort, length(Loc))
        MaxFNo = MaxFNo + 1;
        for i = 1 : N
            if FrontNo(i) == inf
                Dominated = false;
                for j = i-1 : -1 : 1
                    if FrontNo(j) == MaxFNo
                        m = 2;
                        while m <= M && PopObj(i, m) >= PopObj(j, m)
                            m = m + 1;
                        end
                        Dominated = (m > M);
                        if Dominated || M == 2
                            break;
                        end
                    end
                end
                if ~Dominated
                    FrontNo(i) = MaxFNo;
                end
            end
        end
    end
    
    % Map unique solution fronts back to the original population indices
    FrontNo = FrontNo(:, Loc);
end

%% ========================================================================
%  Local Function 2: T_ENS (Tree-based Efficient Non-dominated Sort)
%  ========================================================================
function [FrontNo, MaxFNo] = T_ENS(PopObj, nSort)
% Tree-structure based sorting optimized for many-objective optimization (MaOPs).

    % Remove duplicate solutions
    [PopObj, ~, Loc] = unique(PopObj, 'rows');
    
    % Calculate frequency of unique solutions using modern histcounts
    Table = histcounts(Loc, 1:(max(Loc) + 1));
    [N, M] = size(PopObj);
    FrontNo = inf(1, N);
    MaxFNo = 0;
    
    % Preallocate tree structures
    Forest    = zeros(1, N);
    Children  = zeros(N, M-1);
    LeftChild = zeros(1, N) + M;
    Father    = zeros(1, N);
    Brother   = zeros(1, N) + M;
    
    % Sort objectives to build comparison hierarchies
    [~, ORank] = sort(PopObj(:, 2:M), 2, 'descend');
    ORank     = ORank + 1;
    
    % Iterative tree traversal to assign front ranks
    while sum(Table(FrontNo < inf)) < min(nSort, length(Loc))
        MaxFNo = MaxFNo + 1;
        root = find(FrontNo == inf, 1);
        Forest(MaxFNo) = root;
        FrontNo(root) = MaxFNo;
        
        for p = 1 : N
            if FrontNo(p) == inf
                Pruning = zeros(1, N);
                q = Forest(MaxFNo);
                while true
                    m = 1;
                    while m < M && PopObj(p, ORank(q, m)) >= PopObj(q, ORank(q, m))
                        m = m + 1;
                    end
                    if m == M
                        break;
                    else
                        Pruning(q) = m;
                        if LeftChild(q) <= Pruning(q)
                            q = Children(q, LeftChild(q));
                        else
                            while Father(q) && Brother(q) > Pruning(Father(q))
                                q = Father(q);
                            end
                            if Father(q)
                                q = Children(Father(q), Brother(q));
                            else
                                break;
                            end
                        end
                    end
                end
                
                % Update tree structures if individual p is non-dominated
                if m < M
                    FrontNo(p) = MaxFNo;
                    q = Forest(MaxFNo);
                    while Children(q, Pruning(q))
                        q = Children(q, Pruning(q));
                    end
                    Children(q, Pruning(q)) = p;
                    Father(p) = q;
                    if LeftChild(q) > Pruning(q)
                        Brother(p) = LeftChild(q);
                        LeftChild(q) = Pruning(q);
                    else
                        bro = Children(q, LeftChild(q));
                        while Brother(bro) < Pruning(q)
                            bro = Children(q, Brother(bro));
                        end
                        Brother(p) = Brother(bro);
                        Brother(bro) = Pruning(q);
                    end
                end
            end
        end
    end
    
    % Map unique solution fronts back to the original population indices
    FrontNo = FrontNo(:, Loc);
end
