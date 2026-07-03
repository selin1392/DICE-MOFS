function Score = IGD(Obj, PF)
% IGD - Computes the Inverted Generational Distance (IGD) metric.
%
%   Score = IGD(Obj, PF) calculates the IGD value between the obtained
%   objective set (Obj) and the true Pareto front (PF). A lower score 
%   indicates a better approximation of the true Pareto front in terms of 
%   both convergence and diversity.
%
%   Formula:
%       IGD = mean( min_distance(PF_i, Obj) )
%
% Inputs:
%   Obj   - Obtained objective matrix (size: N x M, where M is objectives)
%   PF    - True Pareto front matrix (size: K x M)
%
% Output:
%   Score - The computed IGD scalar value (returns NaN if inputs are empty)
%
% Reference:
%   Coello Coello, C. A., & Cruz Cortés, N. (2005). Solving multiobjective
%   optimization problems using an artificial immune system.

    % Safety Check: Handle cases where population or PF is empty
    if isempty(Obj) || isempty(PF)
        Score = NaN;
        return;
    end

    % Compute Euclidean distance from each point in PF to the closest point in Obj
    % min(..., [], 2) finds the minimum distance for each reference point in PF
    Distance = min(pdist2(PF, Obj), [], 2);
    
    % IGD is the average of these minimum distances
    Score = mean(Distance);
end
