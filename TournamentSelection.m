function index = TournamentSelection(K,N,varargin)
% TOURNAMENTSELECTION - Tournament selection.
%
%   index = TournamentSelection(K,N,fitness1,fitness2,...) returns the
%   indices of N selected solutions using K-tournament selection based on
%   one or more fitness criteria.
%
%   In each tournament, the candidate with the minimum fitness1 value is
%   preferred. If multiple candidates share the same fitness1 value, then
%   fitness2 is used as the tie-breaker, and so on.
%
%   Example:
%       index = TournamentSelection(2,100,FrontNo)
%
%   This implementation follows the ranking-based tournament selection
%   strategy used in PlatEMO.

%------------------------------- Copyright --------------------------------
% Copyright (c) 2023 BIMK Group. You are free to use PlatEMO for research
% purposes. All publications which use this platform or any code in the
% platform should acknowledge the use of "PlatEMO" and reference:
% Ye Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB
% platform for evolutionary multi-objective optimization [educational
% forum], IEEE Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

    % Ensure all fitness vectors are column vectors
    varargin = cellfun(@(S) reshape(S,[],1), varargin, 'UniformOutput', false);

    % Combine all fitness criteria and assign lexicographic ranks
    [Fit,~,Loc] = unique([varargin{:}], 'rows');
    [~,rank]    = sortrows(Fit);
    [~,rank]    = sort(rank);

    % Randomly generate K candidates for each of the N tournaments
    Parents = randi(length(varargin{1}), K, N);

    % Select the best candidate in each tournament according to rank
    [~,best] = min(rank(Loc(Parents)), [], 1);

    % Convert local winner positions to actual population indices
    index = Parents(best + (0:N-1) * K);
end
