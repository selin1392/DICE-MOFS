function [pop,Global] = Initialization(Global)
% INITIALIZATION - Create initial population for the evolutionary process.
%
%   [pop,Global] = Initialization(Global) generates an initial population
%   of binary solutions. Each individual consists of:
%       .Position       - binary feature subset
%       .Cost           - cost of the solution
%       .Objectives     - 1 - Cost (mapped for maximization-based metrics)
%       .AllObjectives  - additional objective information
%       .Mean           - mean of objective values
%       .STD            - standard deviation of objective values
%       .NFS            - number of selected features
%       .Others         - raw details returned by CostFunction
%
%   Crossover and mutation population sizes are also initialized here.

    nPop = Global.N;
    CostFunction = Global.CostFunction;

    % Template for individuals
    empty_individual.Position      = [];
    empty_individual.Cost          = [];
    empty_individual.Objectives    = [];
    empty_individual.AllObjectives = [];
    empty_individual.Mean          = [];
    empty_individual.STD           = [];
    empty_individual.NFS           = [];
    empty_individual.Others        = [];

    % ----------- Crossover and Mutation Population Sizes -----------
    pCrossover = 0.5;
    Global.nCrossover = 2 * round(pCrossover * nPop / 2);   % Keep even number

    pMutation = 0.5;
    Global.nMutation = 2 * round(pMutation * nPop);         % Keep even number

    % ----------- Allocate population memory -----------
    pop = repmat(empty_individual, nPop, 1);

    % ----------- Initialize individuals -----------
    for i = 1:nPop
        % Random binary solution with probabilistic activation rate
        pop(i).Position = rand(1, Global.D) < (rand * 0.99);

        % Evaluate cost and auxiliary outputs
        [pop(i).Cost, out] = CostFunction(pop(i).Position);

        % Structural information
        pop(i).NFS           = sum(pop(i).Position);

        % Convert cost to objectives (if cost is minimization)
        pop(i).Objectives    = 1 - pop(i).Cost;

        % Additional objective info
        pop(i).AllObjectives = out.AllObjectives;

        % Basic statistical descriptors
        pop(i).Mean          = mean(pop(i).Objectives);
        pop(i).STD           = std(pop(i).Objectives);

        % Store all other data returned by CostFunction
        pop(i).Others        = out;
    end
end
