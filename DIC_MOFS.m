function [BestSolotion, EP] = DIC_MOFS(Global)
% DIC_MOFS: Many-Objective Set-Based Evolutionary Algorithm with Dice Similarity
% for Feature Selection (FS) in high-dimensional datasets.
%
% Input:
%   Global - Structure containing configurations and hyper-parameters
% Output:
%   BestSolotion - The non-dominated front solutions (Pareto-optimal set)
%   EP           - Evaluation performance metrics (IGD, HV, NFE)

    %% Generate random population using Dice Similarity check
    P = DiceInitialization(Global);
    NFE = 0;
    BestSolotion = P;
    A = P; % Archive initialization
    
    % Pre-allocate tracking arrays for speed
    igd = zeros(1, Global.MaxIt);
    hv = zeros(1, Global.MaxIt);

    %% Main Optimization Loop
    for i = 1:Global.MaxIt
        % Dynamic parameter adaptation (r: normalized generation ratio)
        Global.r = i / Global.MaxIt;
        Global.mu1 = ((0.02 - 0.001) * Global.D) * (1 - Global.r) + 0.001 * Global.D;
        Global.mu = 0.05 * (1 - Global.r) + 0.001;
        
        % Generate offspring using set variation operators
        [Offspring, A] = SetVariations(P, A, Global);
        
        % Select the next generation using NSGA-II/SDR based environmental selection
        [P, FrontNo] = EnvironmentalSelection([P; Offspring; A], Global.N);
        BestSolotion = P(FrontNo == 1);

        % Extract costs of the best solutions for performance tracking
        Costs = cat(1, BestSolotion.Cost);
        [~, SO] = sort(mean(Costs(:, 1:3), 2));
        
        % Truncate cost matrix to calculate online IGD and HV
        if numel(SO) > 5
            Costs = Costs(SO(1:5), :);
        elseif numel(SO) > 3
            Costs = Costs(SO(1:end-3), :);
        end
           
        % Compute IGD and HV metrics relative to the ideal reference point
        igd(i) = IGD(Costs, [0 0 0 0]);
        hv(i) = HV(Costs, 1 - [0 0 0 0]);
        NFE = NFE + numel(Offspring);
        
        % Command window logging
        disp(['Iteration: ', num2str(i), ...
              ' | IGD = ', num2str(igd(i)), ' | HV = ', num2str(hv(i))]);
    end
    
    % Store final performance metrics
    EP.igd = igd(end);
    EP.hv = hv(end);
    EP.NFE = NFE;
end

function [pop, Global] = DiceInitialization(Global)
% DiceInitialization: Initializes the population ensuring phenotypic diversity
% by verifying that the Dice Similarity (DS) between candidates is below a threshold.

    nPop = Global.N;
    CostFunction = Global.CostFunction;
    
    % Define structured individual template
    empty_individual.Position = [];
    empty_individual.Cost = [];
    empty_individual.Objectives = [];
    empty_individual.AllObjectives = [];
    empty_individual.Mean = [];
    empty_individual.STD = [];
    empty_individual.NFS = [];
    empty_individual.Others = [];

    pop = repmat(empty_individual, nPop, 1);

    % Initialize the first individual randomly
    i = 1;
    pop(i).Position = randi([0, 1], [1, Global.D]);
    [pop(i).Cost, out] = CostFunction(pop(i).Position);
    pop(i).NFS = sum(pop(i).Position);
    pop(i).Objectives = 1 - pop(i).Cost;
    pop(i).AllObjectives = out.AllObjectives;
    pop(i).Mean = mean(1 - pop(i).Cost);
    pop(i).STD = std(1 - pop(i).Cost);
    pop(i).Others = out;
    
    % Initialize subsequent population using Dice Similarity validation
    while i < nPop
        % Generate a candidate mask
        x = rand(1, Global.D);
        x = x < (0.1 + 0.9 * rand);
        
        % Extract already accepted solutions
        X = cat(1, pop(1:i).Position);
        Sim = Dice_coefficient(X, x);
        
        % Add candidate only if similarity to existing population is low (prevents diversity decay)
        if Sim < Global.Sim
            i = i + 1;
            pop(i).Position = x;
            [pop(i).Cost, out] = CostFunction(pop(i).Position);
            pop(i).NFS = sum(pop(i).Position);
            pop(i).Objectives = 1 - pop(i).Cost;
            pop(i).AllObjectives = out.AllObjectives;
            pop(i).Mean = mean(1 - pop(i).Cost);
            pop(i).STD = std(1 - pop(i).Cost);
            pop(i).Others = out;
        end
    end
end

function CrowdDis = CrowdingDistance(PopObj, FrontNo)
% CrowdingDistance: Calculates the crowding distance for each solution front-by-front 
% to ensure diverse distribution along the Pareto front.

    [N, M] = size(PopObj);
    CrowdDis = zeros(1, N);
    Fronts = setdiff(unique(FrontNo), inf);
    
    for f = 1:length(Fronts)
        Front = find(FrontNo == Fronts(f));
        Fmax  = max(PopObj(Front, :), [], 1);
        Fmin  = min(PopObj(Front, :), [], 1);
        
        % Normalize crowding distance updates across objectives
        for i = 1:M
            [~, Rank] = sortrows(PopObj(Front, i));
            CrowdDis(Front(Rank(1)))   = inf; % Boundary solutions get infinite distance
            CrowdDis(Front(Rank(end))) = inf;
            
            for j = 2:(length(Front) - 1)
                norm_range = Fmax(i) - Fmin(i);
                if norm_range > 0
                    CrowdDis(Front(Rank(j))) = CrowdDis(Front(Rank(j))) + ...
                        (PopObj(Front(Rank(j+1)), i) - PopObj(Front(Rank(j-1)), i)) / norm_range;
                end
            end
        end
    end
end

function [Population, FrontNo, CrowdDis] = EnvironmentalSelection(Population, N)
% EnvironmentalSelection: Reconstructs next-generation population based on 
% non-dominated sorting and crowding/sparsity measurements.

    %% Normalization & Duplicate Filtering
    PopObj = cat(1, Population.Cost);
    Decs = cat(1, Population.Position);
    
    % Remove duplicate solutions in decision space
    [~, U_Decs, ~] = unique(Decs, 'rows');
    Population = Population(U_Decs);
    PopObj = PopObj(U_Decs, :);

    % Remove duplicate solutions in objective space (rounded to 6 decimals for numerical stability)
    [~, u_idx] = unique(round(PopObj, 6), 'rows');
    PopObj = PopObj(u_idx, :);
    Population = Population(u_idx);
    N = min(N, length(Population));

    %% Non-dominated Sorting
    [FrontNo, MaxFNo] = NDSort(PopObj, N);

    %% Crowding Distance computation
    CrowdDis = CrowdingDistance(PopObj, FrontNo);

    %% Selection strategies for boundary boundary-filling
    Next = FrontNo < MaxFNo;
    NormalSelection = 0; % SDR-based selection flag

    if NormalSelection
        Last = find(FrontNo == MaxFNo);
        [~, Rank] = sort(CrowdDis(Last), 'descend');
        Next(Last(Rank(1:N - sum(Next)))) = true;
    else
        Objs = sum(PopObj(:, 1:end-1), 2);
        Candidate = (FrontNo == MaxFNo);
        
        % Sparsity-aware vertical diversity sorting
        while sum(Next) < N
            S = Objs(Next);
            IC = find(Candidate);
            [~, ID] = sort(CrowdDis(IC), 'descend');
            IC = IC(ID);
            C = Objs(IC);
            
            Div_Vert = zeros(1, length(C));
            for i = 1:length(C)
                Div_Vert(i) = sum(S == C(i));
            end
            
            [~, IDiv_Vert] = sort(Div_Vert);
            IS = IC(IDiv_Vert(1));
            
            % Update selection mask
            Next(IS) = true;
            Candidate(IS) = false;
        end
    end

    %% Final Population Slicing
    Population = Population(Next);
    FrontNo    = FrontNo(Next);
    CrowdDis   = CrowdDis(Next);
end

function [NewPop, Archive] = SetVariations(Parent, Archive, Global)
% SetVariations: Creates offspring via binary set operators and integrates 
% new solutions into the archive, preserving elite structures based on performance.

    %% Perform Set-based Mutation and Crossover
    Offspring = SetBVariations(Parent, Global);
    
    % Ensure diversity using Dice similarity screening
    Offspring = DiceSimiarity(Archive, Offspring, Global);
    
    %% Evaluation phase
    CostFunction = Global.CostFunction;
    [Costs, Out] = CostFunction(Offspring);

    nnPop = size(Offspring, 1);
    
    % Pre-allocate offspring structure array
    NewPop.Position = [];      NewPop.Cost = [];
    NewPop.Objectives = [];    NewPop.NFS = [];
    NewPop.Others = [];        NewPop.Mean = [];
    NewPop.STD = [];           NewPop.AllObjectives = [];
    NewPop = repmat(NewPop, nnPop, 1);
    
    % Map evaluation values to structure fields
    for i = 1:nnPop
        NewPop(i).Position = Offspring(i, :);
        NewPop(i).Cost = Costs(i, :);
        NewPop(i).Objectives = 1 - Costs(i, :);
        NewPop(i).AllObjectives = Out(i).AllObjectives;
        NewPop(i).NFS = sum(NewPop(i).Position);
        NewPop(i).Others = Out(i);
        NewPop(i).Mean = mean(1 - Costs(i, 1:end-1));
        NewPop(i).STD = std(1 - Costs(i, 1:end-1));
    end
    
    % Archive maintenance: Keep only the best-performing individuals
    Archive = [Archive; NewPop];
    if numel(Archive) > nnPop
        [~, SO] = sort(cat(1, Archive.Mean), 'descend');
        Archive = Archive(SO(1:nnPop));
    end
end

function Offspring = SetBVariations(Parent, Global)
% SetBVariations: Orchestrates binary crossover and mutation processes 
% on selected parent individuals.

    Parents = cat(1, Parent.Position);
    mu = Global.mu;
    [N, D] = size(Parents);
    Offspring = zeros(N, D);
    
    for k = 1:2:N
        % Select 3 distinct random parents for set operations
        i1 = randi([1, N]);
        i2 = randi([1, N]);
        i3 = randi([1, N]);

        p1 = Parents(i1, :);
        p2 = Parents(i2, :);
        p3 = Parents(i3, :);

        % Execute Set Crossover
        [Offspring(k, :), Offspring(k+1, :)] = Crossover(p1, p2, p3);
        
        % Execute Set Mutation
        Offspring(k, :)   = Mutate(Offspring(k, :), mu);
        Offspring(k+1, :) = Mutate(Offspring(k+1, :), mu);
    end
end

function [y1, y2] = Crossover(x1, x2, x3)
% Crossover: Custom logic using set-theoretic operations (XOR, XNOR, Intersection, Union)
% to optimize feature selection exploration/exploitation dynamics.

    if rand < 0.5
        y1 = xor(x1, x2);
        y2 = (x1 .* x2); % Set intersection
    else
        if rand < 0.5
            y1 = (x1 .* (x2 .* x3)); % Multiple intersection
        else
            y1 = (x1 | (x2 | x3));   % Set union
        end
        y2 = xor(x1, xor(x2, x3));   % Symmetric difference
        
        % Validate that offspring are not empty/all-zero sets
        if sum(y2) == 0
            y2 = xor(x2, x3);
        end
        if sum(y1) == 0
            y1 = xor(x1, x3);
        end
        
        % Prevent saturated profiles (all features selected - forces dimensionality reduction)
        if numel(y1) == sum(y1)
            y1 = ~xor(x1, x3);
        end
        if numel(y2) == sum(y2)
            y2 = ~xor(x2, x3);
        end
    end
end

function z = Mutate(X, mu)
% Mutate: Adaptively introduces variation in feature selection solutions.

    nVar = numel(X);
    x = find(X);
    Temp = 1:nVar;
    Temp = setdiff(Temp, x);
    
    mu1 = 0.1 * rand();
    mu2 = mu;
    nVar1 = numel(Temp);
    
    if rand > 0.5
        nmu = ceil(mu1 * nVar1);
        j = randsample(nVar1, nmu);
        y = sort([x, Temp(j)]);
    else
        nVar2 = numel(x);
        nmu = ceil(mu2 * nVar2);
        nmu = min(nmu, nVar1);
        j = randsample(nVar2, nmu);
        j1 = randsample(nVar1, nmu);
        x(j) = Temp(j1);
        y = sort(x);
    end
    
    z = zeros(1, nVar);
    z(y) = 1;
    
    % Edge case recovery: Prevent all zeros or all ones
    if sum(z) == 0 || sum(z) == numel(z)
        z = randi([0, 1], [1, numel(z)]);
    end
end

function [FrontNo, MaxFNo] = NDSort(PopObj, nSort)
% NDSort: Fast and efficient non-dominated sorting implementation.

    [PopObj, ~, Loc] = unique(PopObj, 'rows');
    Table   = histcounts(Loc, 1:(max(Loc) + 1));
    [N, M]   = size(PopObj);
    FrontNo = inf(1, N);
    MaxFNo  = 0;
    
    while sum(Table(FrontNo < inf)) < min(nSort, length(Loc))
        MaxFNo = MaxFNo + 1;
        for i = 1:N
            if FrontNo(i) == inf
                Dominated = false;
                for j = (i-1):-1:1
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
    FrontNo = FrontNo(:, Loc);
end