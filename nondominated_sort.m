function F = nondominated_sort(pop)
% NONDOMINATED_SORT - Perform non-dominated sorting on a population.
%
%   F = nondominated_sort(pop) returns a cell array F, where F{k} contains
%   the indices of the individuals belonging to the k-th Pareto front.
%
%   Each individual in pop is assumed to have a field:
%       pop(i).cost
%   which stores its objective vector.
%
%   This implementation follows the standard fast non-dominated sorting
%   mechanism commonly used in multi-objective evolutionary algorithms.

    num_pop = numel(pop);

    % Initialize domination structures
    domination_set = cell(1, num_pop);
    dominated_cnt  = zeros(1, num_pop);

    % First Pareto front
    F = cell(1, num_pop);
    F{1} = [];

    % Compare each pair of individuals only once
    for i = 1:num_pop
        for j = i+1:num_pop
            if dominates(pop(i).cost, pop(j).cost)
                domination_set{i} = [domination_set{i}, j];
                dominated_cnt(j) = dominated_cnt(j) + 1;
            elseif dominates(pop(j).cost, pop(i).cost)
                domination_set{j} = [domination_set{j}, i];
                dominated_cnt(i) = dominated_cnt(i) + 1;
            end
        end

        % Individuals not dominated by any other belong to the first front
        if dominated_cnt(i) == 0
            F{1} = [F{1}, i];
        end
    end

    % Generate subsequent fronts iteratively
    k = 1;
    while true
        Q = [];   % Store the indices of the next front

        for i = F{k}
            for j = domination_set{i}
                dominated_cnt(j) = dominated_cnt(j) - 1;
                if dominated_cnt(j) == 0
                    Q = [Q, j];
                end
            end
        end

        if isempty(Q)
            break;
        end

        F{k+1} = Q;
        k = k + 1;
    end

    % Remove unused preallocated cells
    F = F(1:k);
end

function d = dominates(cost_1, cost_2)
% DOMINATES - Check whether one solution dominates another.
%
%   d = dominates(cost_1, cost_2) returns true if cost_1 Pareto-dominates
%   cost_2 under minimization, i.e.:
%       1) cost_1 is no worse than cost_2 in all objectives, and
%       2) cost_1 is strictly better than cost_2 in at least one objective.

    d = all(cost_1 <= cost_2) && any(cost_1 < cost_2);
end
