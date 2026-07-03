function [pop,Global] = FinalEvaluations(pop,Global)
% FINALEVALUATIONS - Perform final evaluation on the population.
%
%   [pop,Global] = FinalEvaluations(pop,Global) re-evaluates the population
%   to compute and standardize all objective fields. It handles potential
%   case-sensitivity discrepancies in the input structure's fields.
%
% Inputs:
%   pop    - Population structure array
%   Global - Structure containing global parameters (e.g., CostFunction)
%
% Outputs:
%   pop    - Evaluated population structure array with standard objective fields
%   Global - Updated global configuration structure

    CostFunction = Global.CostFunction;
    numInds = numel(pop);

    for i = 1:numInds
        % Safe extraction of position supporting both lowercase and uppercase fields
        if isfield(pop(i), 'position')
            pos = pop(i).position;
        elseif isfield(pop(i), 'Position')
            pos = pop(i).Position;
        else
            error('FinalEvaluations:PositionNotFound', 'Individual structure lacks a valid Position field.');
        end
        pop(i).Position = pos;

        % Safe extraction of cost supporting both lowercase and uppercase fields
        if isfield(pop(i), 'cost')
            c = pop(i).cost;
        elseif isfield(pop(i), 'Cost')
            c = pop(i).Cost;
        else
            error('FinalEvaluations:CostNotFound', 'Individual structure lacks a valid Cost field.');
        end
        pop(i).Cost = c(:)'; % Force transpose to ensure horizontal vector format

        % Re-evaluate using cost function
        [~, out] = CostFunction(pos);

        % Update metrics and structured fields
        pop(i).NFS           = sum(pos);
        pop(i).Objectives    = 1 - pop(i).Cost;
        pop(i).AllObjectives = out.AllObjectives;
        
        % Statistical summaries based on computed Objectives
        pop(i).Mean          = mean(pop(i).Objectives);
        pop(i).STD           = std(pop(i).Objectives);
        pop(i).Others        = out;
    end
end
