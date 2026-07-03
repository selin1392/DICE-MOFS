function z = info_guided_crossover(x, y, weight, lambda)
% INFO_GUIDED_CROSSOVER - Generate offspring using weighted information
% from two parent solutions.
%
%   z = info_guided_crossover(x, y, weight, lambda) creates a binary
%   offspring vector z by combining parent solutions x and y with an
%   information-guided weighting scheme.
%
% Inputs:
%   x      - First parent binary vector
%   y      - Second parent binary vector
%   weight - Guidance weight vector
%   lambda - Balance factor between guidance weight and parent averaging
%
% Output:
%   z      - Offspring binary vector

    prob = lambda * weight + (1 - lambda) * (x + y) / 2;
    z = rand(size(x)) < prob;
end
