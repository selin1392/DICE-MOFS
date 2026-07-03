function Offspring = SetBVariations(Parent,Global)
% SETBVARIATIONS - Generate offspring using set-based logical variation
% operators for binary feature selection.
%
% This version replaces standard union/intersection-dominant recombination
% with XOR, XNOR, and symmetric-difference-based operators to improve
% structural diversity in the offspring population.

    Parents = cat(1,Parent.Position);
    mu = ((0.02 - 0.001) * Global.D) * (1 - Global.r) + 0.001 * Global.D;
    [N,D] = size(Parents);
    Offspring = zeros(N,D);

    for k = 1:2:N
        % Randomly select three parents
        i1 = randi([1 N]);
        i2 = randi([1 N]);
        i3 = randi([1 N]);

        % Parent solutions
        p1 = Parents(i1,:);
        p2 = Parents(i2,:);
        p3 = Parents(i3,:);

        % Apply set-based crossover
        [Offspring(k,:),Offspring(k+1,:)] = Crossover(p1,p2,p3);

        % Apply mutation
        Offspring(k,:)   = Mutate(Offspring(k,:),mu);
        Offspring(k+1,:) = Mutate(Offspring(k+1,:),mu);
    end
end

function [y1, y2] = Crossover(x1,x2,x3)
% CROSSOVER - Set-based crossover using XOR, XNOR, and symmetric difference.
%
% Operators:
%   XOR  : features selected in one parent but not the other
%   XNOR : features with identical inclusion status in both parents
%   Symmetric difference is equivalent to XOR in binary representation

    if rand > 0.5
        % Offspring 1: symmetric difference between x1 and x2
        y1 = xor(x1, x2);

        % Offspring 2: XNOR between x1 and x2
        y2 = ~xor(x1, x2);
    else
        % Use three-parent recombination for stronger diversity
        a1 = xor(x1, x2);
        a2 = xor(x1, x3);
        a3 = xor(x2, x3);

        % Offspring 1: combine pairwise symmetric differences
        y1 = a1 | a2;

        % Offspring 2: consensus complement among parents
        y2 = ~(a1 | a3);
    end

    % Convert logical arrays to double for consistency
    y1 = double(y1);
    y2 = double(y2);

    % Repair invalid all-zero solutions
    if sum(y1) == 0
        y1 = double(xor(x1, x2));
        if sum(y1) == 0
            y1 = randi([0 1],[1,numel(y1)]);
        end
    end

    if sum(y2) == 0
        y2 = double(~xor(x1, x2));
        if sum(y2) == 0
            y2 = randi([0 1],[1,numel(y2)]);
        end
    end

    % Avoid all-one solutions
    if numel(y1) == sum(y1)
        y1 = randi([0 1],[1,numel(y1)]);
    end
    if numel(y2) == sum(y2)
        y2 = randi([0 1],[1,numel(y2)]);
    end
end

function z = Mutate(X,mu)
% MUTATE - Binary mutation for feature subsets.
%
% Two mutation modes are used:
%   1) Add new features from unselected positions
%   2) Replace selected features with unselected ones

    nVar = numel(X);
    x = find(X);
    Temp = 1:nVar;
    Temp = setdiff(Temp,x);

    mu1 = 0.1 * rand();
    mu2 = mu;
    nVar1 = numel(Temp);

    if rand > 0.5
        % Add features
        nmu = ceil(mu1 * nVar1);
        if nmu > 0 && nVar1 > 0
            j = randsample(nVar1,nmu);
            y = sort([x,Temp(j)]);
        else
            y = x;
        end
    else
        % Replace selected features
        nVar2 = numel(x);
        nmu = ceil(mu2 * nVar2);
        nmu = min(nmu,nVar1);

        if nmu > 0 && nVar2 > 0 && nVar1 > 0
            j = randsample(nVar2,nmu);
            j1 = randsample(nVar1,nmu);
            x(j) = Temp(j1);
            y = sort(x);
        else
            y = x;
        end
    end

    z = zeros(1,nVar);
    z(y) = 1;

    % Repair degenerate solutions
    if sum(z) == 0 || sum(z) == numel(z)
        z = randi([0 1],[1,numel(z)]);
    end
end
