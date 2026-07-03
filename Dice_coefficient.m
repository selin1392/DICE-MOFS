function [s,xs] = Dice_coefficient(A,B)
% DICE_COEFFICIENT - Compute the Dice similarity coefficient between a matrix 
% of binary vectors and a reference binary vector.
%
%   [s,xs] = Dice_coefficient(A,B) calculates the pairwise Dice similarity
%   between each row of matrix A and the binary row vector B. It returns
%   the maximum similarity score and the corresponding row vector from A.
%
% Inputs:
%   A  - Matrix of binary reference solutions (size: M x D)
%   B  - Query binary row vector (size: 1 x D)
%
% Outputs:
%   s  - Maximum Dice similarity score (scalar, range: [0, 1])
%   xs - The row vector from A that achieved the maximum similarity score

    [n, D] = size(A);

    % Ensure B is a row vector
    B = B(:)';

    % Replicate B to match the number of rows in A
    % (Using implicit expansion or repmat for older MATLAB versions)
    if cellfun(@str2double, regexp(version, '\d+\.\d+', 'match')) >= 9.0
        % Efficient implicit expansion (MATLAB R2016b and later)
        intersection_sum = sum(A & B, 2);
        union_sum        = sum(A, 2) + sum(B, 2);
    else
        % Fallback for older MATLAB versions
        B_rep = repmat(B, n, 1);
        intersection_sum = sum(A & B_rep, 2);
        union_sum        = sum(A, 2) + sum(B_rep, 2);
    end

    % Calculate standard Dice coefficient: 2 * |A ∩ B| / (|A| + |B|)
    % Added eps to prevent division-by-zero if both subsets are completely empty
    scores = (2 .* intersection_sum) ./ (union_sum + eps);

    % Find the maximum similarity and its corresponding vector
    [s, id] = max(scores);
    xs = A(id, :);
end
