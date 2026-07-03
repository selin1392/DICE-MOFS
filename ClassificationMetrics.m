function [O, Result] = ClassificationMetrics(CM)
% ClassificationMetrics:
% Computes performance measures including:
% Accuracy, Sensitivity (Recall), Specificity, Precision, F1-score,
% AUC, G-mean, and Kappa for binary or multi-class classification.
%
% Inputs:
%   CM - Confusion Matrix (nC x nC)
%
% Outputs:
%   O       - Vector of aggregated objective values
%   Result  - Struct of detailed performance metrics

    nC = size(CM, 1);

    %% -------------------------------------------------------------
    %  Compute TP, FP, FN, TN for binary and multi-class settings
    % --------------------------------------------------------------
    switch nC
        case 2  % Binary classification
            TP = CM(1,1);
            FN = CM(1,2);
            FP = CM(2,1);
            TN = CM(2,2);
        otherwise
            TP = zeros(1,nC);
            FN = zeros(1,nC);
            FP = zeros(1,nC);
            TN = zeros(1,nC);
            Total = sum(CM(:));

            for i = 1:nC
                TP(i) = CM(i,i);
                FN(i) = sum(CM(i,:)) - TP(i);
                FP(i) = sum(CM(:,i)) - TP(i);
                TN(i) = Total - TP(i) - FP(i) - FN(i);
            end
    end

    %% -------------------------------------------------------------
    %  Basic class counts
    % --------------------------------------------------------------
    P = TP + FN;
    N = FP + TN;

    % Avoid division by zero warnings
    P(P==0) = eps;
    N(N==0) = eps;

    %% -------------------------------------------------------------
    %  Compute core metrics
    % --------------------------------------------------------------
    accuracy    = (TP + TN) ./ (P + N);
    Sensitivity = TP ./ P;           % Recall
    Specificity = TN ./ N;
    Precision   = TP ./ (TP + FP + eps);

    %% AUC (balanced accuracy component)
    AUC = 0.5 * (Sensitivity + Specificity);

    %% G-mean
    Gmean = sqrt(Sensitivity .* Specificity);

    %% -------------------------------------------------------------
    %  Kappa coefficient
    % --------------------------------------------------------------
    if nC == 2
        pox = accuracy;   % Observed agreement
        Px = sum(P); TPx=sum(TP); FPx=sum(FP); TNx=sum(TN); FNx=sum(FN); Nx=sum(N);

        pex = ((Px*(TPx+FPx)) + (Nx*(FNx+TNx))) / ( (TPx+TNx+FPx+FNx)^2 );
        kappa_overall = [(pox-pex)/(1-pex); (pex-pox)/(1-pox)];
        kappa = max(kappa_overall);
    else
        po = accuracy;
        pe = ((P.*(TP+FP)) + (N.*(FN+TN))) ./ ( (TP+TN+FP+FN).^2 );
        kappa = max([(po-pe)./(1-pe); (pe-po)./(1-po)]);
    end

    %% -------------------------------------------------------------
    %  F1-score (beta = 1)
    % --------------------------------------------------------------
    beta = 1;
    F1_score = ( (1+beta^2) * (Sensitivity .* Precision) ) ./ ...
               ( (beta^2)*Precision + Sensitivity + eps );

    %% -------------------------------------------------------------
    %  Build Reference Results (per-class)
    % --------------------------------------------------------------
    RefResult.AccuracyInTotal = accuracy';
    RefResult.Sensitivity     = Sensitivity';
    RefResult.Specificity     = Specificity';
    RefResult.Precision       = Precision';
    RefResult.F1_score        = F1_score';
    RefResult.Kappa           = kappa';
    RefResult.AUC             = AUC';
    RefResult.TP              = TP';
    RefResult.FP              = FP';
    RefResult.FN              = FN';
    RefResult.TN              = TN';
    RefResult.Gmean           = Gmean';

    %% -------------------------------------------------------------
    %  Aggregated Results (averaged across classes)
    % --------------------------------------------------------------
    if nC == 2
        Result.Accuracy = accuracy;
    else
        Result.Accuracy = sum(accuracy);
    end

    Result.Sensitivity = mean(Sensitivity);
    Result.Specificity = mean(Specificity);
    Result.Precision   = mean(Precision);
    Result.F1_score    = mean(F1_score);
    Result.AUC         = mean(AUC);
    Result.Gmean       = mean(Gmean);
    Result.kappa       = mean(kappa);
    Result.RefResult   = RefResult;

    %% -------------------------------------------------------------
    %  Summary vector O (ordered for MOFS usage):
    %  [Acc, Sens, Spec, Prec, F1, AUC, Gmean]
    % --------------------------------------------------------------
    O = [Result.Accuracy, Result.Sensitivity, Result.Specificity, ...
         Result.Precision, Result.F1_score, Result.AUC, Result.Gmean];
end
