function indices = CrosValIndex(Group, kf)
% CROSVALINDEX - Generates valid K-fold indices ensuring each fold has both classes.

    flag = false;
    n    = numel(Group);

    while ~flag
        indices = crossvalind('Kfold', n, kf);
        flag = true;

        for i = 1:kf
            Test  = (indices == i);
            Train = ~Test;

            if numel(unique(Group(Test))) < 2 || numel(unique(Group(Train))) < 2
                flag = false;
                break;
            end
        end
    end
end
