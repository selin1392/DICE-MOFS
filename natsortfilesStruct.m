function [X, ndx] = natsortfilesStruct(X)
% NATSORTFILESSTRUCT: Natural-order sort of a structure array (e.g., from 'dir')
% based on the 'name' field.
%
% Inputs:
%   X   - Structure array containing a 'name' field
%
% Outputs:
%   X   - Sorted structure array
%   ndx - Sort indices mapping the original elements to the sorted output

    if isempty(X)
        ndx = [];
        return;
    end

    % Preallocate cell array for filenames to boost speed
    XX = cell(size(X, 1), 1);
    for i = 1:size(X, 1)
        XX{i} = X(i).name;
    end
    
    % Perform natural-order sorting on filenames
    [~, ndx] = natsortfiles(XX);
    X = X(ndx);
end

%% ========================================================================
%  Local Function 1: natsortfiles
%  ========================================================================
function [X, ndx, dbg] = natsortfiles(X, rgx, varargin)
% NATSORTFILES: Alphanumeric (natural-order) sort of a cell array of filenames.
% Splits paths into components [directories, filename, extension] and sorts them.

    assert(iscell(X), 'First input <X> must be a cell array.')
    tmp = cellfun('isclass', X, 'char') & cellfun('size', X, 1) < 2 & cellfun('ndims', X) < 3;
    assert(all(tmp(:)), 'First input <X> must be a cell array of strings (1xN character).')
    
    if nargin > 1
        varargin = [{rgx}, varargin];
    end
    
    % Extract fileparts: path, name, and extension
    [pth, fnm, ext] = cellfun(@fileparts, X(:), 'UniformOutput', false);
    
    % Split path into directory levels (handles both '/' and '\')
    pth = regexp(pth, '[^/\\\\]+', 'match'); 
    len = cellfun('length', pth);
    num = max(len);
    vec = cell(numel(len), 1);
    
    % Sort based on file extensions and base filenames
    if isempty(num)
        ndx = [];
        ids = [];
        dbg = {};
    elseif nargout < 3 % Fast execution mode
        [~, ndx] = natsort(ext, varargin{:});
        [~, ids] = natsort(fnm(ndx), varargin{:});
    else % Debugging mode (tracks alignment metrics)
        [~, ndx, dbg{num+2}] = natsort(ext, varargin{:});
        [~, ids, tmp] = natsort(fnm(ndx), varargin{:});
        [~, idd] = sort(ndx);
        dbg{num+1} = tmp(idd, :);
    end
    ndx = ndx(ids);
    
    % Sort by directory hierarchy (from deepest sub-directory upwards)
    for k = num:-1:1
        idx = (len >= k);
        vec(:) = {''};
        vec(idx) = cellfun(@(c) c(k), pth(idx));
        
        if nargout < 3
            [~, ids] = natsort(vec(ndx), varargin{:});
        else
            [~, ids, tmp] = natsort(vec(ndx), varargin{:});
            [~, idd] = sort(ndx);
            dbg{k} = tmp(idd, :);
        end
        ndx = ndx(ids);
    end
    
    % Format output shape to match the original layout
    ndx = reshape(ndx, size(X));
    X = X(ndx);
end

%% ========================================================================
%  Local Function 2: natsort
%  ========================================================================
function [X, ndx, dbg] = natsort(X, rgx, varargin)
% NATSORT: Natural-order sorting of alphanumeric strings.
% Segments numbers from non-numerical strings using RegEx and sorts them numerically.

    assert(iscell(X), 'First input <X> must be a cell array.')
    tmp = cellfun('isclass', X, 'char') & cellfun('size', X, 1) < 2 & cellfun('ndims', X) < 3;
    assert(all(tmp(:)), 'First input <X> must be a cell array of char row vectors (1xN char).')
    
    if nargin < 2 || (isnumeric(rgx) && isempty(rgx))
        rgx = '\d+';
    else
        assert(ischar(rgx) && ndims(rgx) < 3 && size(rgx, 1) == 1, ...
            'Second input <rgx> must be a regular expression (char row vector).')
    end
    
    % Parse optional parameters
    tmp = cellfun('isclass', varargin, 'char') & cellfun('size', varargin, 1) < 2 & cellfun('ndims', varargin) < 3;
    assert(all(tmp(:)), 'All optional arguments must be char row vectors (1xN char).')
    
    ccm = strcmpi(varargin, 'matchcase');
    ccx = strcmpi(varargin, 'ignorecase') | ccm;
    sdd = strcmpi(varargin, 'descend');
    sdx = strcmpi(varargin, 'ascend') | sdd;
    chb = strcmpi(varargin, 'char<num');
    chx = strcmpi(varargin, 'num<char') | chb;
    nab = strcmpi(varargin, 'NaN<num');
    nax = strcmpi(varargin, 'num<NaN') | nab;
    sfx = ~cellfun('isempty', regexp(varargin, '^%([bdiuoxfeg]|l[diuox])$'));
    
    % Validate that arguments are not overspecified
    nsAssert(1, varargin, sdx, 'Sort direction')
    nsAssert(1, varargin, chx, 'Char<->num')
    nsAssert(1, varargin, nax, 'NaN<->num')
    nsAssert(1, varargin, sfx, 'SSCANF format')
    nsAssert(0, varargin, ~(ccx | sdx | chx | nax | sfx))
    
    % Setup scan format for numeric matching
    if any(sfx)
        fmt = varargin{sfx};
        if strcmpi(fmt, '%b')
            cls = 'double';
        else
            cls = class(sscanf('0', fmt));
        end
    else
        fmt = '%f';
        cls = 'double';
    end
    
    % Identify and Split Numbers
    [mat, spl] = regexpi(X(:), rgx, 'match', 'split', varargin{ccx});
    
    nmx = numel(X);
    nmn = cellfun('length', mat);
    nms = cellfun('length', spl);
    mxs = max(nms);
    
    % Preallocate structures
    bon = bsxfun(@le, 1:mxs, nmn).';
    bos = bsxfun(@le, 1:mxs, nms).';
    arn = zeros(mxs, nmx, cls);
    ars = cell(mxs, nmx);
    ars(:) = {''};
    ars(bos) = [spl{:}];
    
    % Convert String Match to Double/Integer format
    if nmx
        tmp = [mat{:}];
        if strcmp(fmt, '%b')
            tmp = regexprep(tmp, '^0[Bb]', '');
            vec = cellfun(@(s) sum(pow2(s - '0', numel(s) - 1:-1:0)), tmp);
        else
            vec = sscanf(sprintf(' %s', tmp{:}), fmt);
        end
        assert(numel(vec) == numel(tmp), 'The %s format must return one value for each input number.', fmt)
    else
        vec = [];
    end
    
    % Setup Debug Output
    if nmx && nargout > 2
        dbg = cell(mxs, nmx);
        dbg(:) = {''};
        dbg(bon) = num2cell(vec);
        dbg = reshape(permute(cat(3, ars, dbg), [3, 1, 2]), [], nmx).';
        idf = [find(~all(cellfun('isempty', dbg), 1), 1, 'last'), 1];
        dbg = dbg(:, 1:idf(1));
    else
        dbg = {};
    end
    
    % Core Sorting Process
    if ~any(ccm)
        ars = lower(ars);
    end
    
    if nmx && any(chb) % Order policy: character before number
        boe = ~cellfun('isempty', ars(bon));
        for k = reshape(find(bon), 1, [])
            ars{k}(end+1) = char(65535);
        end
        [idr, idc] = find(bon);
        idn = sub2ind(size(bon), boe(:) + idr(:), idc(:));
        bon(:) = false;
        bon(idn) = true;
        arn(idn) = vec;
        bon(isnan(arn)) = ~any(nab);
        ndx = 1:nmx;
        
        if any(sdd)
            for k = mxs:-1:1
                [~, idx] = sort(nsGroup(ars(k, ndx)), 'descend'); ndx = ndx(idx);
                [~, idx] = sort(arn(k, ndx), 'descend');          ndx = ndx(idx);
                [~, idx] = sort(bon(k, ndx), 'descend');          ndx = ndx(idx);
            end
        else
            for k = mxs:-1:1
                [~, idx] = sort(ars(k, ndx));            ndx = ndx(idx);
                [~, idx] = sort(arn(k, ndx), 'ascend');  ndx = ndx(idx);
                [~, idx] = sort(bon(k, ndx), 'ascend');  ndx = ndx(idx);
            end
        end
    else % Order policy: number before character
        arn(bon) = vec;
        bon(isnan(arn)) = ~any(nab);
        if any(sdd)
            [~, ndx] = sort(nsGroup(ars(mxs, :)), 'descend');
            for k = mxs-1:-1:1
                [~, idx] = sort(arn(k, ndx), 'descend');          ndx = ndx(idx);
                [~, idx] = sort(bon(k, ndx), 'descend');          ndx = ndx(idx);
                [~, idx] = sort(nsGroup(ars(k, ndx)), 'descend'); ndx = ndx(idx);
            end
        else
            [~, ndx] = sort(ars(mxs, :));
            for k = mxs-1:-1:1
                [~, idx] = sort(arn(k, ndx), 'ascend');  ndx = ndx(idx);
                [~, idx] = sort(bon(k, ndx), 'ascend');  ndx = ndx(idx);
                [~, idx] = sort(ars(k, ndx));            ndx = ndx(idx);
            end
        end
    end
    
    ndx = reshape(ndx, size(X));
    X = X(ndx);
end

%% ========================================================================
%  Helper Functions (For Assertions and Grouping)
%  =======================================================================
function nsAssert(val, inp, idx, varargin)
% Throws an error if an options flag is parsed multiple times.
    if nnz(idx) > val
        tmp = {'Unknown input arguments', ' option may only be specified once. Provided inputs'};
        error('%s:%s', [varargin{:}, tmp{1+val}], sprintf('\n''%s''', inp{idx}))
    end
end

function grp = nsGroup(vec)
% Groups a cell array of strings (equivalent to [~,~,grp] = unique(vec))
    [sorted_vec, idx] = sort(vec);
    grp = cumsum([true, ~strcmp(sorted_vec(1:end-1), sorted_vec(2:end))]);
    grp(idx) = grp;
end
