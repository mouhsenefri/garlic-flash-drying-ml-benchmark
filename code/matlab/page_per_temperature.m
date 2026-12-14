% page_per_temperature.m
% Page thin-layer model  MR = exp(-k * t^n)  fitted separately at each
% inlet-air temperature by nonlinear regression (nlinfit) -> Table 7.
% (The evaluation of the Page model under the hold-out, cross-validation and
%  LOTO protocols is done in code/02_page_model.py.)
%
% Input : data/data.csv   (columns T ; t ; MR, decimal comma)
% Output: results/tables/page_table7_per_temperature_matlab.csv
% Run from the repository root or from code/matlab.
% Requires the Statistics and Machine Learning Toolbox (nlinfit).

here = fileparts(mfilename('fullpath'));
root = fullfile(here, '..', '..');
opts = detectImportOptions(fullfile(root, 'data', 'data.csv'), ...
    'Delimiter', ';', 'DecimalSeparator', ',');
D = readtable(fullfile(root, 'data', 'data.csv'), opts);
T  = D{:, 1};  t = D{:, 2};  MR = D{:, 3};

page = @(b, t) exp(-b(1) .* t.^b(2));          % b = [k; n]
temps = unique(T);
res = zeros(numel(temps), 8);                   % T k n N MSE RMSE MAE R2

for i = 1:numel(temps)
    s  = (T == temps(i));
    ti = t(s);  yi = MR(s);

    % initial values from the linear form ln(-ln MR) = ln k + n ln t
    ok = ti > 0 & yi > 1e-6 & yi < 1 - 1e-6;
    p  = polyfit(log(ti(ok)), log(-log(yi(ok))), 1);
    b0 = [exp(p(2)); p(1)];

    b    = nlinfit(ti, yi, page, b0);
    e    = yi - page(b, ti);
    MSE  = mean(e.^2);
    R2   = 1 - sum(e.^2) / sum((yi - mean(yi)).^2);
    res(i, :) = [temps(i), b(1), b(2), numel(yi), MSE, sqrt(MSE), mean(abs(e)), R2];

    fprintf('T = %g °C : k = %.4f, n = %.4f, R2 = %.2f %%, MSE = %.2e, MAE = %.3f\n', ...
            temps(i), b(1), b(2), 100*R2, MSE, mean(abs(e)));
end

out = array2table(res, 'VariableNames', {'T','k','n','N','MSE','RMSE','MAE','R2'});
outdir = fullfile(root, 'results', 'tables');
if ~exist(outdir, 'dir'); mkdir(outdir); end
writetable(out, fullfile(outdir, 'page_table7_per_temperature_matlab.csv'));
