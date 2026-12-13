function Hubei_SEIR_IC_Estimation
% ================================================================
% HUBEI COVID-19 SEIRD MODEL  (SEIR + cumulative deaths)
% Estimate model parameters ONLY, then quantify their uncertainty
% by Monte Carlo (bootstrap) simulation.
% All initial conditions and demographic parameters are FIXED.
%
% Estimated parameters:
%   beta, sigma, gamma, delta
%
% Data fitted TOGETHER:
%   (1) active cases  I(t)  = confirmed - deaths - recovered
%   (2) cumulative deaths D(t)
%
% Why deaths are added:
%   Active cases alone only fix the SUM (gamma + delta), so gamma and
%   delta cannot be separated. The equation dD/dt = delta*I links
%   delta directly to the deaths data, so delta becomes identifiable.
%
% Fixed initial conditions:
%   N0 = 1380000, E0 = 8500, I0 = 399, R0 = 28, D0 = deaths on day 1
%
% Fixed demography:
%   mu = 1/(76*365),  Lambda = 500   (N(t) <= Lambda/mu is respected)
%
% Objective: weighted least squares. Each series is divided by its own
% maximum so that deaths (max ~ 3e3) are not ignored next to active
% cases (max ~ 5e4).
%
% MONTE CARLO UNCERTAINTY (section 13):
%   1. Take the residuals of the best fit.
%   2. Build nMC synthetic data sets = best-fit curve + resampled noise
%      ('bootstrap' = resample residuals in blocks of days,
%       'parametric' = Gaussian noise with the same standard deviation).
%   3. Re-estimate [beta,sigma,gamma,delta] on every synthetic data set.
%   4. The spread of the nMC estimates gives the standard errors and
%      95% confidence intervals of the parameters, of gamma+delta and
%      of R0. Running the model with every estimate gives the
%      uncertainty bands on all the figures.
% ================================================================

clc;
close all;
rng(1);

opts = odeset('RelTol',1e-8,'AbsTol',1e-8);

%% 1. LOAD DATA
% columns: day, confirmed, deaths, recovered

cases = load('hubei_COVID19_dataset.txt');

tdata = cases(:,1);
confirmed = cases(:,2);
deaths = cases(:,3);
recovered = cases(:,4);

Idata = confirmed - deaths - recovered;   % active cases
Ddata = deaths;                           % cumulative deaths

tfit = tdata;
Ifit = Idata;
Dfit = Ddata;
n = numel(tfit);

%% 2. FIXED INITIAL CONDITIONS

N0 = 1380000;
E0 = 8500;
I0 = 399;
R0_init = 28;
D0 = Dfit(1);                  % deaths on the first day (from data)
S0 = N0 - E0 - I0 - R0_init;

% state order: [S; E; I; R; D]
y0 = [S0; E0; I0; R0_init; D0];

%% 3. FIXED DEMOGRAPHIC PARAMETERS

mu = 1/(76*365);
Lambda = 500;

%% 4. PARAMETERS TO BE ESTIMATED

% Parameter order:
% p = [beta, sigma, gamma, delta]

p_initial = [1.248, 0.546, 0.603, 0.065];

% Lower and upper bounds
lb = [0.01, 0.01, 0.01, 0.00000001];
ub = [2.00, 1, 1, 0.1];

%% 5. WEIGHTS (put both series on a 0-1 scale)

wI = max(Ifit);
wD = max(Dfit);

% Stacked, scaled data vector: [active cases ; deaths]
ydata = [Ifit(:)/wI ; Dfit(:)/wD];

%% 6. OPTIMIZATION SETTINGS

lsqopts = optimoptions('lsqcurvefit', ...
    'Display','off', ...
    'FunctionTolerance',1e-10, ...
    'StepTolerance',1e-10, ...
    'OptimalityTolerance',1e-10, ...
    'MaxFunctionEvaluations',10000, ...
    'MaxIterations',2000);

% Model function (returns stacked, scaled [I ; D])
fun = @(p,t) solve_obs(t,p,y0,opts,mu,Lambda,wI,wD);

%% 7. MULTI-START PARAMETER ESTIMATION

nstart = 30;

p_all = zeros(nstart,4);
sse_all = inf(nstart,1);

for k = 1:nstart

    if k == 1
        % Original parameter values from the paper
        p0 = p_initial;
    else
        % Random initial parameter values
        p0 = lb + rand(1,4).*(ub-lb);
    end

    try

        [pk,sk] = lsqcurvefit( ...
            fun,p0,tfit,ydata,lb,ub,lsqopts);

        p_all(k,:) = pk;
        sse_all(k) = sk;

    catch
        fprintf('Start %d failed.\n',k);
    end
end

%% 8. SELECT BEST ESTIMATED PARAMETERS

[sse,kbest] = min(sse_all);

if ~isfinite(sse)
    error('All optimization starts failed.');
end

p_est = p_all(kbest,:);

beta_est  = p_est(1);
sigma_est = p_est(2);
gamma_est = p_est(3);
delta_est = p_est(4);

%% 9. SOLVE MODEL USING ESTIMATED PARAMETERS

Y = solve_model(tfit,y0,p_est,opts,mu,Lambda);

I_model = Y(:,3);
D_model = Y(:,5);

resI = Ifit(:) - I_model;      % residuals in original units
resD = Dfit(:) - D_model;

RMSE_I = sqrt(mean(resI.^2));
MAE_I  = mean(abs(resI));
RMSE_D = sqrt(mean(resD.^2));
MAE_D  = mean(abs(resD));

%% 10. CALCULATE BASIC REPRODUCTION NUMBER

R0_num = (beta_est*sigma_est)/ ...
    ((sigma_est+mu)*(gamma_est+delta_est+mu));

%% 11. DISPLAY RESULTS

fprintf('\n============================================\n');
fprintf('     SEIRD PARAMETER ESTIMATION RESULTS\n');
fprintf('     (active cases + cumulative deaths)\n');
fprintf('============================================\n');

fprintf('\nFIXED INITIAL CONDITIONS:\n');

fprintf('S0 = %.5f\n',S0);
fprintf('E0 = %.5f\n',E0);
fprintf('I0 = %.5f\n',I0);
fprintf('R0 = %.5f\n',R0_init);
fprintf('D0 = %.5f  (from data, day 1)\n',D0);

fprintf('\nFIXED DEMOGRAPHIC PARAMETERS:\n');

fprintf('N0 = %.0f\n',N0);
fprintf('mu = %.8e per day\n',mu);
fprintf('Lambda = %.5f people/day\n',Lambda);
fprintf('Lambda/mu = %.0f  (upper bound for N(t))\n',Lambda/mu);

fprintf('\nESTIMATED MODEL PARAMETERS:\n');

fprintf('beta  = %.8f\n',beta_est);
fprintf('sigma = %.8f\n',sigma_est);
fprintf('gamma = %.8f\n',gamma_est);
fprintf('delta = %.8f\n',delta_est);
fprintf('gamma + delta = %.8f\n',gamma_est+delta_est);

fprintf('\nMODEL FIT STATISTICS:\n');

fprintf('Weighted SSE (objective) = %.8f\n',sse);
fprintf('Active cases : RMSE = %.5f , MAE = %.5f\n',RMSE_I,MAE_I);
fprintf('Deaths       : RMSE = %.5f , MAE = %.5f\n',RMSE_D,MAE_D);
fprintf('Final deaths: observed = %.0f , model = %.1f\n', ...
    Dfit(end),D_model(end));

fprintf('\nBASIC REPRODUCTION NUMBER:\n');

fprintf('R0 = %.6f\n',R0_num);

fprintf('\nMULTI-START CONVERGENCE:\n');

good = sse_all <= 1.01*sse;

fprintf('%d of %d starts reached within 1%% of best SSE.\n', ...
    sum(good),nstart);

% Do the good starts also agree on the PARAMETERS?
pg = p_all(good,:);
names = {'beta','sigma','gamma','delta'};
fprintf('Parameter range over these starts (min  -  max):\n');
for j = 1:4
    fprintf('  %-6s %.6f  -  %.6f\n',names{j},min(pg(:,j)),max(pg(:,j)));
end

fprintf('============================================\n');

%% 12. CHECK PARAMETER BOUNDS

if any(abs(p_est-lb)<1e-6) || any(abs(p_est-ub)<1e-6)
    warning('At least one estimated parameter is at a bound.');
end

%% 13. MONTE CARLO UNCERTAINTY QUANTIFICATION

% ---- user settings -------------------------------------------------
nMC      = 500;         % number of Monte Carlo replicates (use 1000+ for final results)
mcMethod = 'bootstrap'; % 'bootstrap'  = resample the fit residuals
                        % 'parametric' = Gaussian noise, same std as residuals
blockLen = 7;           % bootstrap block length in days (1 = ordinary iid
                        % resampling; 7 keeps day-to-day correlation of the
                        % residuals, which gives more honest intervals)
alphaCI  = 0.05;        % 0.05 -> 95% intervals
nWorkers = 0;           % 0 = serial loop; e.g. 4 = parfor with 4 workers
                        % (needs Parallel Computing Toolbox)
% --------------------------------------------------------------------

plo = 100*alphaCI/2;            % lower percentile (2.5)
phi = 100*(1 - alphaCI/2);      % upper percentile (97.5)
cl  = 100*(1 - alphaCI);        % confidence level in % (95)

% Best-fit curve and residuals in the SCALED space used by the optimiser
yfit  = [I_model(:)/wI ; D_model(:)/wD];
resIs = (Ifit(:) - I_model(:))/wI;
resDs = (Dfit(:) - D_model(:))/wD;
resIs = resIs - mean(resIs);              % centre the residuals
resDs = resDs - mean(resDs);
sdI = std(resIs);
sdD = std(resDs);

% ---- 13a. build all synthetic data sets (done first so that the
%           random numbers do not depend on the loop below) ------------
ysimAll = zeros(nMC,2*n);
for k = 1:nMC
    switch lower(mcMethod)
        case 'bootstrap'
            idx = draw_indices(n,blockLen);   % same days for I and D
            eI = resIs(idx);                  % keeps the I-D correlation
            eD = resDs(idx);
        case 'parametric'
            eI = sdI*randn(n,1);
            eD = sdD*randn(n,1);
        otherwise
            error('mcMethod must be ''bootstrap'' or ''parametric''.');
    end
    ysimAll(k,:) = (yfit + [eI ; eD]).';
end

% ---- 13b. re-estimate the parameters on every synthetic data set ----
fprintf('\nRunning Monte Carlo (%s, nMC = %d) ...\n',mcMethod,nMC);
tMC = tic;

pMC    = nan(nMC,4);
flagMC = zeros(nMC,1);

parfor (k = 1:nMC, nWorkers)
    pk_try = nan(1,4);
    ef = 0;
    try
        % warm start at the best-fit parameters
        [pk_try,~,~,ef] = lsqcurvefit( ...
            fun,p_est,tfit,ysimAll(k,:).',lb,ub,lsqopts);
    catch
        pk_try = nan(1,4);
        ef = -99;
    end
    pMC(k,:)  = pk_try;
    flagMC(k) = ef;
end

okMC = flagMC > 0 & all(isfinite(pMC),2);
pOK  = pMC(okMC,:);
nOK  = size(pOK,1);

fprintf('Done in %.1f s. %d of %d replicates converged.\n', ...
    toc(tMC),nOK,nMC);

if nOK < 20
    error('Too few Monte Carlo replicates converged (%d).',nOK);
end

% ---- 13c. derived quantities and summary statistics ----------------
R0_mc = (pOK(:,1).*pOK(:,2)) ./ ...
    ((pOK(:,2)+mu).*(pOK(:,3)+pOK(:,4)+mu));

qnames = {'beta','sigma','gamma','delta','gamma+delta','R0'};
qest   = [p_est, gamma_est+delta_est, R0_num];
qval   = [pOK, pOK(:,3)+pOK(:,4), R0_mc];

qmean = mean(qval,1);
qstd  = std(qval,0,1);
qmed  = pctl(qval,50);
qci   = pctl(qval,[plo phi]);          % 2-by-6 : [lower ; upper]

fprintf('\n=====================================================================\n');
fprintf('   MONTE CARLO UNCERTAINTY  (%s, %d replicates, %g%% intervals)\n', ...
    mcMethod,nOK,cl);
fprintf('=====================================================================\n');
fprintf('%-12s %11s %11s %11s %11s %11s %8s\n', ...
    'Quantity','Estimate','MC mean','MC std','CI lower','CI upper','CV(%)');
for j = 1:6
    fprintf('%-12s %11.6f %11.6f %11.6f %11.6f %11.6f %8.2f\n', ...
        qnames{j},qest(j),qmean(j),qstd(j),qci(1,j),qci(2,j), ...
        100*qstd(j)/abs(qmean(j)));
end

% How many replicates ended on a bound? (a pile-up at a bound means the
% parameter is poorly identified and its interval is not reliable)
atBound = mean(abs(pOK-lb) < 1e-6 | abs(pOK-ub) < 1e-6, 1);
fprintf('\nFraction of replicates ending ON a bound:\n');
for j = 1:4
    fprintf('  %-6s %5.1f %%\n',names{j},100*atBound(j));
end

% Correlation between estimated parameters (identifiability check)
C = corrcoef(pOK);
fprintf('\nCorrelation matrix of the parameter estimates:\n');
fprintf('         %9s %9s %9s %9s\n',names{:});
for j = 1:4
    fprintf('  %-6s %9.4f %9.4f %9.4f %9.4f\n',names{j},C(j,:));
end
fprintf('=====================================================================\n');

% ---- 13d. uncertainty bands for the model curves -------------------
tplot = linspace(tfit(1),tfit(end),500);
nt    = numel(tplot);

Yplot = solve_model(tplot,y0,p_est,opts,mu,Lambda);   % best-fit curve

Ymc = nan(nOK,nt,5);
for j = 1:nOK
    try
        Yj = solve_model(tplot,y0,pOK(j,:),opts,mu,Lambda);
        if size(Yj,1) == nt
            Ymc(j,:,:) = permute(Yj,[3 1 2]);
        end
    catch
    end
end
badRow = any(isnan(Ymc(:,:,1)),2);
Ymc(badRow,:,:) = [];
nBand = size(Ymc,1);

% (i) band from PARAMETER uncertainty only
bandY = cell(1,5);
for k = 1:5
    bandY{k} = pctl(Ymc(:,:,k),[plo 50 phi]);   % rows: lower, median, upper
end

% (ii) PREDICTION band = parameter uncertainty + observation noise
resI0 = wI*resIs;                         % centred residuals, original units
resD0 = wD*resDs;
Ipred = Ymc(:,:,3) + resI0(randi(n,nBand,nt));
Dpred = Ymc(:,:,5) + resD0(randi(n,nBand,nt));
predI = max(pctl(Ipred,[plo phi]),0);     % counts cannot be negative
predD = max(pctl(Dpred,[plo phi]),0);

%% 14. PLOT ACTIVE CASES FIT (with uncertainty)

figure(1);

h1 = bar(tfit,Ifit, ...
    'FaceColor',[0.2 0.2 0.8], ...
    'FaceAlpha',0.35, ...
    'EdgeColor','none');

hold on;

h2 = draw_band(tplot,predI(1,:),predI(2,:),[1 0.6 0.6],0.35);
h3 = draw_band(tplot,bandY{3}(1,:),bandY{3}(3,:),[0.85 0.1 0.1],0.35);
h4 = plot(tplot,Yplot(:,3),'r-','LineWidth',2);

xlabel('Time (Days)');
ylabel('Active Cases I(t)');

title(sprintf('SEIRD Estimation: R_0 = %.4f  [%.4f, %.4f]', ...
    R0_num,qci(1,6),qci(2,6)));

legend([h1 h2 h3 h4], ...
    {'Observed Data', ...
     sprintf('%g%% prediction interval',cl), ...
     sprintf('%g%% CI (parameter uncertainty)',cl), ...
     'Estimated SEIRD Model'}, ...
    'Location','northeast');

grid on;
box on;
hold off;

%% 15. PLOT CUMULATIVE DEATHS FIT (with uncertainty)

figure(2);

h1 = bar(tfit,Dfit, ...
    'FaceColor',[0.2 0.2 0.8], ...
    'FaceAlpha',0.35, ...
    'EdgeColor','none');

hold on;

h2 = draw_band(tplot,predD(1,:),predD(2,:),[1 0.6 0.6],0.35);
h3 = draw_band(tplot,bandY{5}(1,:),bandY{5}(3,:),[0.85 0.1 0.1],0.35);
h4 = plot(tplot,Yplot(:,5),'r-','LineWidth',2);

xlabel('Time (Days)');
ylabel('Cumulative Deaths D(t)');

title(sprintf('Deaths Fit: \\delta = %.5f  [%.5f, %.5f]', ...
    delta_est,qci(1,4),qci(2,4)));

legend([h1 h2 h3 h4], ...
    {'Observed Deaths', ...
     sprintf('%g%% prediction interval',cl), ...
     sprintf('%g%% CI (parameter uncertainty)',cl), ...
     'Estimated SEIRD Model'}, ...
    'Location','southeast');

grid on;
box on;
hold off;

%% 16. RESIDUAL PLOTS

figure(3);

subplot(2,1,1);
stem(tfit,resI,'filled','LineWidth',1);
hold on;
yline(0,'k--','LineWidth',1.2);
xlabel('Time (Days)');
ylabel('Residuals (active cases)');
title('Residual Analysis: Active Cases');
grid on;
box on;
hold off;

subplot(2,1,2);
stem(tfit,resD,'filled','LineWidth',1);
hold on;
yline(0,'k--','LineWidth',1.2);
xlabel('Time (Days)');
ylabel('Residuals (deaths)');
title('Residual Analysis: Cumulative Deaths');
grid on;
box on;
hold off;

%% 17. SEIRD COMPARTMENT DYNAMICS (with uncertainty bands)

figure(4);

labels = {'Susceptible S(t)', ...
          'Exposed E(t)', ...
          'Infectious I(t)', ...
          'Recovered R(t)', ...
          'Deaths D(t)'};

for k = 1:5

    subplot(2,3,k);

    hb = draw_band(tplot,bandY{k}(1,:),bandY{k}(3,:),[0.85 0.1 0.1],0.30);
    hold on;
    hl = plot(tplot,Yplot(:,k),'LineWidth',1.8);

    xlabel('Time (Days)');
    ylabel(labels{k});

    title(labels{k});

    if k == 1
        legend([hl hb],{'Best fit',sprintf('%g%% CI',cl)}, ...
            'Location','best');
    end

    grid on;
    box on;
    hold off;

end

%% 18. MULTI-START SSE

figure(5);

semilogy(1:nstart,sse_all,'bo-', ...
    'LineWidth',1.3,'MarkerFaceColor','b');

hold on;

yline(sse,'r--','Best SSE','LineWidth',1.5);

xlabel('Optimization Start');
ylabel('Weighted SSE');

title('Multi-Start Optimization Performance');

grid on;
box on;
hold off;

%% 19. MONTE CARLO DISTRIBUTIONS OF PARAMETERS AND R0

figure(6);

xl = {'\beta','\sigma','\gamma','\delta','\gamma + \delta','R_0'};

for j = 1:6

    subplot(2,3,j);

    histogram(qval(:,j),'Normalization','pdf', ...
        'FaceColor',[0.2 0.2 0.8],'FaceAlpha',0.45, ...
        'EdgeColor','none');
    hold on;

    xline(qest(j),'r-','LineWidth',2);        % best-fit estimate
    xline(qci(1,j),'k--','LineWidth',1.3);    % CI lower
    xline(qci(2,j),'k--','LineWidth',1.3);    % CI upper

    xlabel(xl{j});
    ylabel('Density');
    title(sprintf('%.4g  [%.4g, %.4g]',qest(j),qci(1,j),qci(2,j)));

    if j == 1
        legend({'MC samples','Estimate',sprintf('%g%% CI',cl)}, ...
            'Location','best');
    end

    grid on;
    box on;
    hold off;

end

%% 20. PARAMETER CORRELATIONS (pairwise Monte Carlo scatter)

figure(7);

[~,AX] = plotmatrix(pOK);
pn = {'\beta','\sigma','\gamma','\delta'};
for j = 1:4
    AX(j,1).YLabel.String = pn{j};
    AX(4,j).XLabel.String = pn{j};
end

end

%% ================================================================
% MODEL OUTPUT FOR PARAMETER ESTIMATION
% Returns the stacked, scaled vector [ I/wI ; D/wD ] (2n-by-1)
% ================================================================

function out = solve_obs(t,p,y0,opts,mu,Lambda,wI,wD)

    Y = solve_model(t,y0,p,opts,mu,Lambda);

    out = [Y(:,3)/wI ; Y(:,5)/wD];

end

%% ================================================================
% SOLVE SEIRD MODEL
% ================================================================

function Y = solve_model(t,y0,p,opts,mu,Lambda)

    [~,Y] = ode45( ...
        @(t,y) ODE_system(t,y,p,mu,Lambda), ...
        t(:),y0,opts);

end

%% ================================================================
% SEIRD DIFFERENTIAL EQUATIONS
% D = cumulative deaths. Dead people leave the population, so
% N = S+E+I+R (D is NOT included in N).
% ================================================================

function dy = ODE_system(~,y,p,mu,Lambda)

    beta  = p(1); sigma = p(2); gamma = p(3); delta = p(4);
    S = y(1); E = y(2); I = y(3); R = y(4);     % y(5) = D

    N = S+E+I+R;

    foi = beta*I/N;
    dS = Lambda-foi*S-mu*S;
    dE = foi*S-(sigma+mu)*E;
    dI = sigma*E-(gamma+delta+mu)*I;
    dR = gamma*I-mu*R;
    dD = delta*I;
    dy = [dS; dE; dI; dR; dD];

end

%% ================================================================
% MONTE CARLO HELPERS
% ================================================================

function idx = draw_indices(n,L)
% Circular block bootstrap: n day-indices made of blocks of L
% consecutive days (L = 1 gives ordinary resampling with replacement).

    L  = max(1,round(L));
    nb = ceil(n/L);
    starts = randi(n,nb,1);
    idx = mod(starts + (0:L-1) - 1, n) + 1;   % nb-by-L, wraps around
    idx = reshape(idx.',[],1);
    idx = idx(1:n);

end

function q = pctl(X,p)
% Percentiles of the columns of X (no Statistics Toolbox needed).
% X : m-by-k data, p : percentiles in [0,100]. Returns numel(p)-by-k.

    X = sort(X,1);
    m = size(X,1);
    p = p(:);
    pos = 1 + (m-1)*p/100;
    lo = floor(pos);
    hi = ceil(pos);
    w = pos - lo;
    q = X(lo,:).*(1-w) + X(hi,:).*w;

end

function h = draw_band(t,lo,hi,col,a)
% Shaded band between lo and hi.

    h = fill([t(:); flipud(t(:))],[lo(:); flipud(hi(:))], ...
        col,'FaceAlpha',a,'EdgeColor','none');

end
