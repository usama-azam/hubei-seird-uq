# SEIRD model of COVID-19 in Hubei: parameter estimation and Monte Carlo uncertainty

MATLAB code, report and slides for fitting an SEIRD model to Hubei COVID-19 data. Four parameters (beta, sigma, gamma, delta) are estimated by weighted least squares. Their uncertainty is then measured by a Monte Carlo block bootstrap.

Author: Usama Azam (MS Artificial Intelligence, LUMS)

## What the code does

The model is SEIRD with recruitment (Lambda) and natural death (mu):

```
dS/dt = Lambda - beta*S*I/N - mu*S
dE/dt = beta*S*I/N - (sigma + mu)*E
dI/dt = sigma*E - (gamma + delta + mu)*I
dR/dt = gamma*I - mu*R
dD/dt = delta*I
N = S + E + I + R
R0 = beta*sigma / ((sigma + mu)(gamma + delta + mu))
```

1. Active cases `I(t) = confirmed - deaths - recovered` and cumulative deaths `D(t)` are fitted together. Each series is divided by its own maximum, so deaths count as much as active cases.
2. Only beta, sigma, gamma and delta are estimated. All initial conditions and demographic values are fixed.
3. The fit uses `lsqcurvefit` with 30 starting points (the first one is the paper's values) and `ode45`.
4. The Monte Carlo step resamples the residuals in blocks of 7 days (circular block bootstrap), builds 500 synthetic data sets and refits each one. The spread of the 500 estimates gives 95% intervals, CVs, correlations and bands on every curve.

## Repository layout

```
code/      Hubei_SEIR_IC_Estimation.m   the only script (estimation + Monte Carlo + figures)
           DATA.md                      format of the data file (add the file here)
report/    Hubei_SEIRD_Report.tex/.pdf  full report: equations, data, fixed and estimated values, code listing
figures/   fig_*.png                     figures from the run described below (used by the report)
slides/    Hubei_SEIRD_progress_slides.pdf   progress slides
```

## How to reproduce the results

**Requirements.** MATLAB R2018b or later with the Optimization Toolbox. The Parallel Computing Toolbox is optional.

1. Put the data file `hubei_COVID19_dataset.txt` in the `code/` folder. See `code/DATA.md` for the format (four numeric columns, no header: day, confirmed, deaths, recovered).
2. In MATLAB, go to the `code/` folder and run:
   ```matlab
   Hubei_SEIR_IC_Estimation
   ```
3. The script prints the estimates and the Monte Carlo tables, and draws seven figures (about 30 seconds for the 500 refits on a normal laptop).

Settings you can change are in section 13 of the script: `nMC`, `mcMethod` (`'bootstrap'` or `'parametric'`), `blockLen`, `alphaCI`, `nWorkers`.

To rebuild the report PDF: `cd report && latexmk -pdf Hubei_SEIRD_Report.tex` (it reads `../code/` and `../figures/`).

## Results to expect

Fixed values: N(0) = 1,380,000; E(0) = 8,500; I(0) = 399; R(0) = 28; D(0) = 17 (day 1); mu = 1/(76*365) per day; Lambda = 500 per day.

| Parameter | Estimate | 95% interval (500 bootstrap refits) | CV |
|---|---|---|---|
| beta | 0.9633 | 0.7563 to 1.4174 | 17.3% |
| sigma | 0.5215 | 0.3210 to 0.7820 | 22.1% |
| gamma | 0.6147 | 0.5190 to 0.7707 | 10.2% |
| delta | 0.00233 | 0.00214 to 0.00254 | 4.5% |
| gamma + delta | 0.6171 | 0.5213 to 0.7733 | 10.2% |
| R0 | 1.561 | 1.442 to 1.832 | 6.5% |

- Weighted SSE 0.677. All 30 starts reach the same optimum.
- Active cases: RMSE 2967.9, MAE 2340.0. Deaths: RMSE 221.3, MAE 169.3. Final deaths: observed 3221, model 3323.8.
- The point estimates are deterministic. The Monte Carlo numbers use `rng(1)`, so the same MATLAB version gives the same values. Other versions or a parallel run can change the last digits.

## Main findings and limits

- delta is well determined. beta, sigma and gamma are strongly correlated (beta with gamma +0.98, sigma with gamma -0.92, beta with sigma -0.90), so the data fix combinations of them better than each one alone. R0 is tighter than its parts.
- The residuals show a systematic pattern, so the model is not a perfect description of the data. The intervals reflect noise only and depend on the fixed initial values.

## Data and reference

- **Data:** `hubei_COVID19_dataset.txt`. Source: Johns Hopkins University (CSSE) COVID-19 data for Hubei province, China, as used in the paper below.
- **Paper whose model and starting values are used:** Ali, M., Shah, S. T. H., Imran, M., & Khan, A. (2020). The role of asymptomatic class, quarantine and isolation in the transmission of COVID-19. *Journal of Biological Dynamics*, 14(1), 389-408. [https://doi.org/10.1080/17513758.2020.1773000](https://doi.org/10.1080/17513758.2020.1773000). This repository does not reproduce its results exactly; it re-estimates parameters of a SEIRD model starting from the paper's values.
- Methods: Efron and Tibshirani (1993), *An Introduction to the Bootstrap*; Kunsch (1989), Annals of Statistics 17(3):1217-1241; Politis and Romano (1992), circular block bootstrap, in *Exploring the Limits of Bootstrap*, Wiley, 263-270.

## License

MIT, see `LICENSE`.
