---
title: "Sparse Sensor Placement for Classification and Regression in NYISO DART Spread Virtual Bidding"
author:
  - "Patrick Smith (University of Washington)"
  - "Tyler Darwin (University of Washington)"
date: "November 2026"
abstract: |
  Two-settlement wholesale electricity markets exhibit clustered, non-Gaussian price divergences between Day-Ahead and Real-Time Locational Based Marginal Prices (DART spreads) driven by binding transmission constraints and forecast errors [@borenstein2002measuring; @longstaff2004electricity; @christensen2012forecasting; @galarneauvincent2023foreseeing]. Prior modal analyses of wholesale power networks, including our NYISO Dynamic Mode Decomposition (DMD) study [@smith2026dartdmd] and related Koopman and forced spectral formulations [@elmore2021learning; @proctor2016dmdc; @mohan2018widearea], establish that grid-wide DART spreads evolve on a low-order dynamical manifold, with 98.0% of statewide 559-bus variance residing on a rank-25 Proper Orthogonal Decomposition (POD) subspace and forced rank-12 DMD with Control (DMDc) achieving 3.12 Annual Sharpe under 30-day refitting. Motivated by this low-order structure, we replace opaque, high-dimensional full-grid models with sparse physical sensor placement to build a compact, explainable virtual bidding framework for N.Y.C. (Zone J) across 59,958 hourly observations (2020–2024 train/validation, 2025–2026 out-of-sample test) under a strict 48-hour causal filtration ($\mathcal{F}_{D-1,05:00}$) and \$0.50/MWh transaction hurdle [@nyiso2024virtual; @hubert2026trading]. Because three-class tail discrimination requires isolating only the $K-1=2$ discriminant directions governing Zone J rather than reconstructing all $r=25$ statewide POD modes, Sparse Sensor Placement Optimization for Classification (SSPOC) [@brunton2016sspoc] achieves peak performance with just $p=20$ generator buses ($p < r$, 3.6% of the grid) and zero exogenous covariates, reaching 3.56 Annual Sharpe (+\$35,246.10 Cum PnL, \$7,595.29 Max DD) under a 30-day refit Multinomial Logit classifier. SSPOC outperforms whole-grid reconstruction (QR-Pivoting) [@manohar2018data] and target-directed continuous sparse regression (POD-Lasso + Ridge, 1.78 Sharpe at $p=20$ with AR lags) by learning an explicit abstention state that halves trading turnover (48.9% vs. 80.0%), while achieving statistical parity in expected hourly return with the canonical 1,019-feature Lasso-Estimated Autoregressive (LEAR-Ensemble) benchmark [@lago2021forecasting] (3.29 Sharpe, Diebold-Mariano $p = 0.965$) at 50$\times$ lower input dimensionality and 34% lower drawdown. Crucially, without topological priors, SSPOC places 0/20 sensors inside Zone J and instead locks onto invariant upstream thermal bottlenecks and cross-border ties (0.864 mean 30-day step Jaccard stability), including Long Island submarine cables (Huntington), Central/Western bulk interfaces (Nine Mile, Canandaigua), Hudson Valley corridors (Cricket Valley), and controllable HVDC ties (PJM-VFT, HQ, NPX), yielding an auditable "glass-box" controller [@rudin2019stop] aligned with known physical congestion drivers.
---


## 1. Motivation & Problem Statement

Wholesale electricity markets operate as two-settlement systems designed to coordinate physical grid reliability with financial price discovery [@borenstein2002measuring; @longstaff2004electricity]. In the New York Independent System Operator (NYISO) market, participants submit bids before 05:00 EST on the day prior to delivery ($D\text{-}1$) to clear the Day-Ahead Market (DAM) against forecasted load and generation schedules, while the Real-Time Market (RTM) balances physical dispatch at five-minute intervals [@nyiso2024virtual]. Because unscheduled generator outages, renewable generation ramps, natural gas fuel shocks, and binding transmission constraints cause real-time grid conditions to diverge from day-ahead expectations [@christensen2012forecasting; @ioannidis2025spillovers], persistent discrepancies emerge between Day-Ahead and Real-Time Locational Based Marginal Prices (LBMPs).[^1] For any generator bus or load zone $i$ at delivery hour $t$, this DART spread is defined as:

$$S_{i,t} = \text{LBMP}^{\text{DA}}_{i,t} - \text{LBMP}^{\text{RT}}_{i,t}$$

Virtual trading, specifically Increment (INC) supply offers and Decrement (DEC) demand bids, enables financial participants to arbitrage these spreads without physical generation or load assets, subject to a clearing and uplift transaction hurdle of $c = \$0.50/\text{MWh}$ [@nyiso2024virtual; @hubert2026trading].[^2]

[^1]: An LBMP represents the marginal cost of serving the next megawatt-hour of electrical demand at a specific network bus, decomposing into a system-wide reference energy price, a marginal transmission loss component, and a locational congestion component that spikes sharply whenever transmission interfaces reach thermal or voltage limits [@nyiso2024virtual].

[^2]: An INC virtual supply offer ($q_t = +1$) sells energy in the DAM and buys it back in the RTM, profiting when $S_{i,t} > c$; conversely, a DEC virtual demand bid ($q_t = -1$) buys in the DAM and settles in the RTM, profiting when $S_{i,t} < -c$. While virtual bids incur no physical delivery obligation, NYISO assesses clearing fees, credit collateral charges, and real-time uplift allocations approximated by $c = \$0.50/\text{MWh}$ [@nyiso2024virtual; @hubert2026trading].

Conventional electricity price forecasting models, ranging from classical autoregressive time series (SARIMA, VAR) and deep neural networks to the industry-standard Lasso-Estimated Autoregressive (LEAR) benchmark, typically predict continuous price or spread trajectories across hundreds of collinear grid nodes [@weron2014electricity; @lago2021forecasting; @afrasiabi2020probabilistic; @das2022dart]. Minimizing mean squared error across 559 tightly coupled generator buses inflates parameter variance, induces excessive trading turnover on low-conviction hours, and leaves operators with an opaque "black-box" model that obscures which physical transmission constraints are driving trading signals [@rudin2019stop].

Yet grid-wide DART spreads do not vary independently across all 559 buses. Prior modal decompositions of wholesale power networks, including our NYISO Dynamic Mode Decomposition (DMD) investigation [@smith2026dartdmd] alongside broader Koopman and forced spectral studies [@elmore2021learning; @mohan2018widearea; @proctor2016dmdc], demonstrate that spatiotemporal electricity price dynamics evolve on a low-order dynamical manifold. In NYISO, 98.0% of total nodal DART variance across all 559 buses is captured by just 25 Proper Orthogonal Decomposition (POD) modes, and a reduced-order rank-12 DMD with Control (DMDc) system driven by Day-Ahead exogenous forecasts achieves strong risk-adjusted profitability once periodically recalibrated.[^3]

[^3]: While autonomous spectral models (Exact DMD, BOP-DMD) damp toward the trailing mean across the 48-hour auction lag [@schmid2010dmd; @sashidhar2022bopdmd; @dylewsky2020stochastically], separating lagged grid states from Day-Ahead exogenous controls ($\mathbf{u}_k$) via DMDc [@proctor2016dmdc] preserves unidirectional weather-to-grid causality and confirms that forced NYISO congestion dynamics are governed by a compact low-rank state space.

This low-order structure provides a direct mathematical motivation for replacing high-dimensional, thousand-feature forecasting pipelines with sparse physical sensor placement [@candes2008compressive; @brunton2016sspoc]. If statewide congestion is governed by a low-dimensional modal subspace, monitoring a small, strategically chosen subset of physical generator buses should suffice to infer tail-spike regimes in New York City (N.Y.C., Zone J) while producing a transparent, auditable control law. To test this hypothesis, we pursue three interconnected research questions:

1. **Low-Order Dynamics vs. Sparse Physical Sensing:** Can Sparse Sensor Placement Optimization for Classification (SSPOC) [@brunton2016sspoc], operating on just $p=20$ generator buses (3.6% of the grid) with zero exogenous weather or load covariates, match or outperform full-grid machine learning baselines, reduced-order forced DMDc, and the multi-window LEAR-Ensemble industry benchmark [@lago2021forecasting]?
2. **Discriminative Tail Classification vs. Continuous Sparse Regression:** How does framing virtual bidding as a three-class tail-spike regime problem (INC, DEC, Abstain) [@huisman2003regime; @galarneauvincent2023foreseeing] under SSPOC compare against whole-grid state reconstruction (QR-Pivoting) [@manohar2018data] and target-directed continuous sparse regression (POD-Lasso + Ridge) in terms of optimal sensor budget ($p$), trading frequency, and net profitability?
3. **Glass-Box Physical Explainability:** Without any topological priors or grid-map coordinates, do the bellwether buses selected by SSPOC remain invariant across rolling monthly refits and map directly onto known physical transmission bottlenecks and cross-border ties feeding Zone J [@rudin2019stop; @ioannidis2025spillovers]?



## 2. Dataset & Leak-Free Experimental Architecture

We assembled an hourly dataset from public NYISO operational reports spanning January 8, 2020 through November 11, 2026 (59,958 hourly observations), using strict timestamp alignment and chronological splits to prevent data leakage [@lago2021forecasting; @lopezdeprado2018advances]. The spatial state covers 559 generator buses (P-2B/P-4B) and 15 load zones (P-2A/P-4A), targeting Zone J (N.Y.C.) with spatial generalization checks on LONGIL and HUD VL. For full-grid and dynamical control benchmarks, we also compiled 424 vintage-filtered exogenous features (Day-Ahead load P-7, weather P-7A, bid load P-59, behind-the-meter solar P-70B, scheduled/actual outages P-54C/P-54B, limiting constraints P-511A, real-time fuel mix P-63, and interface flows P-32) alongside P-19 generator coordinates and P-23 subzone metadata.

To eliminate look-ahead leakage, we enforce a strict 48-hour causal filtration ($\mathcal{F}_{D-1, 05:00}$) by lagging all realized spreads and real-time variables by 48 hours (`CAUSAL_LAG = 48`), while aligning Day-Ahead forecasts to their published $D\text{-}1$ vintages.[^4] Models are trained on 2020–2024 (43,652 hours, using 2024 as an inner validation split for threshold and hyperparameter tuning) and evaluated strictly out-of-sample on 2025–2026 (16,306 hours) [@bailey2014deflated] at a standardized 1 MWh unit position net of `TX_FEE = $0.50/MWh` [@hubert2026trading], evaluated primarily by annualized Sharpe ratio.[^5][^sharpe]

[^4]: In probability theory, a filtration ($\mathcal{F}_{D-1, 05:00}$) denotes the exact information set observable to a trader at the 05:00 EST Day-Ahead bidding deadline on day $D\text{-}1$. Because bids for all 24 hours of delivery day $D$ (through 23:00) must be submitted before day $D\text{-}1$ settles in real time, enforcing a 48-hour causal lag (prohibiting look-ahead into future outcomes) guarantees that the newest realized spread entering any prediction comes from delivery day $D\text{-}2$, making every signal strictly tradable [@lopezdeprado2018advances].

[^5]: Evaluating a standardized 1 MWh unit position establishes a clean price-taker baseline before accounting for self-induced Day-Ahead auction price impact at institutional megawatt scales [@almgren2001optimal; @hubert2026trading].

[^sharpe]: Annualized Sharpe ratio is defined as $\text{SR} = \sqrt{8760}\,(\bar{r} / s_r)$, where $\bar{r}$ and $s_r$ denote the sample mean and standard deviation of hourly net unit PnL across all 8,760 hours per year (including zero-PnL abstention hours) [@bailey2014deflated]. Unlike point-forecast metrics such as RMSE (which treat small directional errors near zero identically to large tail-spike errors) or raw cumulative PnL (which ignores drawdown volatility and tail risk), Annual Sharpe measures risk-adjusted return per unit of hourly PnL volatility, penalizing models that over-trade noisy hours or suffer severe regime-drift drawdowns.



## 3. Mathematical Formulation

### 3.1 Establishing Low-Order Grid Dynamics via DMDc
Building on our prior NYISO modal analysis [@smith2026dartdmd] and wholesale power Koopman formulations [@elmore2021learning; @mohan2018widearea], we first verify that forced grid-wide DART dynamics evolve on a compact low-rank manifold. Rather than requiring full AC power-flow equations, we construct a 60-dimensional time-delay (Hankel) state vector $\mathbf{x}_t \in \mathbb{R}^{60}$ by stacking the 15 zonal spreads across four time lags (`0, 1, 24, 48` hours) [@dylewsky2020stochastically] and pair it with the $M=424$ Day-Ahead exogenous control forecasts $\mathbf{u}_t \in \mathbb{R}^{424}$. Following Dynamic Mode Decomposition with Control (DMDc) [@proctor2016dmdc], we model the one-hour state transition as $\mathbf{x}_{k+1} = \mathbf{A}\mathbf{x}_k + \mathbf{B}\mathbf{u}_k$. Projecting the augmented snapshot matrix $\boldsymbol{\Omega} = [\mathbf{X}; \mathbf{U}]$ onto a rank-$r$ ($r=12$) Truncated Singular Value Decomposition (SVD) basis $\hat{\mathbf{U}} \in \mathbb{R}^{60 \times 12}$ yields reduced-order operators $(\mathbf{A}_r, \mathbf{B}_r)$ via Tikhonov-regularized (`ridge_alpha = 50.0`) pseudoinversion:[^6]

$$\mathbf{z}_{k+1} = \mathbf{A}_r\mathbf{z}_k + \mathbf{B}_r\mathbf{u}_k, \qquad \hat{\mathbf{x}}_t = \hat{\mathbf{U}}\mathbf{z}_{t}$$

From decision time $t_{\text{dec}} = t - 48$, we roll the 12-dimensional latent state $\mathbf{z}_k$ iteratively forward across all 48 intermediate hours $k \in [t-48, t-1]$ using the published Day-Ahead control trajectory $\mathbf{U}_{t-48:t}$ to forecast $\hat{S}_{\text{NYC}, t}$.

[^6]: Truncated SVD separates coherent low-rank spatiotemporal congestion modes from high-frequency measurement noise [@gavish2014optimal]. Keeping Day-Ahead weather and load forecasts in $\mathbf{u}_k$ rather than $\mathbf{x}_k$ preserves unidirectional atmospheric-to-grid causality and prevents smooth 24-hour temperature cycles from dominating the leading rank-12 modes [@proctor2016dmdc; @smith2026dartdmd].


### 3.2 Discriminative Sparse Sensor Placement (SSPOC)
Because statewide congestion is governed by a low-rank modal subspace, monitoring all 559 generator buses is redundant [@candes2008compressive]. Rather than reconstructing the entire 559-bus state vector [@jami2023surrogates], Sparse Sensor Placement Optimization for Classification (SSPOC) [@brunton2016sspoc] selects physical sensor locations directly for tail-regime discrimination. Using leak-free 2020–2024 training quantiles ($q_{0.15}, q_{0.85}$), we partition the continuous N.Y.C. spread into three discrete trading regimes: INC ($y_t = +1$ when $S_{\text{NYC}, t} > q_{0.85}$), DEC ($y_t = -1$ when $S_{\text{NYC}, t} < q_{0.15}$), and Abstain ($y_t = 0$ otherwise) [@huisman2003regime; @forgetta2025distributional].

We extract a rank-$r$ ($r=25$, capturing 98.0% of statewide nodal DART variance) Proper Orthogonal Decomposition (POD) basis $\boldsymbol{\Psi}_r \in \mathbb{R}^{559 \times 25}$ from standardized training nodal spreads and fit a Linear Discriminant Analysis (LDA) projection matrix $\mathbf{W} \in \mathbb{R}^{25 \times 2}$ in that modal subspace to maximize separation among the three trading regimes. We then recover a sparse sensor matrix $\mathbf{S} \in \mathbb{R}^{559 \times 2}$ via Multi-Task Elastic Net (`l1_ratio = 0.9`, `alpha_frac = 0.15`) [@tibshirani1996lasso]:

$$\min_{\mathbf{S}} \|\boldsymbol{\Psi}_r^\top \mathbf{S} - \mathbf{W}\|_F^2 + \lambda \left( \rho \|\mathbf{S}\|_{2,1} + \frac{1-\rho}{2}\|\mathbf{S}\|_F^2 \right)$$

Ranking generator buses by their row norms $\|\mathbf{S}_{i,:}\|_2$ isolates the top $p \in \{5, 10, 20, 40\}$ bellwether nodes $\mathcal{I}_p$. Notably, because separating $K=3$ classes requires sensing at most $K-1=2$ discriminant directions in the rank-25 POD space rather than reconstructing all 25 statewide modes, a compact budget of $p=20$ sensors ($p < r$) suffices to capture Zone J tail regimes [@brunton2016sspoc]. These $p$ causal (48h-lagged) nodal spreads, with zero exogenous covariates, serve as the sole inputs to a `class_weight="balanced"` Multinomial Logit classifier [@manohar2018neural; @rudin2019stop].[^7]

[^7]: Prior reweighting via `class_weight="balanced"` shifts posterior decision boundaries toward the minority tail classes (15% each), acting as a built-in cost-sensitive reject rule that trades only when tail-spike probability clears the expected transaction hurdle [@chow1970optimum; @hubert2026trading].

### 3.3 Continuous Sparse Sensor Regression (QR-Pivoting & POD-Lasso)
To test whether discriminative classification outperforms whole-grid reconstruction and continuous spread regression under the same rank-25 POD basis $\boldsymbol{\Psi}_r$, we evaluate two continuous sparse formulations. First, column-pivoted QR decomposition ($\boldsymbol{\Psi}_r^\top \mathbf{P} = \mathbf{Q}\mathbf{R}$) [@manohar2018data] greedily selects $p$ sensor buses maximizing $\lvert\det(\mathbf{C}\boldsymbol{\Psi}_r)\rvert$ for least-squares state reconstruction $\hat{\mathbf{x}} = \boldsymbol{\Psi}_r(\mathbf{C}\boldsymbol{\Psi}_r)^\dagger \mathbf{y}_{\text{meas}}$. Second, target-directed continuous sparse regression (POD-Lasso + Ridge) projects training nodal spreads onto $\boldsymbol{\Psi}_r$, fits an $L_2$-regularized ridge vector $\mathbf{w}_{\text{pod}} \in \mathbb{R}^{25}$ (`alpha = 10.0`) against continuous N.Y.C. spreads, and solves $\min_{\mathbf{s} \in \mathbb{R}^{559}} \frac{1}{2}\|\boldsymbol{\Psi}_r^\top \mathbf{s} - \mathbf{w}_{\text{pod}}\|_2^2 + \lambda \|\mathbf{s}\|_1$ (`alpha = 1e-3`) [@tibshirani1996lasso] to select $p$ continuous-regression buses. These $p$ nodal spreads, optionally augmented with causal target autoregressive lags $\mathbf{x}_{\text{AR},t} = [S_{\text{NYC},t-48}, S_{\text{NYC},t-72}, S_{\text{NYC},t-168}]^\top$, feed an expanding-window `Ridge(alpha=100.0)` regressor $\hat{S}_{\text{NYC}, t}$, trading INC when $\hat{S}_{\text{NYC}, t} > c$ and DEC when $\hat{S}_{\text{NYC}, t} < -c$.

### 3.4 Direct $L_1$ Autoregression (LEAR & LEAR-Ensemble)
Finally, to benchmark modal sparse sensing against direct $L_1$ feature selection on raw covariates without POD compression, we implement the canonical Lasso-Estimated Autoregressive (LEAR) model and multi-window calibration ensemble of Lago et al. [@lago2021forecasting]. Combining causal target lags (48h through 336h plus trailing 24h mean and volatility), calendar indicators, 424 exogenous features, and all 559 causal nodal spreads (1,019 features total), LEAR minimizes $\frac{1}{2W}\sum_t (S_{\text{NYC}, t} - \mathbf{x}_{\text{LEAR}, t}^\top \boldsymbol{\beta})^2 + \alpha \|\boldsymbol{\beta}\|_1$ with $\alpha$ tuned on the 2024 validation split, while LEAR-Ensemble averages forecasts across four rolling calibration windows ($W \in \{56\text{d}, 84\text{d}, 728\text{d}, 1456\text{d}\}$).



## 4. Methodology & Experimental Pipeline

Our reproducible software pipeline^[All source code, data loaders, and reproducible Jupyter notebooks (`Notebooks 00–07`) are publicly available at <https://github.com/pasmith/me570-nyiso-sparse-sensing>.] executes five sequential stages under strict chronological walk-forward validation [@lopezdeprado2018advances; @bailey2014deflated]. In Stage 1 (Notebook 01), we benchmark 14 static (2020–2024 frozen) econometric, spectral, and machine learning baselines on N.Y.C. (Continuous Ridge, Natural-Prior MLP, GBDT, Multinomial Logit, Hourly ARIMAX, LDA, Causal 48h Persistence, and unforced Exact DMD / BOP-DMD) [@mann2016dmd; @sashidhar2022bopdmd; @galarneauvincent2023foreseeing; @hubert2026trading], and re-evaluate the five primary econometric and ML models under a 30-day (720h) scheduled expanding-window refit protocol. In Stage 2 (Notebooks 02–03), we diagnose unforced DMD eigenvalue damping and static DMDc winter regime drift, demonstrating how 1-hour iterative DMDc rollouts with 30-day scheduled refitting stabilize the low-order dynamical manifold [@proctor2016dmdc; @dylewsky2020stochastically].

In Stage 3 (Notebook 04), we evaluate SSPOC against QR-Pivoting and Mutual-Info across sensor budgets $p \in \{5, 10, 20, 40\}$ and five classification heads [@brunton2016sspoc; @manohar2018data; @manohar2018neural], map selected buses onto NYISO P-19/P-23 metadata to verify physical bottleneck alignment [@rudin2019stop], test spatial retargeting on LONGIL and HUD VL, and compare fixed physical sensors paired with 30-day classifier refits against dynamic monthly sensor re-selection using step-to-step Jaccard similarity $J(S_t, S_{t-1}) = |S_t \cap S_{t-1}| / |S_t \cup S_{t-1}|$.[^8] In Stage 4 (Notebook 05), we evaluate continuous POD-Lasso sensor selection across 14 static regression and classification models, audit physical bus microstructure attributes (contemporaneous vs. 48h-lagged correlation, volatility, and tail spike frequency), and run 30-day scheduled refit sweeps across $p \in \{5, 10, 20, 40\}$ with and without AR(48,72,168) lags. Finally, in Stage 5 (Notebooks 06–07), we benchmark expanding-window LEAR and Lago et al.'s 4-window LEAR-Ensemble [@lago2021forecasting] and conduct pair-wise Newey-West HAC (48h lag)[^hac] Diebold-Mariano (DM) hypothesis tests[^dm] across all paradigms.

[^8]: Step-to-step Jaccard similarity $J(S_t, S_{t-1}) \in [0, 1]$ measures the intersection-over-union of active sensor sets between consecutive 30-day refits, quantifying whether selected sensors reflect invariant grid topology rather than transient sampling noise.

[^hac]: A heteroskedasticity- and autocorrelation-consistent (HAC) variance estimator adjusts standard errors when time-series residuals exhibit changing volatility (heteroskedasticity) or serial correlation across neighboring hours. Setting the Newey-West truncation lag to 48 hours accounts for the overlapping 48-hour forecast horizon imposed by the Day-Ahead market cutoff, preventing serial correlation from artificially inflating statistical significance.

[^dm]: The Diebold-Mariano (DM) test evaluates whether the average difference in out-of-sample loss or profit ($d_t = \text{PnL}_{A,t} - \text{PnL}_{B,t}$) between two competing strategies is statistically distinguishable from zero [@lago2021forecasting]. In this study, it verifies whether a sparse 20-sensor model sacrifices any statistically significant expected dollar return compared to dense 1,000-feature benchmarks.




## 5. Empirical Results (2025–2026 Out-of-Sample)

### 5.1 Low-Order Grid Dynamics: From Autonomous DMD to 30-Day Refit DMDc
Consistent with our prior NYISO modal analysis [@smith2026dartdmd] and wholesale power Koopman studies [@elmore2021learning], unforced spectral extrapolation fails across a 48-hour auction lag: rolling BOP-DMD [@sashidhar2022bopdmd] damps toward zero, trading on only 1.6% of hours and losing -$985.77 (-0.19 Annual Sharpe). Introducing the 424 Day-Ahead exogenous controls via a static 48-hour-jump DMDc model [@proctor2016dmdc] generates +$35,777.49 through late 2025, but freezing $[\mathbf{A}, \mathbf{B}]$ in December 2024 triggers severe directional inversion during the January–February 2026 winter cold snap (-$37,920.72 Max DD, finishing at +$630.27 Cum PnL, 0.06 Sharpe). Rolling the rank-12 DMDc latent state hour-by-hour across the 48-hour Day-Ahead control trajectory while refitting every 720h (30 days) eliminates this winter regime-drift collapse, cutting Max Drawdown by 86% to $5,181.87 and achieving 3.12 Annual Sharpe (+$24,111.80 Cum PnL). This confirms that forced NYISO grid dynamics are governed by a compact low-rank manifold once periodic adaptation is included.

### 5.2 Task-Driven Sparse Sensing (SSPOC) & Glass-Box Bottleneck Discovery
While rank-12 DMDc demonstrates low-order predictability, it still ingests all 15 load zones and 424 exogenous forecast feeds. Moving to sparse physical sensor placement (SSPOC) [@brunton2016sspoc] shows that monitoring just $p=20$ generator buses (3.6% of the 559-bus grid) with zero exogenous covariates achieves even stronger performance. Contrasting sensor selection criteria under static (frozen 2024) Multinomial Logit confirms that whole-grid reconstruction (QR-Pivoting, Grid $R^2 = 0.945$ at $p=40$) [@manohar2018data] is misaligned with tail-spike trading (1.45 Sharpe), whereas univariate Mutual-Info clusters redundantly inside N.Y.C. (10/20 nodes in Zone J) and degrades out-of-sample (Grid $R^2 = -0.229$). By isolating the $K-1=2$ discriminant directions in the rank-25 POD basis, static SSPOC ($p=20$) achieves 1.95 Annual Sharpe (+$21,455.66 Cum PnL, 0.3085 Tail F1), beating the full 559-node Multinomial Logit baseline (1.78 Sharpe) while cutting Max Drawdown by 30% ($13,173.59), and retargets cleanly to adjacent congested load pockets (2.41 Sharpe on LONGIL and 4.04 Sharpe on HUD VL) (Figure 1).

Crucially, mapping the $p=20$ SSPOC sensors onto NYISO P-19 and P-23 physical infrastructure metadata reveals an inherently interpretable "glass-box" representation [@rudin2019stop; @ioannidis2025spillovers]. Without any topological priors or geographic coordinates, SSPOC places 0/20 sensors inside Zone J (N.Y.C.), recognizing that internal 345 kV and 138 kV buses inside the city are tightly coupled, and instead locks onto invariant upstream transmission choke points and external ties that physically drive Zone J congestion (Figure 2):

* Long Island Submarine Cable Interface (LONGIL): `HUNTINGTON_RES_REC` (#1 overall sensor weight 0.649, 100% persistence across all 23 monthly refits), capturing congestion across the Long Island Sound submarine cable ties feeding downstate load.
* Central & Western Bulk Transfer Corridors (CENTRL, MHK VL, WEST, GENESE): `NINE_MILE_1` and `NINE_MILE_2` (100% persistence), `CANDIGU_WT_PWR` (100% persistence), `MAPLE_RIDGE_WT_1 & 2`, and Niagara-area units, tracking bulk East-West transfer limits and upstate wind and nuclear generation ramps.
* UPNY-ConEd Hudson Valley Bottleneck (HUD VL): `CRICKET___VALLEY_CC1–CC3` (91.3% persistence) and `SHOEMAKER___GT`, sitting directly upstream of the UPNY-ConEd thermal interface into New York City.
* Controllable Cross-Border Ties (PJM, H Q, NPX): `PJM_GEN_VFT_PROXY` (the Linden Variable Frequency Transformer controllable tie injecting directly into Zone J, 91.3% persistence), `HQ_GEN_IMPORT`, and `NPX_GEN_1385_PROXY`, capturing out-of-state import supply shocks.

Across 23 monthly refits in 2025–2026, SSPOC ($p=20$) maintains 0.864 mean step-to-step Jaccard stability. Holding these 20 invariant upstream bellwether sensors fixed while retraining the Multinomial Logit classifier every 30 days achieves 3.56 Annual Sharpe (+$35,246.10 Cum PnL, 0.4167 Macro F1, $7,595.29 Max DD), outperforming dynamic monthly sensor re-selection (2.21 Sharpe, +$21,483.10)[^9] and exhibiting a clean inverted-U scaling curve across $p \in \{5, 10, 20, 40\}$ (2.42 Sharpe at $p=5$, 3.16 at $p=10$, peaking at 3.56 at $p=20$, and declining to 3.02 at $p=40$ as collinear buses enter the active set).

[^9]: Allowing monthly sensor re-selection permits short-term local price volatility to pull collinear in-zone N.Y.C. peakers (Arthur Kill, Linden Cogen) into the active sensor set at the expense of upstream bulk corridors, whereas fixing the 20 upstream SSPOC buses cleanly separates invariant grid topology from non-stationary market regimes.

\begin{figure}[t]
\centering
\begin{minipage}[t]{0.47\textwidth}
  \centering
  \captionsetup{width=\linewidth}
  \includegraphics[width=\linewidth]{../notebooks/figures/fig2_pareto_frontier.png}
  \caption{\textbf{Figure 1:} Whole-grid reconstruction $R^2$ vs.\ N.Y.C.\ Sharpe across $p \in \{5, 10, 20, 40\}$. \texttt{QR-Pivoting} maximizes $R^2$ ($0.945$), while \texttt{SSPOC} maximizes trading Sharpe ($1.95$ at $p=20$).}
\end{minipage}\hfill
\begin{minipage}[t]{0.47\textwidth}
  \centering
  \captionsetup{width=\linewidth}
  \includegraphics[width=\linewidth]{../notebooks/figures/fig3_sspoc_sensor_map.png}
  \caption{\textbf{Figure 2:} Geospatial distribution of the $p=20$ \texttt{SSPOC} sensors (red) and border tie proxies (orange) out of 559 buses (blue), placing 0/20 sensors inside Zone J.}
\end{minipage}
\end{figure}

### 5.3 Continuous Sparse Sensor Regression & Physical Microstructure
Evaluating continuous POD-Lasso sensor selection (`rank=25`, 98.3% variance) alongside bus-level microstructure diagnostics (Notebook 05) explains why discriminative tail classification outperforms continuous MSE spread regression. Selected continuous-regression buses (`CANDIGU_WT_PWR`, `OLIN_CORP_DSASP`, `NORTHPORT_4`, `RENSSELAER_COGEN`) exhibit strong contemporaneous spread correlation with N.Y.C. ($\rho_0 \in [0.544, 0.848]$), high spread volatility ($\sigma \in [\$29.03, \$57.58]/\text{MWh}$), and frequent extreme spikes ($\lvert S_{i,t}\rvert > \$50/\text{MWh}$ in 2.38%–6.66% of hours), yet near-zero linear correlation at the mandatory 48-hour auction lag ($\rho_{48} \in [-0.030, +0.014]$). Because linear autocorrelation decays by $t-48$, predictive structure resides in nonlinear tail-regime transitions rather than linear mean-reversion slopes.

Consequently, when evaluated statically (frozen Dec 2024) on the $p=20$ sparse buses at $0.50/MWh, continuous linear regressors (ARIMAX, Ridge, Lasso) trade on 81.9%–86.2% of hours (40.8%–42.5% win rate) and lose -$929.84 to -$10,875.30, whereas nonlinear and discriminative classifiers on the exact same $p=20$ sensors succeed even without refitting (Sparse Balanced MLP: 3.37 Sharpe / +$26,447.20; Sparse GBDT Classifier + AR: 3.19 Sharpe / +$27,138.10; natural-prior Sparse Multinomial Logit [C=1.0]: 4.08 Sharpe / 76.9% Win Rate on 0.9% high-conviction hours). Enabling 30-day (720h) expanding refits brings continuous SSPOC-Ridge (`alpha=100`) into solid profitability, especially when anchored by causal target lags AR(48,72,168), which lift Sharpe by +0.40 to +0.64 and halve drawdowns: Sparse Nodes Only reaches 1.59 Sharpe (+$16,438.20) at $p=5$, dips to 1.14 (+$11,828.30, $21,625.90 Max DD) at $p=20$, and peaks at 1.78 (+$18,670.60, 76.7% freq) at $p=40$; Sparse Nodes + AR(48,72,168) peaks at 2.03 Sharpe (+$21,194.40, $11,970.80 Max DD, 77.5% freq) at $p=5$, achieving 2.01 at $p=10$, 1.78 (+$18,664.20) at $p=20$, and 1.93 at $p=40$. Even with refitting, however, trading whenever continuous spread forecasts exceed the ±$0.50/MWh fee threshold triggers positions nearly twice as often as SSPOC (76.7%–81.7% vs. 48.9%) due to minor prediction noise near zero, incurring transaction-fee drag that SSPOC's explicit Abstain class avoids.


### 5.4 Unified Cross-Paradigm Comparison & Statistical Significance (2025–2026 OOS)
To separate baseline model stability from adaptive retraining gains, Table 1 divides our 2025–2026 out-of-sample results into two regimes: Panel A reports static models frozen after December 2024 training, while Panel B compares every paradigm under the identical 30-day (720h) scheduled expanding-window refit protocol at \$0.50/MWh. Within Panel B, Scheduled 30-Day Refit SSPOC ($p=20$) ranks #1 overall in risk-adjusted return (3.56 Annual Sharpe, +\$35,246.10 Cum PnL, \$7,595.29 Max DD) while monitoring only 3.6% of the grid's buses and zero exogenous forecast feeds (Table 1, Figure 3).

\begin{table}[H]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{\textbf{Table 1:} Unified Cross-Paradigm Comparison (2025--2026 Out-of-Sample, N.Y.C., 1~MWh Unit Size, \$0.50/MWh Fee)}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrrr}
\toprule
\textbf{Model / Formulation} & \textbf{Grid Telemetry (Features)} & \textbf{Cum PnL (\$)} & \textbf{Sharpe} & \textbf{Max DD (\$)} & \textbf{Freq (\%)} & \textbf{Win (\%)} & \textbf{Macro F1} & \textbf{Tail F1} \\
\midrule
\multicolumn{9}{l}{\textit{\textbf{Panel A: Static Models (Frozen Dec 2024)}}} \\
1. Unforced BOP-DMD (Static) & 15 Zones (Dense) & -985.77 & -0.19 & 4,772.75 & 1.6 & 43.2 & 0.2644 & 0.0243 \\
2. Static 48h-Jump DMDc (Frozen '24) & 15 Zones + 424 Exog (439) & 630.27 & 0.06 & 37,920.72 & 58.8 & 51.4 & 0.3697 & 0.2812 \\
3. Static SSPOC ($p=20$, Multinom. Logit) & 20/559 Buses (3.6\% Sparse) & 21,455.70 & 1.95 & 13,173.60 & 68.6 & 53.2 & 0.3732 & 0.3085 \\
\midrule
\multicolumn{9}{l}{\textit{\textbf{Panel B: Apples-to-Apples Scheduled 30-Day Refit (720h Window)}}} \\
\textbf{4. Scheduled 30-Day Refit SSPOC ($p=20$)} & \textbf{20/559 Buses (0 Exog, 20)} & \textbf{35,246.10} & \textbf{3.56} & \textbf{7,595.29} & \textbf{48.9} & \textbf{49.5} & \textbf{0.4167} & \textbf{0.2953} \\
5. Continuous Ridge Regression [30d Refit] & 559 Buses + 424 Exog (983) & 33,770.60 & 3.43 & 5,108.07 & 38.4 & 47.2 & --- & --- \\
6. LEAR-Ensemble (Lago 4-Window Avg) [30d] & 559 Buses + 424 Exog + AR (1,019) & 36,395.30 & 3.29 & 11,425.40 & 98.0 & 47.9 & 0.2038 & 0.2858 \\
7. LEAR Full Grid (Expanding) [30d Refit] & 559 Buses + 424 Exog + AR (1,019) & 35,196.10 & 3.18 & 10,367.70 & 96.0 & 49.2 & 0.2276 & 0.2979 \\
8. Scheduled 30-Day Refit DMDc (Control) & 15 Zones + 424 Exog (439) & 24,111.80 & 3.12 & 5,181.87 & 36.2 & 52.2 & 0.3714 & 0.2312 \\
9. Hubert Multinomial Logit [30d Refit] & 559 Buses + 424 Exog (983) & 26,213.74 & 2.41 & 18,488.68 & 58.1 & 53.3 & --- & --- \\
10. Natural-Prior MLP ($\tau=0.24$) [30d Refit] & 424 Exog-Only (424) & 22,759.02 & 2.24 & 12,868.71 & 42.9 & 50.6 & --- & --- \\
11. Full 30-Day Refit SSPOC (Sensors + Clf) & 20/559 Buses (Dynamic, 20) & 21,483.10 & 2.21 & 10,127.10 & 42.7 & 51.0 & 0.3875 & 0.2609 \\
12. Hourly ARIMAX (24-hr) [30d Refit] & Exog + AR(48,72,168) & 19,752.80 & 2.13 & 5,907.41 & 18.2 & 44.9 & --- & --- \\
13. Galarneau-Vincent GBDT [30d Refit] & 559 Buses + 424 Exog (983) & 23,227.52 & 2.12 & 20,785.64 & 47.5 & 55.2 & --- & --- \\
14. Continuous SSPOC-Ridge + AR ($p=5$) [30d] & 5/559 Buses + 3 AR Lags (8) & 21,194.40 & 2.03 & 11,970.80 & 77.5 & 45.1 & 0.3116 & 0.2925 \\
15. Continuous SSPOC-Ridge + AR ($p=20$) [30d] & 20/559 Buses + 3 AR Lags (23) & 18,664.20 & 1.78 & 11,906.40 & 80.0 & 44.6 & 0.3071 & 0.2986 \\
16. Continuous SSPOC-Ridge ($p=20$) [30d] & 20/559 Buses (Nodes Only, 20) & 11,828.30 & 1.14 & 21,625.90 & 81.2 & 43.6 & 0.2897 & 0.2842 \\
17. LEAR Industry Baseline (Exog + AR) [30d] & 424 Exog + AR + Cal (460) & 9,413.08 & 0.85 & 29,317.50 & 95.9 & 49.0 & 0.2239 & 0.2932 \\
\bottomrule
\end{tabular}%
}
\end{table}


Replicating Lago et al.'s [@lago2021forecasting] multi-window LEAR framework on the full 1,019-feature grid highlights how sensitive dense $L_1$ autoregression is to non-stationary grid congestion: single rolling windows decay monotonically as stale historical data enters (LEAR-56d: 3.70 Sharpe / +\$41,126.60; LEAR-84d: 2.74 / +\$30,403.30; LEAR-728d: 1.61 / +\$17,805.90; LEAR-1456d: 0.78 / +\$8,630.75), while Lago et al.'s 4-window LEAR-Ensemble achieves 3.29 Annual Sharpe (+\$36,395.30 Cum PnL, \$11,425.40 Max DD) and expanding-window LEAR Full Grid achieves 3.18 Sharpe (+\$35,196.10) (whereas LEAR without nodal buses drops to 0.85 Sharpe / +\$9,413.08). Crucially, Newey-West HAC (48h lag) Diebold-Mariano (DM) hypothesis tests confirm that Scheduled 30-Day Refit SSPOC ($p=20$) achieves statistical parity in expected hourly PnL against 983-feature Continuous Ridge ($\text{DM} = 0.056, p = 0.9555$), 1,019-feature LEAR Full Grid ($\text{DM} = -0.001, p = 0.9988$), and LEAR-Ensemble ($\text{DM} = -0.044, p = 0.9647$), delivering indistinguishable dollar performance while reducing input dimensionality by $50\times$ (20 vs. 1,019 features), cutting trading turnover in half (48.9% vs. 96.0%–98.0%), and lowering maximum drawdown by 27%–34% (Figure 4).[^10]

[^10]: Under Newey-West heteroskedasticity- and autocorrelation-consistent (HAC) variance estimation with `maxlags = 48` (accounting for the 48-hour overlap in Day-Ahead auction filtration), a two-sided Diebold-Mariano $p$-value near 1.0 indicates that two strategies generate statistically indistinguishable mean hourly PnL differentials $d_t = \text{PnL}_{A,t} - \text{PnL}_{B,t}$, establishing that SSPOC's 50-fold sensor reduction sacrifices zero expected return.

\begin{figure}[htbp]
\centering
\begin{minipage}[t]{0.47\textwidth}
  \centering
  \captionsetup{width=\linewidth}
  \includegraphics[width=\linewidth]{../notebooks/figures/fig4_apples_to_apples_pnl.png}
  \caption{\textbf{Figure 3:} 30-Day Scheduled Refit (720h) Cumulative PnL across 2025--2026 OOS on N.Y.C. (\$0.50/MWh fee). \texttt{SSPOC} ($p=20$) finishes \#1 in Sharpe ($3.56$, +\$35,246).}
\end{minipage}\hfill
\begin{minipage}[t]{0.47\textwidth}
  \centering
  \captionsetup{width=\linewidth}
  \includegraphics[width=\linewidth]{../notebooks/report_figures/fig2_parsimony_pareto_frontier.png}
  \caption{\textbf{Figure 4:} Input dimensionality (log scale) vs.\ Annual Sharpe Pareto frontier across 30-day refit paradigms, highlighting \texttt{SSPOC} ($p=20$) at the top-left optimum.}
\end{minipage}
\end{figure}

\FloatBarrier



## 6. Conclusion & Future Work

### 6.1 Key Conclusions
Consistent with our prior NYISO modal analysis [@smith2026dartdmd] and Koopman power-grid studies [@elmore2021learning; @mohan2018widearea], forced DMDc modeling (3.12 Annual Sharpe under 30-day refitting) [@proctor2016dmdc] confirms that wholesale electricity DART spread dynamics evolve on a low-order manifold, enabling compact and transparent sparse physical sensing to match or outperform thousand-feature forecasting models.

Exploiting this low-order structure, Sparse Sensor Placement Optimization for Classification (SSPOC, $p=20$) [@brunton2016sspoc] isolates the $K-1=2$ discriminant directions in a rank-25 POD basis to achieve 3.56 Annual Sharpe (+\$35,246.10 Cum PnL) using just 3.6% of the grid's buses and zero exogenous inputs. It outperforms whole-grid reconstruction (QR-Pivoting) [@manohar2018data], doubles the Sharpe of continuous sparse regression (POD-Lasso + Ridge, 1.78 Sharpe at $p=20$) by learning an explicit Abstain state that cuts turnover from 80.0% to 48.9%, and achieves statistical parity with 1,019-feature LEAR-Ensemble (3.29 Sharpe, Diebold-Mariano $p = 0.965$) [@lago2021forecasting] at $50\times$ lower dimensionality and 27%–34% lower drawdown. Finally, SSPOC produces an auditable "glass-box" model [@rudin2019stop] by placing 0/20 sensors inside Zone J and locking onto invariant upstream bottlenecks and cross-border ties (0.864 monthly Jaccard stability), separating fixed grid topology from shifting market regimes.

### 6.2 Limitations & Future Directions
Three practical extensions follow from our results. First, SSPOC can occasionally select multiple co-located units at the same power plant (such as Cricket Valley CC1–3 or Nine Mile 1–2) or assign noisy weights to collinear peakers inside N.Y.C. Using bootstrap resampling to penalize high-variance sensor weights reduces maximum drawdown to \$6,195.24 (3.53 Annual Sharpe), whereas variance-based Bayesian sensor placement criteria [@klishin2026energy] underperform SSPOC (1.71 vs. 3.59 Sharpe). Adding plant-level group sparsity ($\ell_{2,1}$) to these uncertainty penalties would prevent co-located unit clustering while keeping drawdown low.

Second, combining SSPOC's 20 physical bus sensors with DMDc's 48-hour Day-Ahead weather and load rollouts could merge real-time bottleneck detection with forward exogenous forecasts.

Third, our backtests trade a fixed 1 MWh unit position to isolate signal quality without moving market prices. Scaling to multi-megawatt institutional trading will require sizing bids inversely with Day-Ahead supply-curve slopes so large orders do not erode their own spread [@hubert2026trading; @almgren2001optimal].[^11]

[^11]: Following Almgren and Chriss [@almgren2001optimal] and Hubert et al. [@hubert2026trading], accounting for linear Day-Ahead bid-stack slope $\Lambda_t$ yields optimal position sizing $q_t^* = \min\big(q_{\max}, \max(0, |\hat{S}_t| - c) / (2\Lambda_t)\big)$, automatically reducing megawatt size during steep supply hours.


\clearpage

\noindent\textbf{CRediT Author Statement} (\url{https://niso.org})

\begingroup
\footnotesize
\setlength{\tabcolsep}{6pt}
\begin{tabular}{lll}
\toprule
\textbf{Role} & \textbf{Patrick Smith} & \textbf{Tyler Darwin} \\
\midrule
Conceptualization            & Lead & ---        \\
Data curation                & Lead & ---        \\
Formal analysis              & Lead & Supporting \\
Investigation                & Lead & Supporting \\
Methodology                  & Lead & Supporting \\
Software                     & Lead & Supporting \\
Validation                   & Lead & Supporting \\
Visualization                & Lead & Supporting \\
Writing -- original draft    & Lead & ---        \\
Writing -- review \& editing & Equal & Equal     \\
\bottomrule
\end{tabular}
\endgroup


\bigskip

\noindent\textbf{AI Tool Disclosure Statement}

AI tool disclosure: LLM assistants (Claude, Anthropic; Gemini, Google) assisted with code drafting, debugging, writing iteration, and figure generation. All analysis, results, and conclusions were reviewed and executed by the authors, who take full responsibility for the submitted work.

\bigskip

# References
