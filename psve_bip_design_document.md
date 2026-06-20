# PSCVE: Principal Stratum Controlled Vaccine Efficacy
## Package Design Document for Coding Agents

**Version:** 0.1 (Design Specification)  
**Purpose:** Statistical software for estimating vaccine efficacy curves as a function
of a post-vaccination immune biomarker in non-naive trial populations with imperfect
baseline immunogenicity predictors (BIPs).

---

## 1. Scientific Background and Motivation

### 1.1 Correlates of Risk vs. Correlates of Protection

An **immune correlate of risk (CoR)** is an immunologic biomarker in vaccine
recipients statistically associated with a clinical endpoint. An **immune correlate of
protection (CoP)** is a CoR that can be used to reliably predict vaccine efficacy (VE)
and hence accepted as a surrogate endpoint for accelerated approval or bridging.

As Gilbert et al. (2024, *Vaccine*) note, CoR evaluation is "a garden variety
statistical problem" involving regression methods configured to handle missing marker
data, right-censoring, and covariate adjustment. However, CoR analysis is *purely
associational*: it can only demonstrate that subgroups with higher immune marker levels
have lower disease rates — it cannot establish that the marker causally mediates
protection. Many mechanisms can produce a CoR that fails as a CoP.

VanderWeele (2013), cited in Gilbert et al. (2024), identifies three failure modes for
surrogate endpoints:
1. **Confounding** of the effect of the immune marker on the clinical outcome
2. **Failure of transitivity**, where subgroups with vaccine effects on the marker differ
   from subgroups with vaccine efficacy
3. **Off-target effects**, where the vaccine affects the outcome through pathways not
   mediated by the marker

Four statistical frameworks have been developed to evaluate CoPs causally. This
document focuses on the **Principal Surrogate VE (PSVE)** framework and its
relationship to the **Controlled VE (CVE)** framework.

---

### 1.2 The Four Frameworks: Summary and Key Assumptions

#### Framework 1: Principal Surrogate VE (PSVE)

**Estimand.** For each participant, define potential immune marker values S(1) (if
vaccinated) and S(0) (if placebo). The PSVE surface is:

$$\text{PSVE}(s_1, s_0) := \left[1 - \frac{P\{Y(1)=1 \mid S(1)=s_1,\, S(0)=s_0\}}{P\{Y(0)=1 \mid S(1)=s_1,\, S(0)=s_0\}}\right] \times 100\%$$

This measures VE within the **principal stratum** of participants who would achieve
marker value $s_1$ if vaccinated and $s_0$ if given placebo. For naive-only populations
where $S(0)=0$ for all placebo recipients, this simplifies to a curve PSVE($s_1$).

**Key identification assumption.** PSVE analysis does **not** require the
no-unmeasured-confounding (sequential ignorability) assumption. As stated explicitly in
Gilbert et al. (2024): *"PSVE analysis does not require the no unmeasured confounding
assumption; it replaces this with a design and/or modelling strategy for predicting
unmeasurable marker values under vaccine assignment for placebo recipients."* The
randomization of treatment A guarantees valid comparisons within principal strata,
because within a stratum defined by $(S(1), S(0))$, both the distribution of
unmeasured factors U and any background risk are held constant across arms.

**Key challenge.** $S(1)$ is unobserved for placebo recipients and $S(0)$ is unobserved
for vaccine recipients — these are counterfactual quantities. A **Baseline
Immunogenicity Predictor (BIP)** or crossover vaccination design is required to impute
these values.

**Existing implementations:** `pseval`, `pssmooth` (R packages).

**Critical constraint:** Both packages assume naive populations ($S(0) = 0$). Neither
handles non-naive populations where $S(0)$ varies in the placebo arm.

---

#### Framework 2: Controlled VE (CVE)

**Estimand.** Define $Y(a,s)$ as the potential outcome under treatment arm $a$ and
biomarker level set to $s$. The controlled risk is:

$$r_C(a,s) := P\{T(a,s) \leq t_0\}$$

For populations where $S(0)$ is constant (naive), the CVE curve is:

$$\text{CVE}(s_1) := 1 - \frac{r_C(1, s_1)}{P\{T(0) \leq t_0\}} = 1 - \frac{r_C(1,s_1)}{r_C(0,0)}$$

For non-naive populations where $S(0)$ varies, the full **CVE surface** is required:

$$\text{CVE}(s_1, s_0) := 1 - \frac{r_C(1,s_1)}{r_C(0,s_0)}$$

**Key identification assumption.** CVE identification requires **strong sequential
ignorability** (Assumption A2.2 in Gilbert et al. 2022): that $S$ and $T(a,s)$ are
independent given baseline covariates $X$, for each arm $a$. This is equivalent to
assuming no unmeasured confounder U jointly driving both $S$ and $T$. As Gilbert et al.
(2022, *Biostatistics*) state: *"As CoR analysis is based on observational data—the
biomarker value is not randomly assigned—a central concern is that unmeasured or
uncontrolled confounding of the association between S and T could render
$r_M(1,s) \neq r_C(1,s)$."*

Under sequential ignorability, the controlled risk equals the **marginalized risk**:

$$r_C(1,s) = r_M(1,s) := E_X\{P(T \leq t_0 \mid S=s,\, A=1,\, X)\}$$

This is the G-computation formula: the expected conditional risk in the vaccine arm,
averaged over the marginal distribution of $X$.

**Sensitivity analysis.** Gilbert et al. (2022) provide **E-values** and **conservative
bias bounds** for quantifying how strong unmeasured confounding would need to be to
explain away an observed association. The E-value for a point estimate $\hat{RR}_M$ is:

$$e_{\text{pt.est}} = 1 + \sqrt{\frac{1 - \hat{RR}_M}{\hat{RR}_M}}$$

**Existing implementation:** `vaccine` R package (Kenny et al. 2025).

**Affordances:**
- Analytic variance estimation via influence functions (no bootstrap required)
- Flexible biomarker modeling via natural cubic splines. As Kenny et al. (2025,
  *Statistics in Medicine*) state: *"rather than constraining the model to only include
  the biomarker as a linear term, the results we derive allow a flexible specification
  of the biomarker in the Cox model; this significantly expands the set of shapes the
  CR curve may take."*
- Pointwise CIs and uniform confidence bands
- Handles two-phase sampling via IPW-weighted Cox partial likelihood

**Critical constraints:**
1. Requires sequential ignorability — cannot accommodate unmeasured U
2. Denominator $r_C(0,0)$ is a **scalar** (overall placebo risk), hardcoded as the
   marginal event rate. This is appropriate only for naive populations ($S(0)=0$).
   For non-naive populations, the proper estimand requires $r_C(0, s_0)$ as a
   **function** of $s_0$, yielding the CVE surface, not a curve.
3. BIP cannot be included as a covariate without introducing problems (see Section 2.3).

---

#### Framework 3: Mediation of VE

**Estimand.** Decomposes overall VE into marker-mediated and non-marker-mediated
components via natural effects:

$$\text{Non-marker-mediated VE} := \left[1 - \frac{P\{Y(1,S(0))=1\}}{P\{Y(0,S(0))=1\}}\right] \times 100\%$$

**Key assumption.** Requires sequential ignorability AND no confounders of the $S$–$Y$
relationship that are themselves caused by treatment assignment.

**Existing implementation:** `natmed2` (R package, Benkeser et al.)

**Constraint for non-naive populations.** The cross-world quantity $Y(1,S(0))$ —
outcome under vaccination but with the marker set to its placebo value — is difficult
to estimate when $S(0)$ varies. Additionally, the analysis is heavily influenced by VE
estimates for participants with no vaccine effect on the marker, requiring many such
participants.

---

#### Framework 4: Stochastic Interventional VE (SVE)

**Estimand.** VE under a stochastic shift of marker values by a constant $d$:

$$\text{SVE}(d) := \left[1 - \frac{P\{Y(1, S(1,d))=1\}}{P\{Y(0)=1\}}\right] \times 100\%$$

**Key advantage.** SVE considers shifts relative to each participant's observed value
rather than setting everyone to a fixed level. Gilbert et al. (2024) note this "posits
a more plausible intervention than the CVE framework" because it accounts for
differences in immunity that are difficult to manipulate and can accommodate
participant-specific shift functions.

**Existing implementation:** `txshift` (R package, Hejazi et al.)

**Constraint.** Like CVE, SVE requires sequential ignorability. The numerator is
estimated from vaccine arm data only, making implementation similar across naive and
non-naive populations, but the confounding problem is not resolved.

---

### 1.3 Summary: Constraints Across Existing Packages

| Package | Framework | Sequential Ignorability Required | BIP Support | Non-Naive (Variable S(0)) | Spline Marker | Analytic Variance |
|---|---|---|---|---|---|---|
| `vaccine` | CVE/CR | **Yes** | No | No (scalar denominator) | **Yes** | **Yes** |
| `pseval` | PSVE | No | **Yes** | No (naive only) | Limited | No |
| `pssmooth` | PSVE | No | **Yes** | No (naive only) | **Yes** | No |
| `txshift` | SVE | **Yes** | No | Partial | No | **Yes** |
| `natmed2` | Mediation | **Yes** | No | Limited | No | **Yes** |

**No existing package handles the combination of:**
- Post-vaccination biomarker (requiring causal analysis beyond CoR)
- Non-naive population (variable $S(0)$ in placebo arm)
- BIP-based counterfactual imputation (to avoid sequential ignorability assumption)
- Flexible spline-based marker modeling
- Analytic variance propagating BIP imputation uncertainty

---

## 2. The Problem Scenario Motivating a Novel Method

### 2.1 Setting

We have a randomized, placebo-controlled vaccine efficacy trial in a **non-naive
population** (e.g., TB or dengue where prior infection is common). The trial includes:

- $n_1$ vaccine arm participants, $n_0$ placebo arm participants
- A **post-vaccination immune biomarker** $S$ measured at a fixed time $\tau$ after
  vaccination (e.g., BAMA IgG, ICS cytokine response, AUTC from dilution curve)
- **Two-phase sampling** in the vaccine arm: $S$ measured in a subcohort plus all cases
- Biological variation in $S$ in the **placebo arm** (S(0) varies): participants have
  prior immunity from natural infection or BCG, so $S(0) \neq 0$
- A **baseline immunogenicity predictor (BIP)**: a pre-vaccination measurement that
  predicts post-vaccination marker response (e.g., baseline antibody titer, RNA-seq
  transcriptomic signature, age, HLA type, prior infection serostatus)

### 2.2 The Confounding Problem: Why CVE Alone is Insufficient

The CVE framework identifies $r_C(1,s) = r_M(1,s)$ only under sequential ignorability
(Assumption A2.2): that after conditioning on $X$, the biomarker $S$ is independent of
potential outcomes $T(1,s)$. This assumption fails when an unmeasured factor $U$
(representing latent immune competence or prior exposure history) jointly drives both
$S$ (strong vaccine response) and $T$ (low disease risk independently of the vaccine).

The DAG in Figure 1B of Gilbert et al. (2022) illustrates this: a direct arrow from
$U$ into both $S$ and $T$ creates confounding that cannot be removed by conditioning
on observed $X$ alone.

### 2.3 Why Including BIP as a CVE Covariate is Problematic

An intuitive response to this problem is to include BIP as an additional covariate in
the `vaccine` package's Cox model, on the reasoning that BIP $\approx U$ and
conditioning on BIP reduces residual confounding. This reasoning is valid **only if
BIP independently predicts $T$ in the placebo arm** (i.e., BIP is truly a U proxy).

However, a BIP that predicts vaccine response ($S(1)$) but has no independent causal
effect on $T$ — i.e., a pure **treatment predictor** — creates a different problem.
In this case:

- Vaccine arm: BIP $\rightarrow$ $S(1)$ $\rightarrow$ $T$ (causal mediation)
- Placebo arm: BIP $\rightarrow$ no reduction in $T$ (because $S(1)$ was never induced)

Including BIP as a covariate in the vaccine arm Cox model creates **high collinearity
between BIP and $S$**. In finite samples (which are the norm in vaccine trials with
limited breakthrough events), this inflates the variance of $\hat{\beta}_S$ and can
attenuate the estimated dose-response curve for $S$ on $T$. More fundamentally, it
is a **category error**: BIP is being treated as a confounder when it is a treatment
predictor.

**Diagnostic:** The BIP–$T$ association in the placebo arm distinguishes the two cases:
- BIP $\rightarrow$ low $T$ in placebo arm: BIP is a U proxy; include as CVE covariate
- BIP $\not\rightarrow$ low $T$ in placebo arm: BIP is a treatment predictor; use in
  PSVE for counterfactual imputation, not as CVE covariate

### 2.4 The Mixed BIP Scenario

In realistic non-naive settings, BIP is often **mixed**: it partially captures U (and
thus independently predicts $T$ in the placebo arm) and partially captures the
potential vaccine response (and thus predicts $T$ in the vaccine arm only through $S$).
Neither the CVE framework (which ignores the BIP-as-imputer role) nor the PSVE
framework as implemented in `pseval`/`pssmooth` (which does not handle variable $S(0)$)
addresses this combination.

### 2.5 The Variable S(0) Problem for CVE

For non-naive populations, the `vaccine` package estimates:

$$\text{CVE}_{\text{package}}(s_1) = 1 - \frac{\hat{r}_M(1, s_1)}{\hat{r}_M(0, 0)_{\text{marginal}}}$$

where the denominator is the marginal (unconditional) placebo event rate. This
compares the vaccine arm controlled risk at level $s_1$ against the **average** placebo
risk across all values of $S(0)$. When $S(0)$ varies substantially and $S(0)$
causally or associatively predicts $T$, this denominator misrepresents the relevant
comparator. The appropriate estimand requires $r_C(0, s_0)$ as a function of $s_0$,
yielding the full CVE surface rather than a curve.

---

## 3. Novel Method: PSCVE

### 3.1 Target Estimand

We target the **PSVE curve marginalized over the distribution of $S(0)$**, for a
non-naive population with imperfect BIP:

$$\boxed{\text{PSVE}(s_1) := 1 - \frac{E_{X, S(0)}\left\{P(T(1) \leq t_0 \mid S(1)=s_1,\, S(0),\, X)\right\}}{E_{X, S(0)}\left\{P(T(0) \leq t_0 \mid S(1)=s_1,\, S(0),\, X)\right\}}}$$

This curve:
- Is protected by randomization within principal strata $(S(1), S(0))$
- Does **not** require sequential ignorability for the part of BIP that is a pure
  treatment predictor
- Marginalizes over the population distribution of $S(0)$, producing a curve (not a
  surface) as a function of $s_1$ alone
- Requires BIP-based imputation of $S(1)$ for placebo recipients and $S(0)$ for
  vaccine recipients
- Accounts for variable $S(0)$ through conditioning in both arm-specific outcome models

### 3.2 Notation

| Symbol | Definition |
|---|---|
| $A \in \{0,1\}$ | Treatment arm (1=vaccine, 0=placebo) |
| $S(a)$ | Potential post-vaccination marker under arm $a$ |
| $T(a,s)$ | Potential failure time under arm $a$ and marker set to $s$ |
| $Y = I(T \leq t_0)$ | Binary endpoint indicator |
| $X$ | Baseline covariate vector |
| $\text{BIP}$ | Baseline immunogenicity predictor |
| $Z$ | Phase-two sampling indicator ($Z=1$ if $S$ measured) |
| $\pi(X, \Delta)$ | Phase-two sampling probability |
| $C$ | Right-censoring time |
| $\tau$ | Post-vaccination marker measurement time |
| $t_0$ | Study endpoint time |
| $r_C(a,s)$ | Controlled risk: $P\{T(a,s) \leq t_0\}$ |
| $r_M(a,s)$ | Marginalized risk: $E_X\{P(T \leq t_0 \mid S=s, A=a, X)\}$ |

### 3.3 Identification Assumptions

1. **SUTVA:** No interference between participants; the observed outcome equals the
   potential outcome under the assigned treatment.
2. **Randomization:** $A \perp (T(0,s), T(1,s), S(0), S(1)) \mid X$ for all $s$.
3. **BIP ignorability (replaces sequential ignorability):** Conditional on $(X, \text{BIP})$,
   the imputed $\hat{S}(1)$ for placebo recipients is a consistent predictor of the
   true $S(1)$; i.e., the BIP model is correctly specified.
4. **Positivity (vaccine arm):** $P(Z=1 \mid X, \Delta) > 0$ almost surely.
5. **Positivity (marker):** For all $s_1$ of interest, $f(S(1)=s_1 \mid X, A=1) > 0$
   almost surely.
6. **Independent censoring:** $C \perp T \mid (X, S, A)$.
7. **No pre-marker events:** $P(T > \tau) = 1$ for all participants.

### 3.4 Statistical Algorithm

#### Step 1: Estimate Two-Phase Sampling Weights

For vaccine arm participants with phase-one data $(X_i, Y_i, \Delta_i)$, estimate the
sampling probability:

$$\hat{\pi}(w_k) := \frac{\sum_{i=1}^{n_1} I(W_i = w_k) Z_i}{\sum_{i=1}^{n_1} I(W_i = w_k)}$$

where $W_i = w(X_i, Y_i, \Delta_i)$ indexes sampling strata, and IPS weights are
$\hat{w}_i = 1/\hat{\pi}(W_i)$.

#### Step 2: BIP Imputation Models (SuperLearner)

Fit bidirectional imputation models using SuperLearner (a cross-validated ensemble):

**Vaccine arm model** (predicts $S(1)$ from BIP and $X$):
$$\hat{f}_1: (X, \text{BIP}) \mapsto \hat{S}(1)$$
Fit using IPW-weighted SuperLearner on vaccine arm phase-two participants.
Generate: $\hat{S}(1)_j$ for each placebo recipient $j$.

**Placebo arm model** (predicts $S(0)$ from BIP and $X$):
$$\hat{f}_0: (X, \text{BIP}) \mapsto \hat{S}(0)$$
Fit using SuperLearner on placebo arm participants with observed $S(0)$.
Generate: $\hat{S}(0)_i$ for each vaccine recipient $i$.

Use **$K$-fold cross-fitting** (honest OOF predictions) to avoid overfitting bias in
downstream TMLE steps.

#### Step 3: IPW-Weighted Cox Outcome Models with Splines

**Vaccine arm outcome model:**

$$\lambda(t \mid S(1)=s, \hat{S}(0), X, A=1) = \lambda_0(t) \exp\left(\beta_{S}^\top b(s) + \beta_{\hat{S}_0} \hat{S}(0) + \beta_X^\top X\right)$$

where $b(s) = (b_1(s), \ldots, b_K(s))^\top$ is a natural cubic spline basis in $s$
with $K$ degrees of freedom (default $K=4$; knots at equally spaced quantiles of the
observed $S(1)$ distribution in the vaccine arm, boundary knots at the 5th and 95th
percentiles — following Kenny et al. 2025 Section 4.1).

Parameters estimated via IPS-weighted partial likelihood score equations (Kenny et al.
2025, Eq. 2):

$$\frac{1}{n_1} \sum_{i=1}^{n_1} \frac{Z_i}{\hat{\pi}(W_i)} \Delta_i \left\{V_i - \frac{\dot{s}_n(Y_i, \beta)}{s_n(Y_i, \beta)}\right\} = 0$$

**Placebo arm outcome model:**

$$\lambda(t \mid \hat{S}(1)=s_1, S(0), X, A=0) = \lambda_0^{(0)}(t) \exp\left(\beta_{s_1}^\top b(s_1) + \beta_{S_0} S(0) + \beta_X^{(0)\top} X\right)$$

Fitted on all placebo arm participants using $\hat{S}(1)_j$ as the marker variable and
observed $S(0)_j$ as a covariate. No two-phase sampling weights needed if placebo arm
data are fully observed.

#### Step 4: G-Computation (Initial Estimates)

For a grid of marker values $s_1 \in \mathcal{S}$, compute:

**Numerator** (vaccine arm controlled risk at $s_1$):
$$\hat{r}_{M,n}(1, s_1) = 1 - \frac{1}{n_1} \sum_{i=1}^{n_1} \hat{Q}_1(t_0 \mid s_1, \hat{S}(0)_i, X_i)$$

where $\hat{Q}_1(t \mid s, \hat{s}_0, x) = \exp\left(-\exp(\hat{\beta}_S^\top b(s) + \hat{\beta}_{\hat{S}_0} \hat{s}_0 + \hat{\beta}_X^\top x)\,\hat{\Lambda}_0(t)\right)$

**Denominator** (placebo arm controlled risk for $S(1)=s_1$ participants):
$$\hat{r}_{M,m}(0, s_1) = 1 - \frac{1}{n_0} \sum_{j=1}^{n_0} \hat{Q}_0(t_0 \mid s_1, S(0)_j, X_j)$$

**PSVE curve (initial estimate):**
$$\widehat{\text{PSVE}}^{(0)}(s_1) = 1 - \frac{\hat{r}_{M,n}(1, s_1)}{\hat{r}_{M,m}(0, s_1)}$$

#### Step 5: TMLE Targeting (Doubly Robust Correction)

The initial G-computation estimates may be biased if the outcome models or BIP
imputation models are misspecified. A targeted learning step corrects this.

**Clever covariates** for vaccine and placebo arm outcome models:

$$H_1(s_1, O_i) = \frac{I(S_i = s_1)}{\hat{f}_1(s_1 \mid X_i)} \cdot \frac{Z_i}{\hat{\pi}(W_i)}$$

$$H_0(s_1, O_j) = \frac{I(\hat{S}(1)_j \approx s_1)}{\hat{f}_0(s_1 \mid X_j, \text{BIP}_j)}$$

**Logistic submodel targeting:**
$$\text{logit}\,\hat{Q}_a^*(t_0 \mid \cdot) = \text{logit}\,\hat{Q}_a^{(0)}(t_0 \mid \cdot) + \hat{\varepsilon}_a \cdot H_a$$

where $\hat{\varepsilon}_a$ is estimated by fitting a logistic regression of the observed
outcome on $H_a$ with offset $\text{logit}\,\hat{Q}_a^{(0)}$.

**Targeted PSVE estimate:**
$$\widehat{\text{PSVE}}^*(s_1) = 1 - \frac{1 - \bar{Q}_1^*(s_1)}{1 - \bar{Q}_0^*(s_1)}$$

where $\bar{Q}_a^*(s_1) = \frac{1}{n_a} \sum_i \hat{Q}_a^*(t_0 \mid s_1, \cdot)$

The TMLE estimate achieves the **semiparametric efficiency bound** if either the
outcome model or the BIP model is correctly specified (double robustness).

#### Step 6: Influence Function-Based Variance

Following the linearization approach of Kenny et al. (2025) extended to the PSVE
estimand with BIP, the influence function for $\widehat{\text{PSVE}}^*(s_1)$ has four
additive components:

$$\varphi_{\text{PSVE},s_1}(O_i) = \varphi_{\text{Cox},s_1}(O_i) + \varphi_{\text{BIP},s_1}(O_i) + \varphi_{\text{IPS},s_1}(O_i) + \varphi_{\text{pbo},s_1}(R_j)$$

where:
- $\varphi_{\text{Cox},s_1}$: influence from Cox model parameters $(\hat{\beta}, \hat{\Lambda}_0)$ — derived analytically in Kenny et al. (2025) Theorem 1
- $\varphi_{\text{BIP},s_1}$: influence from BIP imputation model estimation — **new component** derived in this package
- $\varphi_{\text{IPS},s_1}$: influence from IPS weight estimation — derived in Kenny et al. (2025)
- $\varphi_{\text{pbo},s_1}$: influence from placebo arm outcome model and $S(0)$ observation

**Pointwise variance:**
$$\hat{\sigma}^2_{\text{PSVE}}(s_1) = \frac{1}{n} \sum_{i=1}^{n} \hat{\varphi}_{\text{PSVE},s_1}(O_i)^2$$

**Pointwise 95% CI** (logit-scale, back-transformed):
$$\left[\text{expit}\!\left(\text{logit}(\widehat{\text{PSVE}}^*) \pm 1.96 \cdot \hat{\sigma}(s_1) / \sqrt{n}\right)\right]$$

**Uniform 95% confidence band** (Monte Carlo critical value):

The process $\{n^{1/2}(\widehat{\text{PSVE}}^*(s_1) - \text{PSVE}(s_1)) : s_1 \in \mathcal{S}\}$
converges to a mean-zero Gaussian process. The critical value $\tilde{c}_{n,\alpha}$ is
estimated by drawing from a multivariate normal with estimated covariance matrix
$\hat{\Sigma}(s_1, s_2) = \frac{1}{n}\sum_i \hat{\varphi}_{s_1}(O_i)\hat{\varphi}_{s_2}(O_i)$
and computing the $(1-\alpha)$ quantile of the supremum — following Kenny et al.
(2025), Section 3.3.

#### Step 7: Sensitivity Analysis (Three Layers)

**Layer 1 — BIP model uncertainty (ignorance intervals):**

Vary the SuperLearner library across plausible specifications $\mathcal{M}_1, \ldots, \mathcal{M}_B$ and compute $\widehat{\text{PSVE}}_b^*(s_1)$ for each:

$$\text{II}(s_1) = \left[\min_b \widehat{\text{PSVE}}_b^*(s_1),\; \max_b \widehat{\text{PSVE}}_b^*(s_1)\right]$$

The **estimated uncertainty interval (EUI)** combines the ignorance interval with
pointwise sampling uncertainty:

$$\text{EUI}(s_1) = \text{II}(s_1) \oplus 1.96 \cdot \hat{\sigma}(s_1)/\sqrt{n}$$

**Layer 2 — Residual U confounding (E-values):**

Following Gilbert et al. (2022), for any two marker levels $s_1 < s_1'$ with
$\hat{RR}_M = \hat{r}_M(1,s_1')/\hat{r}_M(1,s_1) < 1$:

$$e_{\text{pt.est}}(s_1, s_1') = 1 + \sqrt{\frac{1 - \hat{RR}_M}{\hat{RR}_M}}$$

Conservative bias-bounded controlled risk ratio (Gilbert et al. 2022, Eq. 4.8):

$$\hat{RR}_C \leq \hat{RR}_M \times B(\text{RR}_{UD}, \text{RR}_{EU})$$

where $B = \text{RR}_{UD} \times \text{RR}_{EU} / (\text{RR}_{UD} + \text{RR}_{EU} - 1)$.

**Layer 3 — Mixed BIP (partial U proxy, partial treatment predictor):**

Parametrize the fraction $\alpha \in [0,1]$ of BIP–$T$ association that operates
through $U$ (vs. through $S$). When $\alpha=0$, BIP is a pure treatment predictor and
the PSVE analysis is fully appropriate. When $\alpha=1$, BIP captures U and the CVE
analysis with BIP as a covariate would be appropriate. For intermediate $\alpha$, the
BIP imputation introduces partial confounding into the placebo arm outcome model.
Vary $\alpha$ over a grid and trace the implied PSVE curve, producing a second
ignorance interval.

---

## 4. Borrowed Concepts and Implementations vs. New Developments

### 4.1 Borrowed Directly

| Component | Source |
|---|---|
| IPW-weighted Cox partial likelihood (Eq. 2) | Kenny et al. 2025, Section 3.1 |
| Natural cubic spline basis for marker | Kenny et al. 2025, Section 4.1 |
| Influence function for $\hat{\beta}_n$ and $\hat{\Lambda}_n$ (Lemma 1, Theorem 1) | Kenny et al. 2025, Section 3.2 |
| Uniform band construction via Monte Carlo | Kenny et al. 2025, Section 3.3 |
| Logit-scale CI construction | Kenny et al. 2025, Section 3.3 |
| E-value formula and bias function | Gilbert et al. 2022, Section 4 |
| Conservative controlled risk curve | Gilbert et al. 2022, Eqs. 4.9–4.10 |
| TMLE for binary outcomes | Benkeser et al. 2019 (survtmle) |
| Survival TMLE with machine learning | Westling et al. 2021/2024 |
| PSVE framework and BIP concept | Gilbert & Hudgens 2008; Follmann 2006 |
| SuperLearner cross-validation | van der Laan et al. 2007 |
| IPS weight estimation by stratum | Breslow & Holubkov 1997; Kenny et al. 2025, Eq. after (3) |
| Ignorance intervals / EUI for BIP sensitivity | Gilbert-Hudgens PSVE literature |

### 4.2 New Developments Required

| Component | Why New |
|---|---|
| Influence function component for BIP imputation ($\varphi_{\text{BIP}}$) | Not derived in any existing paper for the PSVE+BIP+survival estimand |
| Bidirectional BIP models ($\hat{f}_1$, $\hat{f}_0$) with cross-fitting | Specific to non-naive PSVE; `pseval` only goes in one direction |
| Placebo arm outcome model with imputed $\hat{S}(1)$ as marker | Required for non-naive PSVE denominator; not in any existing package |
| TMLE targeting for PSVE surface/curve in survival setting | Survival TMLE exists (survtmle) but not adapted for PSVE with BIP |
| Sensitivity analysis for mixed BIP ($\alpha$-parametrization) | New; extends Gilbert et al. 2022 sensitivity to BIP uncertainty |
| Unified G-computation combining both arm-specific spline Cox models | Requires coordinating two separate IPW-Cox fits with shared covariate grid |
| Uniform bands for PSVE curve | Kenny et al. 2025 derives this for CVE/CR; needs extension to PSVE ratio |

---

## 5. Package Architecture and Pseudocode

### 5.1 External Dependencies

```
# Core scientific Python
numpy >= 1.24
scipy >= 1.10
pandas >= 2.0

# Survival analysis
lifelines >= 0.27          # Cox model, Kaplan-Meier
scikit-survival >= 0.21    # Alternative Cox + survival ML

# Machine learning (SuperLearner components)
scikit-learn >= 1.3        # Base learners, cross-validation
lightgbm >= 4.0            # Gradient boosting learner
xgboost >= 2.0             # Gradient boosting learner

# Splines
patsy >= 0.5               # Natural cubic spline basis (ns())
# OR
pygam >= 0.9               # Generalized additive models

# Parallelization
joblib >= 1.3              # Parallel bootstrap / Monte Carlo

# Optimization
scipy.optimize             # Logistic submodel (TMLE targeting)

# Visualization
matplotlib >= 3.7
plotly >= 5.15             # Interactive plots

# Statistical utilities
statsmodels >= 0.14        # Additional regression tools, influence functions
```

### 5.2 Package Structure

```
pscve/
│
├── __init__.py
│
├── data/
│   ├── __init__.py
│   ├── trial_data.py           # TrialData dataclass: validates inputs,
│   │                           # stores arm assignments, times, events,
│   │                           # covariates, BIP, phase-two indicators
│   ├── two_phase.py            # IPSSampling: estimate π(W), compute weights
│   └── transforms.py           # Marker rescaling, spline basis construction
│
├── imputation/
│   ├── __init__.py
│   ├── superlearner.py         # SuperLearner: cross-validated ensemble
│   │                           # for predicting S from (X, BIP)
│   ├── crossfit.py             # KFoldCrossFitter: honest OOF predictions
│   │                           # prevents overfitting in TMLE step
│   └── bip_diagnostics.py      # BIPDiagnostics: test BIP-T association
│                               # in placebo arm (Cox model coefficient test)
│
├── estimation/
│   ├── __init__.py
│   ├── cox_ipw.py              # IPWCoxModel: IPS-weighted Cox PH model
│   │                           # with spline basis for marker
│   │                           # Implements Kenny et al. 2025 estimator
│   ├── breslow.py              # BreslowEstimator: IPS-weighted baseline
│   │                           # cumulative hazard (Kenny et al. 2025 Eq. 3)
│   ├── gcalc.py                # GComputation: marginalize conditional
│   │                           # survival over covariate distribution
│   └── tmle.py                 # SurvivalTMLE: targeted learning step
│                               # for doubly robust correction
│
├── inference/
│   ├── __init__.py
│   ├── influence/
│   │   ├── __init__.py
│   │   ├── cox_if.py           # phi_beta, phi_Lambda: Cox parameter IF
│   │   │                       # from Kenny et al. 2025 Lemma 1
│   │   ├── ips_if.py           # phi_ips: IPS weight estimation IF
│   │   ├── bip_if.py           # phi_bip: NEW — BIP imputation model IF
│   │   └── psve_if.py          # phi_psve: combined PSVE IF (delta method)
│   ├── variance.py             # AnalyticVariance: sigma^2(s1) from IF
│   ├── bootstrap.py            # StratifiedBootstrap: fallback / validation
│   └── bands.py                # ConfidenceBands: pointwise CIs and
│                               # uniform bands via Monte Carlo
│
├── curves/
│   ├── __init__.py
│   ├── psve.py                 # PSVECurve: main estimator class
│   │                           # orchestrates Steps 1-7
│   ├── cve.py                  # CVECurve: for comparison (vaccine pkg logic)
│   └── cr.py                   # CRCurve: controlled risk curve
│
├── sensitivity/
│   ├── __init__.py
│   ├── evalue.py               # EValue: E-value and conservative bounds
│   │                           # (Gilbert et al. 2022 Section 4)
│   ├── bias_func.py            # BiasFunction: RR_UD, RR_EU parametrization
│   ├── bip_ignorance.py        # BIPIgnorance: ignorance intervals over
│   │                           # SuperLearner library specifications
│   └── mixed_bip.py            # MixedBIP: alpha-parametrization sensitivity
│                               # for partial U proxy / treatment predictor
│
└── viz/
    ├── __init__.py
    ├── curves.py               # plot_psve_curve, plot_cve_curve
    ├── surface.py              # plot_psve_surface (for s1, s0 grid)
    ├── diagnostics.py          # plot_bip_diagnostics, plot_bip_vs_s
    └── sensitivity.py          # plot_evalue, plot_ignorance_interval
```

### 5.3 Core Classes and Interfaces

#### 5.3.1 TrialData

```python
class TrialData:
    """
    Container for vaccine trial data. Validates structure on construction.

    Parameters
    ----------
    df : pd.DataFrame
        One row per participant. Must contain all required columns.
    arm_col : str
        Column name for treatment arm (1=vaccine, 0=placebo).
    time_col : str
        Column name for observed follow-up time (min(T, C)).
    event_col : str
        Column name for event indicator (1=event, 0=censored).
    marker_col : str
        Column name for post-vaccination biomarker S.
        May be NaN for phase-one-only participants in vaccine arm.
    phase2_col : str
        Column name for phase-two sampling indicator Z (1=S measured).
    bip_col : str or list of str
        Column name(s) for baseline immunogenicity predictor(s).
    covariate_cols : list of str
        Column names for baseline covariates X.
    t0 : float
        Study endpoint time of interest.
    tau : float
        Marker measurement time (must be < t0).

    Properties
    ----------
    vaccine_arm : pd.DataFrame   -- participants with arm_col == 1
    placebo_arm : pd.DataFrame   -- participants with arm_col == 0
    phase2_sample : pd.DataFrame -- vaccine arm participants with Z == 1
    n_vax, n_pbo : int           -- arm sample sizes
    n_events_vax, n_events_pbo   -- event counts
    """
```

#### 5.3.2 SuperLearner

```python
class SuperLearner:
    """
    Cross-validated ensemble learner for BIP imputation.
    Predicts S from (X, BIP) with honest out-of-fold predictions.

    Parameters
    ----------
    learners : list of sklearn-compatible estimators
        Base learners. Default library:
        [LinearRegression(),
         Ridge(alpha=1.0),
         Lasso(alpha=0.1),
         RandomForestRegressor(n_estimators=200),
         GradientBoostingRegressor(),
         KernelRidge(kernel='rbf')]
    cv_folds : int
        Number of cross-fitting folds (default 5).
    meta_learner : estimator
        Meta-learner for combining base predictions (default NNLS).
    weights : array-like, optional
        IPS weights for weighted fitting (vaccine arm only).

    Methods
    -------
    fit(X, y, weights=None)
        Fit base learners and meta-learner via K-fold CV.
    predict(X)
        Generate ensemble predictions (in-sample or out-of-sample).
    predict_oof(X, y, weights=None)
        Generate honest out-of-fold predictions for TMLE.
    get_learner_weights()
        Return SuperLearner meta-weights for each base learner.
    """
```

#### 5.3.3 IPWCoxModel

```python
class IPWCoxModel:
    """
    IPS-weighted Cox proportional hazards model with flexible marker
    specification. Implements estimator from Kenny et al. (2025).

    Parameters
    ----------
    marker_col : str
        Column containing observed marker values (S for vaccine arm;
        imputed S1_hat or S0_hat for placebo arm models).
    covariate_cols : list of str
        Baseline covariates to include (NOT including BIP; see Section 2.3).
    marker_transform : str or callable
        How to enter marker into linear predictor:
        'linear'    -- basic Cox model, b(s) = s
        'ns'        -- natural cubic spline (default, K=4)
        'ns8'       -- natural cubic spline, K=8
        callable    -- user-supplied basis function b(s)
    spline_df : int
        Degrees of freedom for natural cubic spline (default 4).
    spline_boundary_quantiles : tuple
        Quantiles for boundary knots (default (0.05, 0.95)).
    weights_col : str, optional
        Column of IPS weights (None = no weighting, i.e., placebo arm).
    t0 : float
        Study endpoint time.

    Methods
    -------
    fit(data)
        Estimate (beta, Lambda_0) via IPS-weighted partial likelihood.
        Stores: self.beta_, self.Lambda0_, self.spline_basis_
    predict_survival(data, marker_value, t)
        Compute Q(x, s) = P(T > t | S=s, X=x) for each row of data
        with marker set to marker_value.
    predict_risk(data, marker_value)
        Compute 1 - Q(x, s, t0) for each row (marginalized risk component).
    get_influence_functions(data, s_grid)
        Compute phi_beta(O_i) and phi_Lambda(O_i) for s in s_grid.
        Uses derivations in Kenny et al. (2025) Lemma 1.
    """
```

#### 5.3.4 PSVECurve (Main Estimator)

```python
class PSVECurve:
    """
    Principal Surrogate Vaccine Efficacy curve estimator for non-naive
    populations with BIP-based counterfactual imputation.

    Parameters
    ----------
    data : TrialData
        Trial data object.
    s_grid : array-like
        Grid of marker values s1 at which to evaluate PSVE(s1).
        Default: 100 equally spaced quantiles of observed S in vaccine arm.
    bip_learners : list, optional
        SuperLearner library for BIP imputation models.
        Default: [LinearRegression, Ridge, RandomForest, GBM, ElasticNet]
    outcome_spline_df : int
        Degrees of freedom for spline in Cox outcome models (default 4).
    tmle : bool
        Whether to apply TMLE targeting step (default True).
    variance_method : str
        'analytic' (default) -- influence function-based
        'bootstrap'          -- stratified bootstrap (for validation)
    n_bootstrap : int
        Bootstrap replicates if variance_method='bootstrap' (default 500).
    n_mc_bands : int
        Monte Carlo samples for uniform band critical value (default 10000).
    cv_folds : int
        Cross-fitting folds for BIP imputation (default 5).
    alpha : float
        Significance level for CIs and bands (default 0.05).
    seed : int
        Random seed for reproducibility.
    n_jobs : int
        Parallelization via joblib (default -1 = all cores).

    Methods
    -------
    fit()
        Execute full estimation pipeline (Steps 1-6).
        Stores all intermediate objects as attributes.
    summary()
        Return DataFrame: s1, psve_est, ci_lower, ci_upper, band_lower,
        band_upper, r_vax, r_pbo.
    plot(include_bands=True, include_density=True)
        Matplotlib figure of PSVE curve with CIs and marker density.
    sensitivity_analysis(
        bip_libraries=None,     # Layer 1: BIP model ignorance
        rr_ud_grid=None,        # Layer 2: E-value / bias function
        alpha_grid=None         # Layer 3: mixed BIP
    )
        Return SensitivityResults object with ignorance intervals and EUIs.

    Attributes (after fit())
    -------------------------
    ips_weights_      -- estimated IPS weights for vaccine arm
    s1_hat_pbo_       -- imputed S(1) for placebo arm (from BIP model)
    s0_hat_vax_       -- imputed S(0) for vaccine arm (from BIP model)
    cox_vax_          -- fitted IPWCoxModel for vaccine arm
    cox_pbo_          -- fitted IPWCoxModel for placebo arm (marker = s1_hat)
    r_vax_            -- array of r_M(1, s1) for each s1 in s_grid
    r_pbo_            -- array of r_M(0, s1) for each s1 in s_grid
    psve_est_         -- array of PSVE(s1) point estimates
    influence_fns_    -- (n, len(s_grid)) array of phi_psve(O_i)
    sigma_            -- array of pointwise SE estimates
    ci_lower_         -- pointwise 95% CI lower bounds
    ci_upper_         -- pointwise 95% CI upper bounds
    band_lower_       -- uniform 95% band lower bounds
    band_upper_       -- uniform 95% band upper bounds
    c_alpha_          -- Monte Carlo critical value for uniform band
    """

    def fit(self):
        # Step 1: IPS weights
        self.ips_weights_ = IPSSampling(
            strata_col='W',
            phase2_col=self.data.phase2_col
        ).fit_transform(self.data.vaccine_arm)

        # Step 2: BIP imputation with cross-fitting
        cf = KFoldCrossFitter(k=self.cv_folds, seed=self.seed)

        sl_vax = SuperLearner(
            learners=self.bip_learners,
            weights=self.ips_weights_
        )
        self.s1_hat_pbo_ = cf.fit_predict(
            model=sl_vax,
            X_train=self.data.vaccine_arm[bip_and_covariates],
            y_train=self.data.phase2_sample[self.data.marker_col],
            X_pred=self.data.placebo_arm[bip_and_covariates]
        )

        sl_pbo = SuperLearner(learners=self.bip_learners)
        self.s0_hat_vax_ = cf.fit_predict(
            model=sl_pbo,
            X_train=self.data.placebo_arm[bip_and_covariates],
            y_train=self.data.placebo_arm[self.data.marker_col],
            X_pred=self.data.vaccine_arm[bip_and_covariates]
        )

        # Step 3: Cox outcome models
        # Vaccine arm: S(1) observed, S(0)_hat as covariate
        self.cox_vax_ = IPWCoxModel(
            marker_col=self.data.marker_col,
            covariate_cols=self.data.covariate_cols + ['s0_hat'],
            marker_transform='ns',
            spline_df=self.outcome_spline_df,
            weights_col='ips_weight',
            t0=self.data.t0
        ).fit(self.data.vaccine_arm.assign(s0_hat=self.s0_hat_vax_,
                                            ips_weight=self.ips_weights_))

        # Placebo arm: S(1)_hat as marker, S(0) observed as covariate
        self.cox_pbo_ = IPWCoxModel(
            marker_col='s1_hat',
            covariate_cols=self.data.covariate_cols + [self.data.marker_col],
            marker_transform='ns',
            spline_df=self.outcome_spline_df,
            weights_col=None,
            t0=self.data.t0
        ).fit(self.data.placebo_arm.assign(s1_hat=self.s1_hat_pbo_))

        # Step 4: G-computation
        self.r_vax_ = np.array([
            self.cox_vax_.predict_risk(
                data=self.data.vaccine_arm.assign(s0_hat=self.s0_hat_vax_),
                marker_value=s1
            ).mean()
            for s1 in self.s_grid
        ])

        self.r_pbo_ = np.array([
            self.cox_pbo_.predict_risk(
                data=self.data.placebo_arm.assign(s1_hat=self.s1_hat_pbo_),
                marker_value=s1
            ).mean()
            for s1 in self.s_grid
        ])

        psve_initial = 1 - self.r_vax_ / self.r_pbo_

        # Step 5: TMLE targeting
        if self.tmle:
            tmle = SurvivalTMLE(data=self.data, cox_vax=self.cox_vax_,
                                cox_pbo=self.cox_pbo_, s_grid=self.s_grid,
                                ips_weights=self.ips_weights_)
            self.r_vax_, self.r_pbo_ = tmle.target()
            self.psve_est_ = 1 - self.r_vax_ / self.r_pbo_
        else:
            self.psve_est_ = psve_initial

        # Step 6: Variance and bands
        self.influence_fns_ = compute_psve_influence(
            data=self.data,
            cox_vax=self.cox_vax_,
            cox_pbo=self.cox_pbo_,
            bip_model_vax=sl_vax,
            bip_model_pbo=sl_pbo,
            ips_weights=self.ips_weights_,
            r_vax=self.r_vax_,
            r_pbo=self.r_pbo_,
            s_grid=self.s_grid
        )  # returns (n, len(s_grid)) array

        self.sigma_ = np.sqrt(
            np.mean(self.influence_fns_**2, axis=0) / len(self.data.df)
        )

        # Pointwise CIs on logit scale
        logit_est = logit(1 - self.psve_est_)
        margin = 1.96 * self.sigma_ / (self.r_vax_ / self.r_pbo_)
        self.ci_lower_ = 1 - expit(logit_est + margin)
        self.ci_upper_ = 1 - expit(logit_est - margin)

        # Uniform band via Monte Carlo
        self.c_alpha_, self.band_lower_, self.band_upper_ = (
            ConfidenceBands(
                influence_fns=self.influence_fns_,
                psve_est=self.psve_est_,
                sigma=self.sigma_,
                alpha=self.alpha,
                n_mc=self.n_mc_bands,
                seed=self.seed
            ).compute()
        )

        return self
```

#### 5.3.5 BIPDiagnostics

```python
class BIPDiagnostics:
    """
    Diagnostic tests to determine whether BIP is a U proxy or a
    pure treatment predictor. Critical for determining appropriate
    BIP usage (CVE covariate vs. PSVE imputer).

    Parameters
    ----------
    data : TrialData

    Methods
    -------
    placebo_arm_association()
        Fit Cox model in placebo arm: T ~ BIP + X.
        Return coefficient, HR, p-value, 95% CI for BIP.
        Interpretation:
          HR < 1, p < 0.05 → BIP predicts protection in placebo arm
                             → BIP captures U → appropriate as CVE covariate
          HR ≈ 1, p > 0.05 → BIP does not predict placebo arm risk
                             → BIP is treatment predictor → use in PSVE only

    arm_interaction_test()
        Fit Cox model in combined data: T ~ BIP * A + X.
        Test H0: BIP coefficient same in both arms (no interaction).
        Significant interaction supports BIP as treatment predictor.

    bip_vs_s_correlation()
        In vaccine arm phase-two sample: Pearson/Spearman correlation
        of BIP with S. Reports R² (proportion of S variance explained).

    plot_bip_diagnostics()
        Three-panel plot:
          (1) BIP vs S scatter in vaccine arm
          (2) BIP vs T association in each arm (KM curves by BIP quartile)
          (3) Coefficient comparison across arms
    """
```

### 5.4 Canonical Usage

```python
import pandas as pd
from pscve import TrialData, PSVECurve, BIPDiagnostics
from pscve.sensitivity import SensitivityAnalysis

# Load trial data
df = pd.read_csv("trial_data.csv")

# Construct TrialData object
data = TrialData(
    df=df,
    arm_col="arm",
    time_col="time_days",
    event_col="event",
    marker_col="s_postvax",       # post-vax marker, NaN if not phase-2
    phase2_col="phase2",          # 1 if marker measured, 0 otherwise
    bip_col=["bip_score",         # pre-vaccination BIP composite
             "baseline_igg"],     # additional BIP components
    covariate_cols=["age", "sex", "site", "risk_score"],
    t0=365.0,                     # endpoint at 1 year
    tau=57.0                      # marker measured at day 57
)

# Run BIP diagnostics first
diag = BIPDiagnostics(data)
diag.placebo_arm_association()    # Is BIP a U proxy?
diag.arm_interaction_test()       # Does BIP-T relationship differ by arm?
diag.plot_bip_diagnostics()

# Fit PSVE curve
model = PSVECurve(
    data=data,
    s_grid=None,             # auto: 100 quantile-spaced values
    bip_learners='default',  # SuperLearner with standard library
    outcome_spline_df=4,     # natural cubic spline, 4 df (Kenny et al. 2025)
    tmle=True,               # doubly robust targeting
    variance_method='analytic',
    n_mc_bands=10000,
    cv_folds=5,
    alpha=0.05,
    seed=42,
    n_jobs=-1
)
model.fit()
print(model.summary())
model.plot()

# Sensitivity analysis
sa = SensitivityAnalysis(model)

# Layer 1: BIP model ignorance interval
ii = sa.bip_ignorance_interval(
    libraries=['linear_only', 'tree_only', 'default_sl', 'linear_spline']
)

# Layer 2: E-values and conservative bounds
ev = sa.evalue_analysis(
    s_low=model.s_grid[10],   # 10th percentile of marker
    s_high=model.s_grid[90],  # 90th percentile of marker
    rr_ud_values=[1, 2, 3, 4],
    rr_eu_values=[1, 2, 3, 4]
)

# Layer 3: Mixed BIP sensitivity
mb = sa.mixed_bip_sensitivity(alpha_grid=np.linspace(0, 1, 11))
mb.plot()
```

---

## 6. Testing Strategy

### 6.1 Objectives

The testing suite must establish:

1. **Type I error control:** Under the global null (vaccine has no effect on any
   principal stratum), the test of H₀: PSVE($s_1$) = 0 for all $s_1$ rejects at
   rate ≤ α.
2. **Pointwise CI coverage:** For known true PSVE($s_1$) curves, the 95% pointwise
   CIs contain the truth at rate ≈ 95% across all $s_1$ values.
3. **Uniform band coverage:** The 95% uniform band contains the entire true PSVE
   function at rate ≈ 95% across simulation replicates.
4. **Bias:** Estimates are asymptotically unbiased across a range of DGPs and BIP
   quality levels.
5. **Double robustness:** The TMLE estimator maintains coverage when either the
   outcome model or BIP model is misspecified (but not both).

### 6.2 Data Generating Processes (DGPs)

Each DGP is parameterized by the following inputs:

```python
@dataclass
class DGPParameters:
    n_vax: int          # Vaccine arm sample size (e.g., 1000)
    n_pbo: int          # Placebo arm sample size (e.g., 1000)
    t0: float           # Endpoint time
    tau: float          # Marker measurement time
    event_rate_pbo: float  # Marginal placebo arm event rate (e.g., 0.10)

    # Marker distribution
    s0_dist: str        # 'beta', 'truncnorm' -- for S(0) in placebo arm
    s0_params: dict     # Distribution parameters

    # Vaccine effect on marker
    delta_s: float      # E[S(1)] - E[S(0)]: mean boost from vaccination

    # True BIP-S relationship
    bip_r2: float       # R² of BIP in predicting S (BIP precision: 0 to 1)
    bip_u_fraction: float  # Fraction of BIP-T association through U (0=pure
                           # treatment predictor, 1=pure U proxy)

    # True S-T causal relationship (in vaccine arm)
    s_t_form: str       # 'linear', 'cubic', 'sigmoid'
    s_t_beta: float     # Magnitude of S effect on hazard

    # Unmeasured confounding
    u_magnitude: float  # Strength of U on both S and T (0 = no confounding)

    # Two-phase sampling
    phase2_fraction: float  # Fraction of non-cases sampled (default 0.20)
    phase2_all_cases: bool  # True: all cases sampled into phase 2
```

**DGP Simulation Procedure:**

```python
def simulate_trial(params: DGPParameters, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Generate baseline covariates X
    X = rng.multivariate_normal(mean=[0,0,0], cov=np.eye(3), size=n_total)

    # Generate U (unmeasured immune competence)
    U = rng.normal(0, params.u_magnitude, size=n_total)

    # Generate BIP from U, X, and noise
    bip_u_component = params.bip_u_fraction * U
    bip_noise = rng.normal(0, 1 - params.bip_r2, size=n_total)
    BIP = bip_u_component + np.sqrt(params.bip_r2) * X[:,0] + bip_noise

    # Generate S(0) for all participants (observed in placebo arm)
    S0 = generate_s0(params.s0_dist, params.s0_params, U, X, rng)

    # Generate S(1) for all participants (observed in vaccine arm)
    S1 = S0 + params.delta_s + U * 0.3 + rng.normal(0, 0.5, n_total)
    S1 = np.clip(S1, 0, 1)

    # Generate event times
    # Vaccine arm: T(1,s) ~ Cox with S(1) as the causal predictor
    log_hazard_vax = (gamma_S(S1, params.s_t_form, params.s_t_beta)
                      + X @ beta_X + U * params.u_magnitude * 0.2)
    T1 = generate_weibull_event_times(log_hazard_vax, rng)

    # Placebo arm: T(0,s0) ~ Cox with S(0) as predictor (or not, if marker
    # only causally protective when vaccine-induced)
    log_hazard_pbo = X @ beta_X + U * params.u_magnitude * 0.2
    T0 = generate_weibull_event_times(log_hazard_pbo, rng)

    # Assign treatment
    A = rng.binomial(1, 0.5, n_total)

    # Observed outcomes
    T_obs = np.where(A == 1, T1, T0)
    S_obs = np.where(A == 1, S1, S0)

    # Right censoring
    C = rng.exponential(scale=censoring_rate, size=n_total)
    Y_obs = np.minimum(T_obs, C)
    Delta = (T_obs <= C).astype(int)

    # Two-phase sampling in vaccine arm
    Z = generate_two_phase_sample(A, Delta, params.phase2_fraction, rng)

    return pd.DataFrame({
        'arm': A, 'time': Y_obs, 'event': Delta,
        'S': np.where(Z == 1, S_obs, np.nan),
        'phase2': Z, 'BIP': BIP,
        'X1': X[:,0], 'X2': X[:,1], 'X3': X[:,2],
        'S0_true': S0, 'S1_true': S1  # kept for oracle comparisons
    })


def gamma_S(s, form, beta):
    """True log-hazard contribution of marker."""
    if form == 'linear':
        return beta * s
    elif form == 'cubic':
        return beta * s**3
    elif form == 'sigmoid':
        return beta * expit(10 * s - 5)  # S-shaped threshold
```

### 6.3 Test Scenarios

```python
TEST_SCENARIOS = {

    # ---- Type I error scenarios (true VE = 0) ----
    "null_naive": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='point_mass_zero',     # naive population
        delta_s=0.5,                    # vaccine induces response
        bip_r2=0.6,                     # moderate BIP
        bip_u_fraction=0.0,             # pure treatment predictor
        s_t_beta=0.0,                   # NO causal S-T effect (null)
        u_magnitude=0.0                 # no U
    ),

    "null_nonnative": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},  # variable S(0)
        delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.3,
        s_t_beta=0.0, u_magnitude=0.0
    ),

    # ---- Bias and coverage scenarios (true VE > 0) ----
    "linear_st_naive": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='point_mass_zero',
        delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.0,
        s_t_form='linear', s_t_beta=-2.0,
        u_magnitude=0.0
    ),

    "sigmoid_st_nonnative": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.0,
        s_t_form='sigmoid', s_t_beta=-3.0,
        u_magnitude=0.0
    ),

    # ---- BIP quality scenarios ----
    "poor_bip": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.15,      # R² = 0.15 (poor BIP)
        bip_u_fraction=0.0,
        s_t_form='linear', s_t_beta=-2.0, u_magnitude=0.0
    ),

    "strong_bip": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.85,      # R² = 0.85 (strong BIP)
        bip_u_fraction=0.0,
        s_t_form='linear', s_t_beta=-2.0, u_magnitude=0.0
    ),

    # ---- Mixed BIP scenario ----
    "mixed_bip": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.6,
        bip_u_fraction=0.4,            # 40% U proxy, 60% treatment predictor
        s_t_form='linear', s_t_beta=-2.0,
        u_magnitude=0.5
    ),

    # ---- Nonlinear S-T, spline model required ----
    "nonlinear_st_spline_needed": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.0,
        s_t_form='sigmoid', s_t_beta=-4.0,   # strong threshold effect
        u_magnitude=0.0
    ),

    # ---- Small sample ----
    "small_sample": DGPParameters(
        n_vax=300, n_pbo=300, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.0,
        s_t_form='linear', s_t_beta=-2.0, u_magnitude=0.0
    ),

    # ---- Double robustness: outcome model misspecified ----
    "misspecified_outcome": DGPParameters(
        # True S-T form is sigmoid; Cox linear model will be misspecified.
        # TMLE should recover due to correct BIP model.
        s_t_form='sigmoid', bip_r2=0.8, ...
    ),

    # ---- Double robustness: BIP model misspecified ----
    "misspecified_bip": DGPParameters(
        # True BIP-S relationship is nonlinear; linear BIP model misspecified.
        # TMLE should recover due to correct Cox outcome model.
        s_t_form='linear', bip_r2=0.6, bip_nonlinear=True, ...
    ),
}
```

### 6.4 Simulation Evaluation Metrics

For each scenario, run $B = 1000$ simulation replicates:

```python
def evaluate_simulation(scenario_name, B=1000, n_jobs=-1):
    results = Parallel(n_jobs=n_jobs)(
        delayed(run_single_replicate)(scenario_name, seed=b)
        for b in range(B)
    )

    # For each s1 in s_grid, compute:
    metrics = {}
    for s_idx, s1 in enumerate(s_grid):

        true_psve_s1 = compute_true_psve(scenario_name, s1)  # analytic or sim
        psve_ests = [r['psve_est'][s_idx] for r in results]
        ci_lower   = [r['ci_lower'][s_idx] for r in results]
        ci_upper   = [r['ci_upper'][s_idx] for r in results]

        metrics[s1] = {
            'bias': np.mean(psve_ests) - true_psve_s1,
            'variance': np.var(psve_ests),
            'rmse': np.sqrt(np.mean((np.array(psve_ests) - true_psve_s1)**2)),
            # Pointwise CI coverage: fraction of CIs containing truth
            'ci_coverage': np.mean(
                (np.array(ci_lower) <= true_psve_s1) &
                (true_psve_s1 <= np.array(ci_upper))
            ),
            # Target: 0.95 ± 0.014 (Monte Carlo margin for B=1000)
            'ci_coverage_pass': abs(
                np.mean(...) - 0.95
            ) < 0.014,
        }

    # Uniform band coverage: fraction of replicates where
    # entire true PSVE curve lies within band
    true_psve_curve = np.array([compute_true_psve(s) for s in s_grid])
    band_coverage = np.mean([
        np.all(
            (r['band_lower'] <= true_psve_curve) &
            (true_psve_curve <= r['band_upper'])
        )
        for r in results
    ])
    metrics['uniform_band_coverage'] = band_coverage

    # Type I error: for null scenarios only
    if 'null' in scenario_name:
        # Test H0: PSVE(s1) = 0 at each s1 using pointwise CIs
        type1_error_pointwise = {
            s1: np.mean([
                not (r['ci_lower'][s_idx] <= 0 <= r['ci_upper'][s_idx])
                for r in results
            ])
            for s_idx, s1 in enumerate(s_grid)
        }
        # Supremum test: reject if any CI excludes 0
        type1_error_sup = np.mean([
            any(
                not (r['ci_lower'][s_idx] <= 0 <= r['ci_upper'][s_idx])
                for s_idx in range(len(s_grid))
            )
            for r in results
        ])
        metrics['type1_error_pointwise'] = type1_error_pointwise
        metrics['type1_error_supremum'] = type1_error_sup

    return metrics
```

### 6.5 Acceptance Criteria

| Metric | Target | Tolerance |
|---|---|---|
| Pointwise CI coverage | 0.95 | ± 0.014 (for $B=1000$ replicates) |
| Uniform band coverage | 0.95 | ± 0.014 |
| Type I error (pointwise) | ≤ 0.05 | at every $s_1 \in \mathcal{S}$ |
| Type I error (supremum) | ≤ 0.10 | Bonferroni-adjusted for grid size |
| Bias (large sample, $n=2000$) | < 0.01 | in PSVE units |
| DR property: coverage under outcome misspecification | ≥ 0.90 | with correct BIP model |
| DR property: coverage under BIP misspecification | ≥ 0.90 | with correct outcome model |

### 6.6 Comparison Benchmarks

For scenarios where the estimand is also addressable by existing packages, compare:

- **`vaccine` package (R):** For naive population scenarios, CVE estimates should
  align with PSCVE PSVE estimates (they address different estimands but should both
  detect true CoPs and both control type I error).
- **Analytic vs. bootstrap variance:** In scenarios with sufficient events ($n > 200$
  events), the analytic and bootstrap SEs should agree within 5%.
- **Basic Cox vs. spline Cox:** For sigmoid DGP, spline models should have meaningfully
  lower bias and higher coverage than linear Cox; for linear DGP, both should achieve
  nominal coverage.
- **With vs. without TMLE:** Under model misspecification, TMLE should maintain
  coverage; without TMLE, coverage should degrade as expected.

---

## 7. Key References

- **Gilbert PB, Fong Y, Kenny A, Carone M** (2022). A controlled effects approach to
  assessing immune correlates of protection. *Biostatistics* 24(4): 850–865.

- **Gilbert PB, Fong Y, Hejazi NS, Kenny A, Huang Y, Carone M, Benkeser D, Follmann D**
  (2024). Four statistical frameworks for assessing an immune correlate of protection
  (surrogate endpoint) from a randomized, controlled, vaccine efficacy trial.
  *Vaccine* 42: 2181–2190.

- **Kenny A, van der Laan L, Gilbert P, Carone M** (2025). Inference on controlled
  effects for assessing immune correlates of protection based on a Cox model.
  *Statistics in Medicine* 44: e70347.

- **Follmann D** (2006). Augmented designs to assess immune response in vaccine trials.
  *Biometrics* 62: 1161–1169.

- **Gilbert PB, Hudgens MG** (2008). Evaluating candidate principal surrogate
  endpoints. *Biometrics* 64: 1146–1154.

- **Hejazi NS, van der Laan MJ, Janes HE, Gilbert PB, Benkeser DC** (2021). Efficient
  nonparametric inference on the effects of stochastic interventions under two-phase
  sampling, with applications to vaccine efficacy trials. *Biometrics* 77: 1241–1253.

- **Westling T, Luedtke A, Gilbert P, Carone M** (2024). Inference for
  treatment-specific survival curves using machine learning. *JASA* 119: 1541–1553.

- **Benkeser D, Gilbert PB, Carone M** (2019). Estimating and testing vaccine sieve
  effects using machine learning. *JASA* 114: 1038–1049.

- **van der Laan MJ, Polley EC, Hubbard AE** (2007). Super learner. *Statistical
  Applications in Genetics and Molecular Biology* 6(1).

---

*Document prepared as design specification for automated implementation by coding agents.
All statistical derivations should be verified against the cited primary literature
before implementation. The BIP influence function component (Section 3.4,
$\varphi_{\text{BIP}}$) requires original theoretical development not yet available
in the literature and should be flagged for expert statistical review prior to
production use.*

---

## 8. Addendum: Simple Estimation Mode and Bootstrap Variance

### 8.1 Motivation

The full estimation pipeline in Sections 3–5 — SuperLearner BIP imputation,
natural cubic spline Cox models, TMLE targeting, and influence-function-based variance
— is designed for asymptotic efficiency and valid inference in moderate-to-large samples.
In practice, **vaccine CoP studies are frequently sample-limited**: the phase-2
biomarker subsample in the vaccine arm may contain only 200–500 participants and
30–80 endpoint events, and the placebo arm available for BIP model training may be
similarly small.

In this regime:
- SuperLearner cross-validation is noisy; individual learner variance dominates ensemble
  gain, and meta-weights become unstable
- Natural cubic splines with 4+ df impose a bias-variance tradeoff that favors variance
  in small samples; Kenny et al. (2025, Figure 5) show SE is underestimated at $n=100$
  and $n=200$ even for the basic Cox model
- TMLE targeting relies on a well-estimated clever covariate; with few events the
  targeting step can destabilize the initial estimate rather than correct it
- The analytic influence function for $\varphi_{\text{BIP}}$ — the component capturing
  BIP imputation uncertainty — has not yet been derived; the bootstrap is therefore not
  just simpler but currently *more complete*

The package should therefore offer two estimation modes:

| | `estimation_mode='simple'` | `estimation_mode='full'` |
|---|---|---|
| BIP imputation | Linear/ridge regression | SuperLearner ensemble |
| Cox outcome model | Linear marker term | Natural cubic spline ($K$ df) |
| TMLE targeting | No | Yes (optional) |
| Variance method | Bootstrap (default) | Analytic IF or bootstrap |
| Cross-fitting | No (optional) | Yes ($K$-fold) |
| Recommended for | $<$100–150 events | $\geq$200 events |
| Uniform bands | Bootstrap-based | Monte Carlo (IF covariance) |

Both modes produce the same target estimand PSVE($s_1$) and support the same
sensitivity analysis layers. The simple mode is a valid estimator with higher variance
and potentially higher bias (if true BIP–S relationship is nonlinear or true S–T
relationship is nonlinear); it is not a different or inferior estimand — it is a
different, more stable estimator of the same quantity.

---

### 8.2 Simple Mode: Parametric Components

#### 8.2.1 LinearBIPModel

```python
class LinearBIPModel:
    """
    Parametric BIP imputation model: linear (or ridge) regression
    of post-vaccination marker on BIP and baseline covariates.

    Replaces SuperLearner in simple estimation mode.
    Substantially more stable for small sample sizes.

    Parameters
    ----------
    method : str
        'ols'   -- ordinary least squares (default for n >= 200)
        'ridge' -- L2-regularized regression (default for n < 200)
        'lasso' -- L1-regularized (for covariate selection when
                   many potential confounders in X)
    alpha : float
        Regularization strength for ridge/lasso (default: selected
        via leave-one-out CV from [0.01, 0.1, 1.0, 10.0]).
    log_transform_marker : bool
        Whether to log-transform marker before regression (default True;
        appropriate for antibody titers and BAMA readouts that are
        approximately log-normal).
    cross_fit : bool
        Whether to generate honest OOF predictions via K-fold CV
        (default False in simple mode; True in full mode).
        Set True if using LinearBIPModel within TMLE targeting.

    Methods
    -------
    fit(X_train, y_train, weights=None)
        Fit regression model. X_train includes BIP columns and
        covariate columns. y_train is observed S.
    predict(X_pred)
        Generate predicted S values for new participants.
    get_influence_component(X, y)
        Return linear IF component for ridge regression
        (closed-form; used if analytic variance requested).

    Notes
    -----
    Key diagnostic: after fitting in the vaccine arm, compute and
    report R² as an estimate of BIP precision (fraction of S variance
    explained). This quantifies how much counterfactual imputation
    uncertainty will propagate into PSVE estimates. Low R² (< 0.2)
    signals poor BIP and wide ignorance intervals.
    """
```

#### 8.2.2 BasicCoxModel (marker as linear term)

```python
class BasicCoxModel(IPWCoxModel):
    """
    Convenience subclass: Cox model with biomarker entered as a
    single linear term. Equivalent to IPWCoxModel with
    marker_transform='linear'.

    This is the estimator used in Gilbert et al. (2022) and as the
    baseline comparator in Kenny et al. (2025). Valid when the true
    S-T log-hazard relationship is approximately linear; biased
    (and potentially severely so) for S-shaped threshold effects.

    The BasicCoxModel is appropriate when:
    - Sample size / event count is small
    - Prior biological knowledge supports a monotone, approximately
      linear dose-response
    - Interpretability of a single hazard ratio coefficient is desired

    Use IPWCoxModel with marker_transform='ns' (spline) when:
    - Sufficient events exist (>= ~80-100 in the relevant arm)
    - No strong prior on the shape of the S-T relationship
    - Pilot analyses suggest nonlinearity (e.g., threshold protection)
    """
    def __init__(self, **kwargs):
        kwargs['marker_transform'] = 'linear'
        kwargs['spline_df'] = None
        super().__init__(**kwargs)
```

---

### 8.3 Bootstrap Variance Estimation

#### 8.3.1 Stratified Bootstrap: Design

The stratified bootstrap must respect the **two-phase sampling design** and
**arm structure** of the trial. Standard non-stratified bootstrap on the full dataset
would misrepresent the sampling distribution by incorrectly mixing phase-2 selected
and non-selected participants.

**Stratification scheme** (following Kenny et al. 2025, Section 4.1 simulation
bootstrap description):

```
Strata definition:
  Vaccine arm × Event (Δ=1) × Phase-2 sampled (Z=1)  → stratum V-case
  Vaccine arm × No event (Δ=0) × Phase-2 sampled (Z=1) → stratum V-subcohort
  Vaccine arm × No event (Δ=0) × Not phase-2 (Z=0)   → stratum V-phase1-only
  Placebo arm (all participants)                        → stratum P

Within each stratum: resample with replacement to the same stratum size.
```

This preserves the phase-2 sampling fraction empirically within each replicate,
which is important because the IPS weights are re-estimated within each replicate
from the resampled stratum counts (not fixed at the original weights). Refitting IPS
weights within each replicate is essential for valid bootstrap inference.

**Critical requirement — refit everything within each bootstrap replicate:**

```
Within each bootstrap replicate b:
  1. Resample data within strata → bootstrap dataset b
  2. Re-estimate IPS weights from bootstrap strata fractions
  3. Refit BIP model (LinearBIPModel or SuperLearner) in bootstrap data
  4. Re-impute S(1) for placebo arm, S(0) for vaccine arm
  5. Refit Cox outcome models for both arms
  6. Run G-computation → PSVE^(b)(s1) for all s1 in s_grid

DO NOT reuse BIP predictions from the original dataset in bootstrap replicates.
Doing so would underestimate variance by failing to capture imputation uncertainty —
a common but incorrect shortcut.
```

#### 8.3.2 StratifiedBootstrap Class

```python
class StratifiedBootstrap:
    """
    Stratified bootstrap for PSVE curve standard error estimation.
    Refits all models (BIP, Cox, G-computation) within each replicate.
    Automatically propagates all sources of uncertainty including
    BIP imputation — covering the gap left by the unresolved phi_BIP
    influence function derivation.

    Parameters
    ----------
    B : int
        Number of bootstrap replicates (default 500).
        Minimum recommended: 200 for SE; 1000 for CI accuracy.
        For uniform band construction: >= 2000.
    ci_method : str
        'percentile'  -- straightforward, may be slightly liberal
        'bca'         -- bias-corrected and accelerated (default;
                         better coverage for skewed distributions,
                         recommended for PSVE which is bounded [0,1])
        'basic'       -- symmetric reflection interval
    alpha : float
        CI level (default 0.05 for 95% CI).
    n_jobs : int
        Parallel replicates via joblib (default -1 = all cores).
        Each replicate is independent; embarrassingly parallel.
    seed : int
        Base random seed; replicate b uses seed + b for reproducibility.
    fail_on_error : bool
        If True, raise exception if any replicate fails (e.g., due to
        numerical issues with small bootstrap samples). If False (default),
        log warning and skip failed replicates; report fraction successful.
    min_events_per_replicate : int
        Minimum number of events required in a bootstrap replicate for
        it to be used (default 10). Replicates with fewer events are
        discarded — Cox model is unreliable with very few events.

    Methods
    -------
    fit(psve_fitter, data)
        Run B bootstrap replicates of psve_fitter.fit() on resampled data.
        psve_fitter must be a PSVECurve instance.
        Stores self.boot_estimates_ : (B, len(s_grid)) array.

    se(s_grid)
        Standard deviation of boot_estimates_ across B replicates.
        Returns array of length len(s_grid).

    ci(s_grid, method=None)
        Confidence intervals using ci_method.
        Returns (lower, upper) arrays of length len(s_grid).

    uniform_band(s_grid, alpha=None)
        Uniform confidence band using bootstrap supremum distribution.
        Critical value: quantile of max_s |PSVE^(b)(s) - PSVE_hat(s)|
        across replicates. Returns (band_lower, band_upper).
        This is a valid (if potentially conservative) uniform band.

    plot_bootstrap_distribution(s1_value)
        Histogram of PSVE^(b)(s1_value) across replicates.
        Useful for diagnosing bootstrap instability at specific s1 values.

    Attributes
    ----------
    boot_estimates_ : ndarray (B_successful, len(s_grid))
    n_successful_    : int -- number of replicates that completed
    n_failed_        : int -- number discarded due to errors or few events
    """

    def _run_single_replicate(self, b, psve_fitter, data):
        """Run one bootstrap replicate."""
        rng = np.random.default_rng(self.seed + b)

        # Stratified resampling
        boot_data = self._stratified_resample(data, rng)

        # Check minimum events
        n_events_vax = boot_data[
            (boot_data[data.arm_col]==1) &
            (boot_data[data.event_col]==1)
        ].shape[0]
        if n_events_vax < self.min_events_per_replicate:
            return None  # Discard replicate

        # Clone fitter and refit on bootstrap data
        boot_fitter = clone_psve_fitter(psve_fitter)
        try:
            boot_data_obj = TrialData.from_dataframe(
                boot_data, **psve_fitter.data.schema
            )
            boot_fitter.data = boot_data_obj
            boot_fitter.fit()
            return boot_fitter.psve_est_
        except (ConvergenceError, SingularMatrixError) as e:
            if self.fail_on_error:
                raise
            return None

    def _stratified_resample(self, data, rng):
        """Resample within two-phase sampling strata."""
        strata_dfs = []
        df = data.df

        # Define strata
        vax = df[df[data.arm_col] == 1]
        pbo = df[df[data.arm_col] == 0]

        strata = {
            'vax_case':     vax[(vax[data.event_col]==1) &
                                (vax[data.phase2_col]==1)],
            'vax_sub':      vax[(vax[data.event_col]==0) &
                                (vax[data.phase2_col]==1)],
            'vax_ph1only':  vax[(vax[data.event_col]==0) &
                                (vax[data.phase2_col]==0)],
            'placebo':      pbo
        }

        for name, stratum_df in strata.items():
            n = len(stratum_df)
            if n == 0:
                continue
            idx = rng.choice(stratum_df.index, size=n, replace=True)
            strata_dfs.append(stratum_df.loc[idx].reset_index(drop=True))

        return pd.concat(strata_dfs, ignore_index=True)
```

---

### 8.4 Updated PSVECurve Interface

The main estimator class is updated to expose `estimation_mode` and
`variance_method` as top-level parameters:

```python
class PSVECurve:
    """
    [Updated interface — adds estimation_mode and variance_method]

    Parameters
    ----------
    estimation_mode : str
        'simple'  -- LinearBIPModel + BasicCoxModel (linear marker term)
                     + no TMLE + bootstrap SE by default.
                     Recommended for < 100-150 vaccine arm events.
        'full'    -- SuperLearner BIP + spline Cox + TMLE (optional)
                     + analytic SE (or bootstrap).
                     Recommended for >= 200 vaccine arm events.

    variance_method : str
        'bootstrap'  -- Stratified bootstrap (default for 'simple' mode;
                        also valid for 'full' mode and currently more
                        complete because phi_BIP is not yet derived).
        'analytic'   -- Influence-function-based SE (default for 'full'
                        mode; faster and better for uniform bands, but
                        note phi_BIP component not yet fully derived —
                        treated as zero in current implementation, which
                        may underestimate SE when BIP R² is high).
        'both'       -- Compute both; useful for validation and for
                        diagnosing BIP uncertainty contribution.

    # Simple mode specific parameters
    bip_regression_method : str
        'ols', 'ridge', 'lasso'. Only used when estimation_mode='simple'.
        Default: 'ridge' when n_phase2 < 200, else 'ols'.
    bip_regularization_alpha : float or 'auto'
        Regularization strength. 'auto' selects via LOO-CV.

    # Full mode specific parameters (unchanged from Section 5.3.4)
    bip_learners : list
    outcome_spline_df : int
    tmle : bool
    cv_folds : int

    # Bootstrap parameters (used when variance_method includes 'bootstrap')
    n_bootstrap : int
        Number of bootstrap replicates (default 500).
        Use >= 1000 for publication-quality CIs; >= 2000 for uniform bands.
    bootstrap_ci_method : str
        'bca' (default), 'percentile', or 'basic'.

    # Analytic parameters (used when variance_method includes 'analytic')
    n_mc_bands : int
        Monte Carlo samples for uniform band critical value (default 10000).
    warn_phi_bip : bool
        If True (default), emit warning when using analytic variance
        that phi_BIP is not yet implemented, so SE may be underestimated
        when BIP explains substantial variation in S.
    """
```

#### 8.4.1 Canonical Usage: Simple Mode

```python
# Small CoP study: ~300 vaccine arm, ~50 events
model_simple = PSVECurve(
    data=data,
    estimation_mode='simple',       # LinearBIPModel + BasicCoxModel
    variance_method='bootstrap',    # Refit-everything bootstrap
    bip_regression_method='ridge',  # Stable with small n
    bip_regularization_alpha='auto',
    n_bootstrap=1000,               # More replicates for stable CIs
    bootstrap_ci_method='bca',      # Better coverage for bounded estimands
    s_grid=None,                    # Auto: 50 quantile-spaced values
                                    # (reduced from 100 for small samples)
    alpha=0.05,
    seed=42,
    n_jobs=-1
)
model_simple.fit()
model_simple.summary()
model_simple.plot()

# Check BIP quality
print(f"BIP R² in vaccine arm: {model_simple.bip_r2_vax_:.3f}")
print(f"BIP R² in placebo arm: {model_simple.bip_r2_pbo_:.3f}")
# Low R² (< 0.2): wide ignorance intervals expected; interpret PSVE curve
# estimates with caution and emphasize sensitivity analysis
```

#### 8.4.2 Canonical Usage: Full Mode with Bootstrap (current recommendation)

Until the $\varphi_{\text{BIP}}$ influence function component is derived and
implemented, the safest approach for production analyses — even in large samples —
is the full mode with bootstrap variance:

```python
# Large CoP study: ~1000 vaccine arm, ~150 events
model_full_boot = PSVECurve(
    data=data,
    estimation_mode='full',
    variance_method='bootstrap',    # More complete than analytic currently
    bip_learners='default',
    outcome_spline_df=4,
    tmle=True,
    cv_folds=5,
    n_bootstrap=500,
    bootstrap_ci_method='bca',
    alpha=0.05,
    seed=42,
    n_jobs=-1
)
model_full_boot.fit()
```

#### 8.4.3 Canonical Usage: Both Variance Methods (validation)

```python
# Run both to quantify BIP imputation contribution to total SE
model_both = PSVECurve(
    data=data,
    estimation_mode='full',
    variance_method='both',         # Compute analytic and bootstrap
    ...
)
model_both.fit()

# Diagnose BIP uncertainty contribution
bip_se_contribution = model_both.se_bootstrap_ - model_both.se_analytic_
# Large positive values at particular s1 → BIP model uncertainty
# dominates at those marker levels → expand ignorance interval
```

---

### 8.5 Sample Size Guidance

```python
def recommend_estimation_mode(data: TrialData) -> dict:
    """
    Auto-recommend estimation mode and variance method based on
    sample characteristics. Called automatically when
    estimation_mode='auto' (default).
    """
    n_vax_phase2 = data.phase2_sample.shape[0]
    n_events_vax = data.vaccine_arm[data.event_col].sum()
    n_events_pbo = data.placebo_arm[data.event_col].sum()

    recommendation = {}

    # Estimation mode
    if n_events_vax < 50:
        recommendation['estimation_mode'] = 'simple'
        recommendation['reason_mode'] = (
            f"Only {n_events_vax} vaccine arm events: SuperLearner and splines "
            f"are unreliable; linear BIP and basic Cox recommended."
        )
    elif n_events_vax < 150:
        recommendation['estimation_mode'] = 'simple'
        recommendation['warn'] = (
            f"{n_events_vax} vaccine arm events: consider simple mode; "
            f"run full mode as sensitivity analysis if feasible."
        )
    else:
        recommendation['estimation_mode'] = 'full'

    # Variance method
    recommendation['variance_method'] = 'bootstrap'
    if n_events_vax >= 200:
        recommendation['variance_method_alt'] = (
            "analytic IF available as faster alternative once phi_BIP derived"
        )

    # BIP regression method (for simple mode)
    if n_vax_phase2 < 150:
        recommendation['bip_method'] = 'ridge'
    else:
        recommendation['bip_method'] = 'ols'

    # Bootstrap replicates
    if n_events_vax < 50:
        recommendation['n_bootstrap'] = 1000  # More needed for stability
    else:
        recommendation['n_bootstrap'] = 500

    # Spline df (for full mode)
    # Rule of thumb: ~10-15 events per df for reliable spline estimation
    recommended_df = min(8, max(2, n_events_vax // 15))
    recommendation['outcome_spline_df'] = recommended_df

    return recommendation
```

**Summary table:**

| Vaccine arm events | BIP model | Cox model | Variance | Notes |
|---|---|---|---|---|
| < 30 | Ridge regression | Linear (β_S × s) | Bootstrap (B=1000) | PSVE curve has very wide CIs; focus on sensitivity analysis |
| 30–80 | Ridge regression | Linear | Bootstrap (B=1000) | Simple mode; consider basic CoR analysis as primary |
| 80–150 | OLS or ridge | Linear or 4 df spline | Bootstrap (B=500) | Simple mode preferred; full mode as sensitivity check |
| 150–300 | SuperLearner | 4 df spline | Bootstrap (B=500) | Full mode; bootstrap until φ_BIP derived |
| > 300 | SuperLearner | 4–8 df spline | Bootstrap or analytic | Full mode; compare both variance methods |

---

### 8.6 Updated Testing: Simple Mode and Bootstrap Coverage

Add the following test scenarios and metrics to the simulation suite in Section 6.

#### 8.6.1 New Test Scenarios

```python
SIMPLE_MODE_SCENARIOS = {

    # Primary: does simple mode control type I error?
    "null_small_simple": DGPParameters(
        n_vax=300, n_pbo=300, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.5, bip_u_fraction=0.3,
        s_t_beta=0.0,       # NULL: no S-T effect
        u_magnitude=0.3
    ),

    # Coverage: linear true S-T relationship (model correct)
    "linear_small_simple": DGPParameters(
        n_vax=300, n_pbo=300, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.5, bip_u_fraction=0.0,
        s_t_form='linear', s_t_beta=-2.0, u_magnitude=0.0
    ),

    # Coverage: nonlinear true S-T (simple model misspecified)
    # Expect: bias but bootstrap may still achieve nominal coverage
    # (bootstrap CIs will be wider to compensate for instability)
    "sigmoid_small_simple": DGPParameters(
        n_vax=300, n_pbo=300, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.5, bip_u_fraction=0.0,
        s_t_form='sigmoid', s_t_beta=-3.0, u_magnitude=0.0
    ),

    # BIP bootstrap: does refitting BIP within replicates matter?
    # Compare: (a) refit BIP each replicate vs. (b) fix BIP predictions
    "bip_refit_comparison": DGPParameters(
        n_vax=500, n_pbo=500, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.7, bip_u_fraction=0.0,
        s_t_form='linear', s_t_beta=-2.0, u_magnitude=0.0
    ),

    # Bootstrap vs analytic comparison (large enough sample for both)
    "boot_vs_analytic": DGPParameters(
        n_vax=1000, n_pbo=1000, event_rate_pbo=0.10,
        s0_dist='beta', s0_params={'a': 2, 'b': 5},
        delta_s=0.5, bip_r2=0.6, bip_u_fraction=0.0,
        s_t_form='linear', s_t_beta=-2.0, u_magnitude=0.0
    ),
}
```

#### 8.6.2 Bootstrap-Specific Evaluation Metrics

```python
def evaluate_bootstrap_simulation(scenario_name, B_sim=500, B_boot=500,
                                   n_jobs=-1):
    """
    B_sim: number of simulation replicates
    B_boot: number of bootstrap replicates within each simulation replicate
    """

    results_refit    = []   # Bootstrap WITH BIP refitting (correct)
    results_no_refit = []   # Bootstrap WITHOUT BIP refitting (incorrect shortcut)

    for b_sim in range(B_sim):
        data = simulate_trial(scenario_name, seed=b_sim)

        # Correct bootstrap (refit everything)
        model_refit = PSVECurve(
            data=data, estimation_mode='simple',
            variance_method='bootstrap',
            n_bootstrap=B_boot, bip_refit_each_replicate=True  # default
        )
        model_refit.fit()

        # Incorrect bootstrap (fix BIP predictions across replicates)
        model_no_refit = PSVECurve(
            data=data, estimation_mode='simple',
            variance_method='bootstrap',
            n_bootstrap=B_boot, bip_refit_each_replicate=False  # incorrect
        )
        model_no_refit.fit()

        results_refit.append({
            'psve_est': model_refit.psve_est_,
            'se': model_refit.se_bootstrap_,
            'ci_lower': model_refit.ci_lower_,
            'ci_upper': model_refit.ci_upper_
        })
        results_no_refit.append({...})

    true_psve = compute_true_psve(scenario_name, s_grid)
    metrics = {}

    for s_idx, s1 in enumerate(s_grid):
        # Coverage comparison
        coverage_refit = np.mean([
            r['ci_lower'][s_idx] <= true_psve[s_idx] <= r['ci_upper'][s_idx]
            for r in results_refit
        ])
        coverage_no_refit = np.mean([...])

        # SE comparison (refit should give larger SE = more honest)
        mean_se_refit = np.mean([r['se'][s_idx] for r in results_refit])
        mean_se_no_refit = np.mean([r['se'][s_idx] for r in results_no_refit])

        metrics[s1] = {
            'coverage_refit':    coverage_refit,    # target: 0.95
            'coverage_no_refit': coverage_no_refit, # expect: < 0.95
            'se_inflation_from_bip_refit': mean_se_refit / mean_se_no_refit,
            # Values > 1 quantify BIP uncertainty contribution
        }

    return metrics
```

#### 8.6.3 Acceptance Criteria: Simple Mode and Bootstrap

| Scenario | Mode | Metric | Target | Tolerance |
|---|---|---|---|---|
| Null, small sample | Simple + Bootstrap | Type I error | ≤ 0.05 | at every $s_1$ |
| Linear S-T, small sample | Simple + Bootstrap | Pointwise CI coverage | 0.95 | ± 0.02 |
| Sigmoid S-T, small sample | Simple + Bootstrap | Pointwise CI coverage | ≥ 0.85 | (bias acceptable; CI wide) |
| BIP refit comparison | Simple + Bootstrap | SE with refit / SE without | > 1.0 | when BIP R² > 0.4 |
| Bootstrap vs. analytic | Full, large sample | |SE_boot - SE_analytic| / SE_boot | < 0.10 | (comparable) |
| Bootstrap uniform band | Simple + Bootstrap | Uniform band coverage | 0.95 | ± 0.02 |
| Failed replicates | Simple + Bootstrap | Fraction replicates discarded | < 0.05 | for n_events ≥ 30 |

The key empirical check for the BIP refit requirement: in the `bip_refit_comparison`
scenario, the SE inflation ratio $\hat{\sigma}_{\text{refit}} / \hat{\sigma}_{\text{no-refit}}$
should be measurably greater than 1.0 when BIP explains substantial marker variance
(R² > 0.4), confirming that fixing BIP predictions underestimates variance and that
refitting is necessary for honest coverage.

---

### 8.7 Flag for Coding Agents: Estimation Mode Auto-Detection

When `estimation_mode='auto'` (the default), `PSVECurve.fit()` should:

1. Call `recommend_estimation_mode(data)` to determine mode
2. Emit an informative message to the user (not a warning) indicating which mode
   was selected and why:
   ```
   [pscve] Auto-selected estimation_mode='simple', variance_method='bootstrap'
   Reason: 67 events in vaccine arm phase-2 sample (threshold: 150).
   BIP regression: ridge (n_phase2=312 < 400).
   Bootstrap: B=1000 replicates.
   To override: PSVECurve(..., estimation_mode='full').
   ```
3. Proceed with the recommended configuration
4. After fitting, emit a BIP quality warning if R² < 0.2:
   ```
   [pscve] WARNING: BIP explains only 11% of S variance in vaccine arm (R²=0.11).
   Counterfactual imputation is imprecise. PSVE curve estimates will have wide
   ignorance intervals. Consider expanding BIP with additional baseline predictors.
   ```


---

## 9. Phased Development Plan

### 9.1 Philosophy

The package should be built in stages following the principle: **make it work, then
make it right, then make it fast and flexible.** Each stage produces a usable, tested
artifact — not a scaffold waiting for future pieces. A coding agent completing Stage 1
should be able to hand a researcher a package that runs on real data and produces
defensible results. Complexity is added only after the simpler foundation is confirmed
correct by simulation.

The full architecture in Sections 3–8 describes the target state. This section
identifies what belongs to each stage and, critically, what is **explicitly deferred**.
Deferred features should be stubbed with `NotImplementedError` and a message pointing
to the relevant stage, so the codebase does not need to be restructured later — only
filled in.

---

### 9.2 Stage Definitions

---

#### Stage 1 — Minimum Viable Package (MVP)

**Goal:** A working PSVE curve estimator with simple parametric models and
bootstrap confidence intervals that a researcher can apply to a real dataset today.

**What is implemented:**

```
pscve/
  data/
    trial_data.py         ← TrialData dataclass with validation
    two_phase.py          ← Empirical stratified IPS weights only
                             (π_hat = stratum event fraction)

  imputation/
    bip_model.py          ← LinearBIPModel: OLS and Ridge only
                             No cross-fitting; fit on full arm data

  estimation/
    cox_ipw.py            ← IPWCoxModel with marker_transform='linear' only
                             (BasicCoxModel is the only available mode)
    breslow.py            ← IPS-weighted Breslow estimator
    gcalc.py              ← GComputation: marginalize over arm covariates

  inference/
    bootstrap.py          ← StratifiedBootstrap with percentile CIs only
                             BIP model refit in every replicate
                             Parallelized via joblib

  curves/
    psve.py               ← PSVECurve with estimation_mode='simple' only
                             variance_method='bootstrap' only
                             Auto s_grid from vaccine arm marker quantiles

  viz/
    curves.py             ← plot_psve_curve: point estimate + CI ribbon
                             + marker density histogram (rug or KDE)
    diagnostics.py        ← plot_bip_placebo_arm: BIP-T Cox test in
                             placebo arm (the diagnostic from Section 2.3)
```

**Explicitly deferred to later stages (stub with NotImplementedError):**

```python
# In PSVECurve.__init__:
if estimation_mode == 'full':
    raise NotImplementedError(
        "estimation_mode='full' (SuperLearner + splines + TMLE) "
        "is implemented in Stage 4. Use estimation_mode='simple'."
    )
if variance_method == 'analytic':
    raise NotImplementedError(
        "Analytic influence-function variance is implemented in Stage 5."
    )

# In StratifiedBootstrap:
if ci_method == 'bca':
    raise NotImplementedError(
        "BCa intervals are implemented in Stage 2. Use ci_method='percentile'."
    )

# In PSVECurve.sensitivity_analysis():
raise NotImplementedError(
    "Sensitivity analysis is implemented in Stage 2."
)
```

**External dependencies (Stage 1 only):**

```toml
[dependencies]
numpy = ">=1.24"
scipy = ">=1.10"
pandas = ">=2.0"
lifelines = ">=0.27"   # Cox model, Breslow estimator
scikit-learn = ">=1.3" # Ridge, Lasso for LinearBIPModel
joblib = ">=1.3"       # Parallel bootstrap
matplotlib = ">=3.7"   # Plotting
```

**Definition of done — Stage 1 simulation tests must pass:**

All tests use `estimation_mode='simple'`, `variance_method='bootstrap'`,
`ci_method='percentile'`, $B_{\text{sim}} = 500$ replicates,
$B_{\text{boot}} = 500$ replicates.

| Test | Scenario | Metric | Required Result |
|---|---|---|---|
| S1-T1 | `null_naive` | Type I error at each $s_1$ | ≤ 0.05 + 0.014 |
| S1-T2 | `null_nonnative` | Type I error at each $s_1$ | ≤ 0.05 + 0.014 |
| S1-T3 | `linear_small_simple` | Pointwise CI coverage | ≥ 0.90 |
| S1-T4 | `linear_small_simple` | Bias at $n=2000$ | < 0.03 PSVE units |
| S1-T5 | `bip_refit_comparison` | SE ratio (refit / no-refit) | > 1.0 when R² > 0.4 |
| S1-T6 | Any non-null | Estimates decrease from low to high S | Monotone trend expected |
| S1-T7 | `null_naive` | Package runs without error | 100% completion |

> **Test S1-T5 is the most important.** It confirms the bootstrap correctly propagates
> BIP imputation uncertainty. If SE ratio ≈ 1.0 regardless of BIP R², the BIP is not
> being refit within replicates — this is a bug, not a design choice.

---

#### Stage 2 — Robustness, Diagnostics, and Sensitivity Analysis

**Goal:** Make the simple-mode estimates more reliable (better CIs, uniform bands)
and give researchers the tools to assess and communicate uncertainty from BIP
imputation and residual confounding.

**What is added:**

```
  inference/
    bootstrap.py          ← Add BCa CI method (requires influence values
                             from fitted Cox model; use phi_cox from
                             Kenny et al. 2025 Lemma 1 as the acceleration
                             values; this is an approximation but valid)
    bands.py              ← Uniform bootstrap bands via supremum distribution
                             (max_s |PSVE^(b)(s) - PSVE_hat(s)|)

  sensitivity/
    evalue.py             ← EValue: E-values and conservative bounds
                             (Gilbert et al. 2022 Section 4, Eq. 4.7-4.10)
    bip_ignorance.py      ← BIPIgnorance: vary LinearBIPModel specification
                             (OLS vs. Ridge vs. Lasso; with/without log
                             transform) and report ignorance interval

  imputation/
    bip_model.py          ← Add Lasso option to LinearBIPModel
                             Add log_transform_marker parameter
                             Add bip_r2_ diagnostic attribute

  curves/
    psve.py               ← Add auto mode-detection logic
                             Add BIP quality warning (R² < 0.2)
                             Add summary() method with formatted table

  viz/
    sensitivity.py        ← plot_evalue, plot_ignorance_interval
    diagnostics.py        ← Expand: add BIP R² display, arm comparison plot
```

**Deferred:** SuperLearner, splines, TMLE, analytic IF variance, mixed-BIP sensitivity.

**Dependencies added at Stage 2:** None (all within existing dependencies).

**Stage 2 simulation tests must pass (in addition to all Stage 1 tests):**

| Test | Scenario | Metric | Required Result |
|---|---|---|---|
| S2-T1 | `linear_small_simple` | BCa CI coverage | ≥ 0.92 (better than percentile) |
| S2-T2 | `linear_small_simple` | Uniform band coverage | ≥ 0.92 |
| S2-T3 | `null_nonnative` | E-value when PSVE ≡ 0 | E-value ≈ 1.0 (no evidence for CoP) |
| S2-T4 | `poor_bip` (R²=0.15) | Ignorance interval width | Wider than `strong_bip` (R²=0.85) |
| S2-T5 | Any | Auto mode messages emitted | Messages present in output |

---

#### Stage 3 — Flexible Outcome Modeling (Splines)

**Goal:** Add spline-based Cox models for the S-T relationship, enabling detection
of nonlinear (threshold, S-shaped) VE curves. This directly implements the key
methodological contribution of Kenny et al. (2025).

**What is added:**

```
  data/
    transforms.py         ← NaturalCubicSplineBasis: construct ns() basis
                             Knot placement: equally spaced quantiles of
                             observed S; boundary at 5th/95th percentiles
                             (Kenny et al. 2025 Section 4.1)

  estimation/
    cox_ipw.py            ← Add marker_transform='ns' to IPWCoxModel
                             Add spline_df parameter (default 4)
                             Validate: warn if n_events < 10 × spline_df

  imputation/
    crossfit.py           ← KFoldCrossFitter: K-fold honest OOF predictions
                             for BIP model (needed when splines active, to
                             prevent overfitting in downstream G-computation)

  curves/
    psve.py               ← Expose outcome_spline_df parameter
                             Activate when estimation_mode='simple' and
                             user sets outcome_spline_df > 1 (opt-in)
                             Add spline_df to recommend_estimation_mode()
```

**Key implementation note:** Splines are opt-in even in simple mode. A user with 80
events and biological prior knowledge of a threshold effect can request `outcome_spline_df=4`;
the package will warn if events-per-df is below 10 but will proceed.

**Dependencies added at Stage 3:**

```toml
patsy = ">=0.5"   # ns() spline basis via patsy.cr() or custom implementation
```

**Stage 3 simulation tests must pass:**

| Test | Scenario | Metric | Required Result |
|---|---|---|---|
| S3-T1 | `nonlinear_st_spline_needed` | Spline bias vs. linear bias | Spline bias < 50% of linear bias |
| S3-T2 | `nonlinear_st_spline_needed` | Spline CI coverage | ≥ 0.90 (vs. < 0.70 for linear) |
| S3-T3 | `linear_small_simple` | Spline CI coverage | ≥ 0.90 (no degradation for linear DGP) |
| S3-T4 | Small sample + spline | Warning emitted when events/df < 10 | Warning present |

---

#### Stage 4 — Flexible BIP Modeling (SuperLearner)

**Goal:** Replace the linear BIP model with a cross-validated ensemble learner for
datasets large enough to benefit from flexible estimation of the BIP–S relationship.

**What is added:**

```
  imputation/
    superlearner.py       ← SuperLearner class (Section 5.3.2)
                             Default library:
                               LinearRegression, Ridge, Lasso,
                               RandomForestRegressor, GradientBoosting
                             Meta-learner: NNLS (non-negative least squares)
                             Cross-validation: StratifiedKFold
                             IPS-weighted fitting in vaccine arm

    crossfit.py           ← Extend KFoldCrossFitter for SuperLearner
                             (honest OOF from ensemble, not individual learner)

  curves/
    psve.py               ← Unlock estimation_mode='full' (remove
                             NotImplementedError stub from Stage 1)
                             Connect SuperLearner to BIP imputation step
```

**Dependencies added at Stage 4:**

```toml
lightgbm = ">=4.0"
xgboost  = ">=2.0"
```

**Stage 4 simulation tests must pass:**

| Test | Scenario | Metric | Required Result |
|---|---|---|---|
| S4-T1 | `strong_bip` (R²=0.85) | SuperLearner R² ≥ linear R² | True in ≥ 90% of replicates |
| S4-T2 | `linear_small_simple` | SL and linear PSVE estimates agree | |PSVE_SL - PSVE_linear| < 0.05 |
| S4-T3 | `boot_vs_analytic` (large) | CI coverage, SL mode | ≥ 0.93 |
| S4-T4 | Small sample + SL | Warning emitted when n < 200 | Warning present |

---

#### Stage 5 — Analytic Variance (Cox Influence Functions)

**Goal:** Implement the analytic influence-function-based variance from Kenny et al.
(2025), replacing the bootstrap as the default for large samples. Note: this stage
implements the Cox and IPS components of the IF only — $\varphi_{\text{BIP}}$
remains as a stub (see Stage 6).

**What is added:**

```
  inference/
    influence/
      cox_if.py           ← phi_beta, phi_Lambda from Kenny et al. (2025)
                             Lemma 1 (parts a, b, c) and Theorem 1
                             Sigma_i_n(s) decomposition (Section 3.3)

      ips_if.py           ← phi_ips: influence from estimated IPS weights

      psve_if.py          ← phi_psve: delta-method combination of
                             vaccine arm and placebo arm IFs
                             Note: phi_bip component set to zero with warning

    variance.py           ← AnalyticVariance: sigma²(s) from IF
    bands.py              ← Monte Carlo uniform bands via Gaussian process
                             simulation (Kenny et al. 2025 Section 3.3)

  curves/
    psve.py               ← Unlock variance_method='analytic'
                             Unlock variance_method='both'
                             Add warn_phi_bip=True default
```

**Stage 5 simulation tests must pass:**

| Test | Scenario | Metric | Required Result |
|---|---|---|---|
| S5-T1 | `boot_vs_analytic` | |SE_analytic - SE_bootstrap| / SE_bootstrap | < 0.10 |
| S5-T2 | `boot_vs_analytic` | Analytic CI coverage | ≥ 0.93 |
| S5-T3 | `boot_vs_analytic` | Analytic uniform band coverage | ≥ 0.93 |
| S5-T4 | Any, high BIP R² | Warning emitted re: phi_BIP = 0 | Warning present |
| S5-T5 | Any | Analytic CI width < bootstrap CI width | True (efficiency gain) |

---

#### Stage 6 — Doubly Robust Estimation (TMLE) *(Research Stage)*

**Goal:** Add the TMLE targeting step for double robustness. This stage is a research
contribution, not just software engineering — it requires adapting survival TMLE
(Benkeser/Westling) to the PSVE estimand with BIP. It should be developed alongside
formal derivation of the $\varphi_{\text{BIP}}$ influence function component.

**What is added:**

```
  estimation/
    tmle.py               ← SurvivalTMLE: targeting step for PSVE
                             Clever covariate construction
                             Logistic submodel targeting

  inference/
    influence/
      bip_if.py           ← phi_bip: NEW THEORETICAL DERIVATION required
                             Implement once derived; replace zero stub

  curves/
    psve.py               ← Unlock tmle=True option
                             Full analytic variance now complete
```

**Stage 6 testing requirements** go beyond simulation into theoretical validation:

1. Formal proof that $\hat{\varphi}_{\text{BIP}}$ is a valid influence function
   component (mathematical, not computational)
2. Double robustness test S6-DR1: under outcome model misspecification (sigmoid DGP,
   linear Cox), TMLE CI coverage ≥ 0.90 when BIP model is correctly specified
3. Double robustness test S6-DR2: under BIP model misspecification (nonlinear BIP-S
   with linear model), TMLE CI coverage ≥ 0.90 when outcome model is correctly
   specified
4. Semiparametric efficiency test: TMLE SE ≤ non-TMLE SE in large samples

> **Coding agents should not implement Stage 6 until Stage 5 passes all tests and
> $\varphi_{\text{BIP}}$ has been formally derived. Placeholder stubs from Stage 1
> should remain in place.**

---

### 9.3 Development Roadmap Summary

```
Stage 1 (MVP)        ─────────────────────────────────────────────────┐
  LinearBIPModel (OLS/Ridge)                                          │
  BasicCoxModel (linear marker)                                       │ Usable
  StratifiedBootstrap (percentile CIs)                                │ now
  PSVECurve (simple mode only)                                        │
  Basic plot + BIP diagnostic                                         │
  Simulation tests: type I error + basic coverage                     │
                                                                      ┘
       ↓ (all Stage 1 tests pass)

Stage 2              ─────────────────────────────────────────────────┐
  BCa bootstrap CIs                                                   │
  Uniform bootstrap bands                                             │ Better
  E-value sensitivity                                                 │ inference
  BIP ignorance intervals                                             │
  Auto mode detection + quality warnings                              │
                                                                      ┘
       ↓ (all Stage 2 tests pass)

Stage 3              ─────────────────────────────────────────────────┐
  Spline Cox models (ns basis, opt-in)                               │ Flexible
  Cross-fitting for BIP model                                         │ outcomes
  Spline coverage tests                                               │
                                                                      ┘
       ↓ (all Stage 3 tests pass)

Stage 4              ─────────────────────────────────────────────────┐
  SuperLearner BIP imputation                                         │ Flexible
  estimation_mode='full' unlocked                                     │ BIP
  SuperLearner coverage tests                                         │
                                                                      ┘
       ↓ (all Stage 4 tests pass)

Stage 5              ─────────────────────────────────────────────────┐
  Analytic IF variance (Cox + IPS components)                        │ Efficient
  Monte Carlo uniform bands                                           │ inference
  variance_method='analytic' unlocked                                 │
  warn_phi_bip stub remains                                           │
                                                                      ┘
       ↓ (formal derivation of phi_BIP complete; Stage 5 tests pass)

Stage 6 (research)   ─────────────────────────────────────────────────┐
  TMLE targeting                                                      │ Doubly
  phi_BIP influence function                                          │ robust
  Full analytic variance                                              │
  Double robustness tests                                             │
                                                                      ┘
```

---

### 9.4 What Researchers Can Do After Each Stage

| After Stage | Can do | Cannot do yet |
|---|---|---|
| 1 | Estimate PSVE curve for any trial dataset with bootstrap CIs; check BIP placebo-arm diagnostic; basic plot | Flexible S-T curves, uniform bands, sensitivity analysis |
| 2 | Report BCa CIs and uniform bands; communicate E-values and BIP ignorance intervals; auto mode selection | Nonlinear S-T; SuperLearner |
| 3 | Detect threshold/S-shaped VE curves with splines; appropriate for moderate samples | Flexible BIP; doubly robust |
| 4 | Full flexible estimation pipeline; appropriate for large samples (>200 events) | Analytic variance |
| 5 | Efficient inference without bootstrap; uniform bands via Gaussian process; faster for large samples | Double robustness guarantee |
| 6 | Fully doubly robust PSVE curve; valid if either BIP or outcome model correct | — |

---

### 9.5 File-Level Implementation Order for Stage 1

For coding agents implementing Stage 1, the recommended file implementation order
minimizes blocked dependencies:

```
1.  pscve/data/trial_data.py         -- No dependencies within package
2.  pscve/data/two_phase.py          -- Depends on trial_data
3.  pscve/estimation/breslow.py      -- Depends on numpy/scipy only
4.  pscve/estimation/cox_ipw.py      -- Depends on breslow, lifelines
5.  pscve/imputation/bip_model.py    -- Depends on sklearn only
6.  pscve/estimation/gcalc.py        -- Depends on cox_ipw
7.  pscve/inference/bootstrap.py     -- Depends on all estimation modules
8.  pscve/curves/psve.py             -- Orchestrates all above
9.  pscve/viz/curves.py              -- Depends on psve.py output
10. pscve/viz/diagnostics.py         -- Depends on trial_data, lifelines
11. tests/test_stage1_simulation.py  -- Tests S1-T1 through S1-T7
```

Each file should be implemented and unit-tested before moving to the next.
For example, `cox_ipw.py` should have unit tests confirming it recovers known
Cox coefficients from simulated data before `gcalc.py` is implemented on top of it.

---

### 9.6 Coding Agent Instructions: Handling NotImplementedError Stubs

Stage 1 should include stub implementations for all features planned for later stages.
This prevents the API from changing between stages and allows users to write code
against the full eventual interface from day one.

```python
# Example stub pattern for PSVECurve:

class PSVECurve:

    STAGE_MAP = {
        # feature: (stage_available, description)
        'estimation_mode_full': (4, "SuperLearner BIP + spline Cox + TMLE"),
        'variance_analytic':    (5, "Influence function variance"),
        'tmle':                 (6, "TMLE doubly robust targeting"),
        'ci_bca':               (2, "BCa bootstrap confidence intervals"),
        'uniform_bands':        (2, "Uniform confidence bands"),
        'sensitivity':          (2, "Sensitivity analysis"),
        'splines':              (3, "Spline Cox models"),
    }

    def _check_stage(self, feature_key):
        stage, desc = self.STAGE_MAP[feature_key]
        raise NotImplementedError(
            f"'{desc}' is planned for Stage {stage} of development. "
            f"This feature is not yet implemented. "
            f"See the package design document Section 9 for the roadmap."
        )
```

