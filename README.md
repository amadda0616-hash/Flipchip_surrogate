# Flip-Chip Package Warpage: FE Data Generation, GPR Surrogate and Constrained Inverse Design

**Author of this README and of the work described below:** Jihyung Han (mechanical engineer, thermal/vacuum equipment design).
**Context:** team project (3 people) in an AI model development program, March 2026. Korean version: [README_KO.md](README_KO.md).

This README is written for readers who run thermo-mechanical FE analyses for a living. It explains what I modeled, which assumptions I made and why, how I judged whether the FE results and the surrogate could be trusted, and where they cannot. A later re-check of the FE results found two setup errors that change how the headline numbers should be read. They are reported in Section 6.1 rather than hidden.

---

## 1. Summary

- **Problem.** In a lidded FCBGA, CTE mismatch between the silicon die (2.6 ppm/K), the underfill (30 ppm/K) and the organic substrate produces package warpage and peel/shear stress at the die–underfill and underfill–substrate interfaces. I wanted to find layer thicknesses that reduce warpage and interface peel stress together, without solving a new FE model for every candidate.
- **Approach.** (1) A parametric 2D-section transient thermal → transient structural model in Ansys Mechanical, driven by Python over a 1,200-point design of experiments in six layer thicknesses. (2) A Gaussian-process surrogate (Matern ARD kernel) on the peak absolute response of each output channel. (3) A random-forest classifier trained on which design points failed to solve. (4) NSGA-II on the surrogate, with the classifier and GPR-uncertainty-padded stress limits as constraints. (5) Re-solving the selected design in the FE model.
- **Result, within this model.** The selected design, re-solved in FE, had 35.5 % lower warpage, 33.6 % lower top-interface peel stress and 24.0 % lower die stress (σ_y) than a randomly chosen design inside the same bounds, at the end of the cycle (t = 300 s, after cooling). On the peak values over the cycle the reductions are 31.8 %, 18.5 % and 17.4 %. (An earlier version of this README called the first set "peak" reductions and gave 35.9 % for warpage, taken from the original Korean figure. I recomputed both sets from the two FE result files.) For the selected design the surrogate matched the FE result within 8.6 % (warpage) and 5.1 % (peel).
- **How to read the result.** The re-check in Section 6.1 shows that the die-stress and peel "peaks" are set mostly by a reference-temperature error at the first time step, and the warpage peak by a temperature overshoot at the start of heating. The reductions are therefore valid comparisons between two designs inside the same flawed model, not predictions for a real package. A license-free check in Section 6.2 suggests that the warpage advantage of the selected design largely disappears once the lid reference temperature is corrected. Nothing here is validated against measured warpage.

## 2. My contribution

The topic choice, the literature review, the FE model, the automation and data generation, the GPR surrogate and the inverse design run were my work (roughly 90 % of the project by my own estimate). Teammates repeated the surrogate step with other learners (XGBoost, a tabular ResNet) for comparison. Their results are not reported here.

## Repository layout

| Path | Content |
|---|---|
| `fe_model/` | FE inputs behind the dataset: material library, APDL heat-generation snippet, DOE table, batch-automation script, setup screenshots. See `fe_model/README.md`. |
| `JH/` | My work. Start with `JH/Flipchip surrogate v3 Case B.ipynb` (final GPR + inverse-design pipeline, outputs kept). `*_clear.ipynb` are the same notebooks without outputs. v1/v2 and the XGBoost notebooks are earlier iterations. |
| `checks/` | License-free checks of Section 6.2 (settled-window targets, GPR retraining, analytic multilayer bending). Run from the repository root. |
| `JMS/`, `JungKwonRyul/` | Teammates' comparison runs with other learners. Not described in this README. |
| `데이터셋 1.zip`, `데이터셋 2.zip` | Raw FE time-history CSVs (one file per solved design point). |
| `Master_DOE_1200.csv` | The 1,200-point design of experiments (P1–P6 in mm). |
| `최종 패러미터.csv` | Final thickness proposals of the three team members (JKL, JMS, HJH = mine). |
| `사용 기법 정리 및 설명/` (+ `.zip`) | Team notes explaining the ML techniques used (Korean). |
| `README_KO.md` | Korean version of the project write-up. |

## 3. Finite element model

### 3.1 Geometry and idealization

- Lidded flip-chip package cross-section with six layers: substrate, underfill, die, TIM, lid (IHS) roof, and the adhesive under the lid foot. Geometry loosely based on a desktop CPU package.
- Half model across the symmetry plane, meshed with 8-node quadratic plane elements (PLANE293 thermal, PLANE183 structural) with a 1 mm thickness (KEYOPT(3) = 3, i.e. plane stress in the structural run). Plane stress is a simplification for a package section; see Section 6.3.
- The six bodies share nodes at their interfaces, so every interface is perfectly bonded. No contact or cohesive elements are used. Interface peel and shear stresses are therefore damage indicators: the model cannot show delamination itself.
- Solder bumps are not modeled discretely. The underfill layer represents the bump/underfill composite.
- Ansys Mechanical 2025 R2, Academic Student license. Mesh size depends on the geometry of each design point; one example design has 4,769 nodes and 1,471 elements.

### 3.2 Materials

| Layer | Model used | Key values |
|---|---|---|
| Silicon die | Linear elastic, isotropic | E = 162 GPa, ν = 0.22, α = 2.6 ppm/K |
| Underfill (silica-filled epoxy) | Linear elastic + one-term Prony series | E = 9 GPa, ν = 0.3, α = 30 ppm/K |
| Substrate (BT/ABF) | Orthotropic elastic | E = 22 / 10 GPa (in-plane / through-thickness), α = 15 / 30 ppm/K |
| TIM (indium) | Elastic + generalized Garofalo (sinh) creep | E = 10.6 GPa, ν = 0.45, α = 32.1 ppm/K |
| Lid (oxygen-free copper) | Elastic | E = 115 GPa, α = 17 ppm/K |
| Lid adhesive (epoxy) | Temperature-dependent E (25–200 °C) and α (22–200 °C) | E from 3 GPa to 0.1 GPa, α from 30 to 100 ppm/K |

Values come from the Ansys/Granta library or are typical datasheet-range values. They are not characterized materials of a specific product.

### 3.3 Load history (300 s)

| Step | Time | Thermal load | Purpose |
|---|---|---|---|
| 1 | 0–100 s | Cool from 120 °C to 22 °C, no power. Creep off. | Residual stress from cooling after cure. The analysis starts at 120 °C because the epoxy layers cure at that temperature. |
| 2 | 100–200 s | Volumetric heat generation in the die from an APDL table indexed by temperature: 2.745 W/mm³ up to 95 °C, 1.35 W/mm³ at 100 °C, 0.5 W/mm³ at 105 °C. Creep on. | Operating hot spot with throttling, creep in the indium TIM and relaxation in the underfill |
| 3 | 200–300 s | Heat generation set to zero, cool to 22 °C. Creep on. | Residual deformation after one power cycle |

Convection to 22 °C: h = 2,000 W/m²K on the top of the lid, standing in for the heatsink and fan, and 5 W/m²K on the other exposed surfaces. No convection on the symmetry edge. One-way coupling: the transient temperature field is mapped onto the structural model at each output time. The structural run is a transient analysis (HHT time integration, so inertia is included) with large-deflection effects on (NLGEOM). For this slow thermal loading a static analysis with time-dependent creep would have been the cleaner choice.

### 3.4 Boundary conditions and mesh

- Symmetry edge (x = 0) constrained in x, plus one node constrained in y. This removes rigid-body motion without restraining bending. A fully fixed bottom face would suppress the warpage itself.
- Mapped quadrilateral mesh, 0.15 mm base size, with edge sizing to refine the thin layers. The base size is larger than the thinnest layers (TIM 0.04–0.08 mm, underfill 0.05–0.09 mm).
- Outputs come from named selections used as virtual sensors: maximum vertical displacement (warpage), and stresses at the interface ends and in the die. Each interface-end value is a volume-weighted average over the elements attached to the end node, which can include elements of both materials. "Strain" channels are the total mechanical strain (EPTO), which excludes thermal strain.

## 4. Why I trusted the FE results, and how far

I had no measured warpage for this geometry, so I could not validate against experiment. The checks below were done during the project. They did not catch the two errors in Section 6.1. Checking when each peak occurs in time would have caught both, and is the check I would now run first.

1. **Heat input in a thin section.** In a 1 mm-thick section, the CPU's total power cannot be applied as it is. It would be deposited into a slice that represents only a fraction of the real die. I applied heat as a volumetric generation density instead, in the solver's mm-based unit system, where power is in mW. The density is based on the specification of the CPU the geometry is modeled on (Intel i9-13900K, maximum turbo power 253 W). The temperature-indexed table was meant to throttle it and keep the die at 95–105 °C. It did not (Section 6.1).
2. **Physical sign and shape of the response.** Across the design space the warpage history falls into three families: concave up, nearly flat, and concave down, depending on the thickness balance between the silicon die and the higher-CTE layers around it. This is qualitatively consistent with bimetal-strip (Timoshenko) theory. It is a check on direction, not on magnitude.
3. **Boundary conditions that do not create the answer.** See Section 3.4.
4. **Failed solutions treated as information.** 884 of the 1,200 design points solved; about 26 % failed at extreme thickness combinations. The cause was not diagnosed. I labeled every design point as solved or failed and trained a classifier on that label. The classifier is used twice: to screen the augmented samples, and as a constraint inside the optimization.
5. **Final design re-solved in FE.** The surrogate only proposes the final design. The numbers in Section 1 come from a new FE run of that design.

## 5. Surrogate and optimization

### 5.1 Data

- DOE: 1,200 design points in six thicknesses (mm): substrate 0.80–1.10, underfill 0.05–0.09, die 0.60–0.72, adhesive 0.10–0.30, lid roof 1.20–1.80, TIM 0.04–0.08. The ranges follow process considerations: substrate layer count, bump height, back-grinding, adhesive dispense volume, package height, and minimum TIM coverage.
- A Python script drives Ansys in batches of 50 and continues past failed cases. The 884 solved cases took six days of continuous running on one desktop, roughly 10 minutes per case. The month before that went into the literature review, the automation script and trial runs.
- Each case produces 300 s time histories for 15 output channels.

### 5.2 Models

- **Targets.** For each channel the surrogate is trained on the peak absolute value over the full history. The intent was to capture the worst state in the cycle. Section 6.1 shows that for die stress and peel the peak sits at the first time step, so this choice made the targets record a setup error. A time window over the physically meaningful part of the cycle would have been the better target.
- **Surrogate.** Gaussian-process regression with a Matern (ν = 2.5) ARD kernel plus a white-noise kernel, standardized inputs, one model per channel. 15 % of the solved cases are held out as a test set. 5-fold cross-validation runs on the remaining 85 %, and a gap of more than 0.10 between CV and test R² is flagged as possible overfitting. GPR was chosen because it returns a predictive standard deviation that the optimizer can use.
- **Feasibility classifier.** Random forest on the solved/failed label. Applied to 100,000 Latin-hypercube samples, it removed about 20 % as likely to fail.
- **Inverse-design drafts.** A 1D-CNN autoencoder trained on the time histories maps target responses back to thicknesses and supplies a set of draft designs.
- **Optimization.** NSGA-II (pymoo, population 200, 100 generations) runs separately from each draft, within ±10 % of the draft and clipped to the DOE bounds. Two objectives: the predicted peak warpage and the predicted top-interface peel stress, both as GPR means. Six inequality constraints: for five other channels, the prediction + 2σ must stay below a limit (die σ_y 120 MPa, bottom-interface average peel 0.1 MPa, bottom-interface von Mises 45 MPa, top-interface mechanical strain 0.02, top-interface von Mises 65 MPa), and the feasibility classifier must predict a successful solve. The local Pareto sets are merged, and the final design is the point closest to the ideal point in normalized objective space (labeled "knee" in the notebook).
- **Where the optimum landed.** Five of the six thicknesses of the selected design sit on the DOE bounds. The optimizer mostly followed monotonic trends to a corner of the box, so the GA added less than its cost suggests.

### 5.3 How good the surrogate is, per channel

Accuracy differs strongly by channel. Peak warpage reaches R² 0.999 in 5-fold CV and 0.9995 on the hold-out set. Top-interface peel stress reaches 0.74 in CV but only 0.49 on the hold-out set: the model captures the trend but scatters at the point level, and the CV–test gap is itself a warning. Across all 15 channels the mean is 0.49 (CV) and 0.43 (test).

Even for warpage, the error against a fresh FE solve of the optimized design is 8.6 %, about 2.7 times the GPR σ. The optimum sits on a corner of the sampled space, where a GP is least constrained. I therefore treat the fresh-solve error, not the R², as the accuracy figure to quote.

My interpretation of the peel scatter: warpage is a global, smooth function of the stack's bending stiffness and CTE mismatch. Peel stress at the interface end sits next to a bi-material free edge, where the elastic solution is singular, and the extracted value is an average over elements whose size changes with every thickness combination. The peel objective uses the GPR mean only, so for this channel the protection is the fresh FE solve of the final design, not the optimizer. In a next iteration I would put the peel σ into the objective as well.

Agreement between the surrogate and a fresh FE solve of the selected design, for the seven channels I kept as usable:

| Channel | FE peak | GPR prediction | Error | Hold-out R² |
|---|---|---|---|---|
| Warpage (max vertical displacement) | −0.10 mm | −0.11 mm | 8.6 % | 1.000 |
| Top-interface peel stress | −27.6 MPa | −29.0 MPa | 5.1 % | 0.487 |
| Top-interface von Mises | 30.0 MPa | 29.5 MPa | 1.6 % | 0.330 |
| Top-interface mechanical strain | 0.0030 | 0.0030 | 2.9 % | 0.740 |
| Bottom-interface von Mises | 25.8 MPa | 25.3 MPa | 1.8 % | 0.750 |
| Bottom-interface average peel | −0.02 MPa | −0.01 MPa | 50.7 % | 0.829 |
| Peak die stress (σ_y) | −74.8 MPa | −66.7 MPa | 10.8 % | 0.862 |

The seven channels were fixed in an earlier training run by a hold-out R² threshold of 0.58. In the final run shown here, two of them fell below that threshold (top-interface peel 0.49, top-interface von Mises 0.33). I kept the channel set unchanged rather than re-select after seeing the result. The top-interface von Mises is a constraint and carries the +2σ margin. The top-interface peel is an objective on the GPR mean, so its check is the fresh FE solve in the table above. The bottom-interface average peel is near zero, so its relative error is large even though its R² is high. Channels such as the top-interface average peel (R² 0.012) were excluded as noise-dominated.

## 6. Post-review findings, limitations and what I would change

### 6.1 Two setup errors found on re-check (December 2026)

I re-read the solver input and counted, over all 884 solved cases, the time at which each target peak occurs.

1. **Copper lid reference temperature.** The substrate, underfill, die, TIM and adhesive have a strain-free reference of 120 °C. The copper lid has none in the solver input and falls back to the global 22 °C (the exported material library lists 20 °C, which did not reach the solver). The lid therefore carries about 98 K of thermal strain at t = 0, when the whole package is at 120 °C and should be stress-free. Result: the die σ_y peak occurs at the first output time (t = 0.1 s) in 884 of 884 cases (median −87 MPa), and the top-interface peel peak in 830 of 884 (median −35 MPa). These two targets mostly measure the lid mismatch, not the thermal cycle. The original Korean write-up (§13.4) had already noted that the stress-free state was wrong; the re-check shows that it dominates the targets.
2. **Thermal overshoot at the start of heating.** At the first increment of step 2 the die temperature jumps to 205 °C, then settles to about 118 °C by t = 200 s. The 95–105 °C band was never reached. A likely reason is that the temperature-indexed heat generation lags one increment behind the temperature it depends on, with a 1 s first increment. The warpage peak occurs at t = 100–101 s in 864 of 884 cases, so it records this overshoot.

**What this means.** The reported reductions compare two designs inside the same model, so they are internally consistent, but they do not describe a real package. The fix is small: set the lid reference temperature, start step 2 with much smaller increments or ramp the heat input, and restrict the targets to a time window after the transients. Re-running the baseline and the selected design with those changes is the next step. I have not done that re-run. Section 6.2 gives the evidence I could gather without it, and that evidence points against the ranking surviving.

### 6.2 What I could check without a new FE solve (December 2026)

The student license I used for the project has expired, so I could not re-solve the corrected model. I ran two checks that need no solver. The scripts are in [`checks/`](checks/) and run on the data in this repository.

**Check 1: settled-window targets from the existing 884 histories.** I re-extracted each target from the settled parts of the cycle instead of the peak: 150–200 s (heated, steady) and 250–300 s (end of cooling).

| Channel | Reduction, baseline → selected: peak | settled | end of cooling | Rank correlation, peak vs settled (884 cases) | DOE cases better than the selected design (settled) |
|---|---|---|---|---|---|
| Warpage | 31.8 % | 29.6 % | 35.5 % | +0.94 | 0 % |
| Top-interface peel | 18.5 % | 33.3 % | 33.5 % | −0.55 | 0 % |
| Die σ_y | 17.4 % | 23.9 % | 23.9 % | −0.65 | 1.1 % |

- Inside the flawed model, the selected design stays better than all 884 DOE cases on settled warpage and peel.
- For peel and die σ_y, the peak ranks the designs in roughly the opposite order to the settled value. This confirms that the original targets for these two channels recorded the lid error of Section 6.1.
- Retraining the GPR on end-of-cooling targets gives hold-out R² 0.968 (warpage), 0.742 (peel) and 0.190 (die σ_y). The high peak R² for die σ_y (0.86) came mostly from learning the lid error, which depends smoothly on the thicknesses.

**Check 2: analytic multilayer bending.** I modeled the central stack (substrate, underfill, die, TIM, lid top) as a perfectly bonded plane-stress beam at the end of cooling (22 °C), with the material data from the solver input. This leaves out the lid feet and adhesive, creep and the transients.

- With the lid reference at 22 °C, as in the FE model, the analytic curvature reproduces the FE end-of-cooling warpage ranking over all 884 cases (Spearman |ρ| = 0.98). This holds for relaxed or unrelaxed underfill and for an elastic or fully crept TIM.
- With the lid reference corrected to 120 °C, the selected design moves from the best of the DOE to about the 37th percentile. The warpage changes sign, its median magnitude grows by about 1.5×, and the rank correlation with the uncorrected case drops to 0.43.

**Reading.** The warpage advantage of the selected design most likely came from the lid error. This is an analytic estimate for the end-of-cooling state only, and a corrected FE solve is needed to confirm it. I report it here because it is the most direct evidence I have on whether the optimum is real.

### 6.3 Other limitations

1. **Section idealization.** The structural section is solved in plane stress with a 1 mm thickness. A package cross-section is closer to plane strain, or should be a 3D quarter model. Plane stress removes the out-of-plane constraint, which changes the die and underfill stresses systematically. I have not checked how much.
2. **No mesh convergence study.** The goal was a surrogate on a simple 2D section, so I fixed one mesh setting and did not test convergence, including on the interface-end stresses. The 0.15 mm base size is coarse relative to the TIM and underfill thicknesses, and the license would have allowed a much finer mesh. Given the free-edge singularity, I would replace the element averages by a distance-averaged stress or an energy-based measure (e.g. J-integral or VCCT on a pre-defined crack) before using them as design targets.
3. **Stress-free history.** Beyond the lid error, only the cured epoxy layers physically lock in at 120 °C, while the other parts are made at room temperature. A correct history needs an extra step: assemble at room temperature, heat to cure, set the reference per material, then cool.
4. **Design variables.** Layer thicknesses are largely fixed by the foundry and the OSAT. Mold/underfill CTE and modulus, process temperatures and substrate build-up are more realistic levers [1].
5. **Viscoelastic data.** The underfill relaxation is a one-term Prony series with τ = 10 s and no temperature shift function. The shear modulus relaxes to 45 % of its initial value (bulk to 95 %), and with τ = 10 s that relaxation is essentially over within each 100 s step. A measured master curve with WLF or Arrhenius shift is needed before the time-dependent part of the response means anything.
6. **Peak-only surrogate.** Predicting the full time history would allow fatigue or creep-damage metrics and would have exposed the timing problem in Section 6.1 earlier.
7. **No experimental anchor.** The next step after the fixes in Section 6.1 would be to calibrate on measured warpage versus temperature (shadow moiré or DIC) for one known package, then check whether the surrogate ranking still holds.

## 7. How I used AI tools

I used two LLMs for different jobs. Gemini explained physical principles and Ansys operation, and translated and summarized papers. Claude drafted the first versions of the Python code. I then used Gemini again to cross-check the training results. I treated their output as hypotheses, not results. The decisions below were mine, and each one has a physical or engineering reason given above:

- starting the history at the cure temperature, and the three-step load history (Section 3.3);
- support conditions that allow free bending (Section 3.4);
- heat input as a volumetric density in consistent units (Section 4.1);
- search bounds taken from process considerations, not from the optimizer (Section 5.1);
- treating failed solves as a feasibility label (Section 4.4);
- prediction + 2σ on the stress constraints, and the failure classifier as a constraint (Section 5.2);
- re-solving the final design in FE before reporting any improvement (Section 4.5);
- and, on re-check, counting when each peak occurs, which exposed the errors in Section 6.1.

## 8. What the project did achieve, measured against published work

I compared the project with 15 papers on machine-learning surrogates for package warpage and related package outputs (2018–2026) [3], [8]–[14], and with the surrogate-optimization literature on uncertainty and failed simulations [15]–[18]. The accuracy figures below are surrogate-versus-solver agreement inside my own 2D model. Section 6.1 explains why that model is not yet physically right, so these are statements about the method, not about a real package.

### 8.1 Side by side

| Aspect | This project | Published work I reviewed | Reading |
|---|---|---|---|
| FE solves behind the surrogate | 884 (1,200 planned), one desktop, six days | Mostly 250–1,300 FE runs, e.g. 250 [3], 810 [9], 1,200 [8], 1,296 [10]; 8,000 for a graph network [11] | Typical size, generated with an automated, failure-tolerant batch runner |
| Scalar warpage accuracy | Hold-out R² 0.9995; 8.6 % error on a fresh FE solve of the optimum | Validation R² 0.95–0.97 with MAPE < 7 % [3]; R² 0.9993 [10]; mean error 1.6 µm [9]; full-field maps 2–3 % error [11] | Comparable on paper, but my problem is easier (six thicknesses, one smooth scalar, 2D) |
| Local stresses (interface peel, die stress) | Reported for all 15 channels, including weak ones (peel hold-out R² 0.49) | Rarely reported; most papers report warpage only | Weaker, and shown openly instead of left out |
| Surrogate uncertainty in the design loop | GPR mean + 2σ on five stress constraints | Used in 3 of the 15 papers, e.g. [12], [13] | Less common in packaging; established in constrained Bayesian optimization [15], [16] |
| Failed FE solves | Labeled and learned by a classifier that is used as a constraint | 1 of the 15 papers [12]; most do not discuss failed runs | Recognised "hidden constraint" practice [17], [18], rarely applied in this field |
| Optimum checked by a new FE solve, error reported | Yes (per-channel table in Section 5.3) | Not found in the 15 papers; one compares the optimum with the best grid point instead [10] | The check that showed the GP was least reliable at the corner where the optimum landed |
| Inverse design / optimization | 1D-CNN autoencoder drafts + NSGA-II | 5 of the 15 papers, e.g. inverse substrate design with PSO/GA [14] | In line with the field |
| Experimental validation | None | 5 of the 15, mostly validating the FE model by shadow moiré [8], [9] | Behind the field |
| Model fidelity | 2D plane stress, two setup errors (Section 6.1) | Mostly 3D quarter or half models, viscoelastic EMC [8], [9] | Behind the field |

### 8.2 What I would point to

- **A complete loop on minimal resources.** Parametric FE model, automated generation of 1,200 cases with failure logging and a freeze watchdog, surrogate, constrained optimization and a closing FE check, all on one desktop with a student license.
- **Treating the solver as the reference.** Every surrogate result that mattered went back to the FE model, and the error was reported per channel, including where it was poor.
- **Using the surrogate's own uncertainty.** The optimizer was not allowed to rely on stress predictions it was unsure about, and the region where the FE model itself fails was kept out of the search.
- **Finding my own setup errors.** Counting when each peak occurs exposed an input error (lid reference temperature) and a numerical one (overshoot at the first increment). In V&V terms this is an input audit, not validation, and I report it as such.
- **Testing my own optimum with an independent method.** When the solver was no longer available, I checked an analytic multilayer model against all 884 FE results (ρ = 0.98) and then used it to test the corrected case. It showed that the optimum probably does not survive the fix, and I report that result.

### 8.3 How this maps to the work I want to do

In this project the FE solver was the ground truth and the surrogate was the thing under test. That is the same relationship as testing a new solver against an established one on a customer case:

- **Compare against a reference and report where it matches and where it falls short.** The per-channel table in Section 5.3 does this, including the channels that failed.
- **Investigate unexpected results.** The peak-timing check in Section 6.1 separated a modeling issue (missing reference temperature) from a numerical issue (time-step overshoot). The analytic check in Section 6.2 then estimated what the modeling issue does to the design ranking.
- **Build reusable Python workflows.** See the batch runner and the APDL snippet in `fe_model/`.
- **Turn findings into concrete changes.** The fixes listed in Section 6.1 are small, specific and testable.

The next step for this model is clear: correct the lid reference temperature and the first time increment, restrict the targets to the settled part of the cycle, re-solve the baseline and the selected design, and compare the result with the analytic estimate in Section 6.2. If the estimate is confirmed, retrain the surrogate on state-wise targets (heated and cooled) and re-run the optimization.

## 9. References

The project started from [1] and [2]: a learned warpage predictor trained on thermo-mechanical FE results for advanced packages, and machine-learning predictions on FE results for power-electronics package design. I then read [3]–[7] to see how data-driven models are built on simulation, sensor and test data in other reliability and engineering problems.

1. J. Lee, S. W. Lee, T. S. Kim, D. Kwon, "Artificial Intelligence-Based Warpage Prediction Model for Accelerating Thermo-Mechanical Simulation in Advanced Packaging," *Proc. IEEE 75th Electronic Components and Technology Conference (ECTC)*, pp. 1570–1576, 2025.
2. P. V. Acharya, M. Lokanathan, A. Ouroua, R. Hebner, S. Strank, V. Bahadur, "Machine Learning-Based Predictions of Benefits of High Thermal Conductivity Encapsulation Materials for Power Electronics Packaging," *J. Electron. Packag.* 143(4), 041109, 2021.
3. S. K. Panigrahy, F. X. Che, Y. C. Ong, H. W. Ng, G. Kumar, "Deep Learning Study on Memory IC Package Warpage Using Deep Neural Network and Finite Element Simulation," *Chips* 4(3), 35, 2025.
4. M. Z. Akhtar, M. Schmid, A. Zippelius, G. Elger, "Solder joint lifetime model using AI framework operating on FEA data," *Eng. Fail. Anal.* 167, 109032, 2025.
5. J. Yang, Y. Wu, X. Liu, "Proton Exchange Membrane Fuel Cell Power Prediction Based on Ridge Regression and Convolutional Neural Network Data-Driven Model," *Sustainability* 15(14), 11010, 2023.
6. G. Ahn, H. Yun, S. Hur, S. Lim, "A Time-Series Data Generation Method to Predict Remaining Useful Life," *Processes* 9(7), 1115, 2021.
7. X. Zhang et al., "Mechanical Behavior and Failure Prediction of Cylindrical Lithium-Ion Batteries under Mechanical Abuse Using Data-Driven Machine Learning," *SSRN Electronic Journal*, 4767240, 2024.
Further work used for the comparison in Section 8:

8. C.-F. Yu, J.-W. Peng, C.-C. Hsiao, C.-H. Wang, W.-C. Lo, "Development of GUI-Driven AI Deep Learning Platform for Predicting Warpage Behavior of Fan-Out Wafer-Level Packaging," *Micromachines* 16(3), 342, 2025. doi:10.3390/mi16030342
9. H.-C. Cheng, C.-L. Ma, Y.-L. Liu, "Development of ANN-Based Warpage Prediction Model for FCCSP via Subdomain Sampling and Taguchi Hyperparameter Optimization," *Micromachines* 14(7), 1325, 2023. doi:10.3390/mi14071325
10. J. Lee, D. Kwon, "Reducing package warpage optimization time using a deep neural network and Bayesian optimization" (in Korean; English title translated), *J. Microelectron. Packag. Soc.* 31(3), 50–57, 2024. doi:10.6117/kmeps.2024.31.3.050
11. H. Lu, J. Lu, S. Sachdeva, S. X.-D. Tan, "WarPGNN: Parametric Thermal Warpage Analysis with Physics-aware Graph Neural Network," arXiv:2603.18581, 2026.
12. A. Tran, T. Wildey, S. McCann, "sBF-BO-2CoGP: A sequential bi-fidelity constrained Bayesian optimization for design applications," Sandia National Laboratories, SAND2019-9537C, 2019 (OSTI 1641650).
13. W. Dai, K. Xue, J. Wu, Z. Liu, "Effective parametric optimization for packaging design using Bayesian optimization," *Proc. ICEPT*, 2020. doi:10.1109/ICEPT50128.2020.9202909
14. C. Selvanayagam, P. L. T. Duong, N. Raghavan, "Inverse Design of Substrate from Warpage Surrogate Model Using Global Optimisation Algorithms in Ultra-Thin Packages," *Proc. IEEE ECTC*, pp. 2309–2316, 2020. doi:10.1109/ECTC32862.2020.00360
15. A. I. J. Forrester, A. J. Keane, "Recent advances in surrogate-based optimization," *Prog. Aerosp. Sci.* 45(1–3), 50–79, 2009. doi:10.1016/j.paerosci.2008.11.001
16. J. R. Gardner, M. J. Kusner, Z. Xu, K. Q. Weinberger, J. P. Cunningham, "Bayesian Optimization with Inequality Constraints," *Proc. ICML*, PMLR 32, 937–945, 2014.
17. H. K. H. Lee, R. B. Gramacy, C. Linkletter, G. A. Gray, "Optimization subject to hidden constraints via statistical emulation," *Pacific J. Optim.* 7(3), 2011.
18. M. Sacher et al., "A classification approach to efficient global optimization in presence of non-computable domains," *Struct. Multidisc. Optim.* 58, 1537–1557, 2018. doi:10.1007/s00158-018-1981-8
