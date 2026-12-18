// Parallel investigation of rotational entropy discrepancy (+1.85 J/(mol·K) overestimate)
// Each lane audits a different module against Lin et al. 2010 equations.

const entropyAudit = await runs.run("entropy-audit", {
  label: "Audit entropy.py rotational decomposition vs paper",
  cwd: "/home/abhi/Projects/Py2PT",
  agent: "worker",
  task: `Audit /home/abhi/Projects/Py2PT/src/py2pt/entropy.py for the rotational entropy discrepancy.

GOAL: S_rot = 13.88 vs reference 12.03 J/(mol·K) for SPC 25°C. S_tr matches. Find why rotational entropy is too high.

CONTEXT:
- The code decomposes rotational DoS into gas-like and solid-like components using fluidicity f_rot.
- The paper (Lin et al. 2010) specifies DISTINCT weighting functions for rotational gas modes vs translational gas modes.
- Key paper equations (from PDF):
  - Eq. 22: S^g_rot(ν) = s^0_rot / [1 + (π·s^0_rot·ν / (6·f_rot·N))^2]
  - Eq. 23b: S = S_trn + S_rot + S_vib
  - Eq. 24b: S_m = k[∫ S^s_m(ν)W^s_{m,S}(ν)dν + ∫ S^g_m(ν)W^g_{m,S}(ν)dν]
  - Eq. 25a: W^g_rot,E(ν) = 0.5 (constant — ideal gas energy weight)
  - Eq. 25b: W^g_rot,S(ν) = (1/3)(S^R/k) where S^R is rigid-body rotational entropy
  - Eq. 25c: W^g_rot,A(ν) = W^g_rot,E(ν) - W^g_rot,S(ν)
  - Eq. 26: E_0 = E_MD - β^{-1}·3N·(1 - 0.5·f_trn - 0.5·f_rot)
  - Text: "The ideal gas weighting functions are used for the gas-like component of rotational motions"
  - Text: "The hard sphere weighting functions (eq 15a) are used for the gas-like component of the translational motions"

TASKS:
1. Read entropy.py and find `decompose_rotational_dos()` — trace every step of the gas/solid decomposition.
2. Compare the code's gas weighting function against paper Eq. 25a/25b. Is the code using hard-sphere instead of ideal-gas?
3. Check if the code handles W^g_rot,A correctly (the remaining gas weight after subtracting W^g_rot,S from W^g_rot,E).
4. Read entropy.py `decompose_translational_dos()` and compare to rotational version — are they using the same weighting functions when they shouldn't?
5. Check if the code includes S^R (rigid-body rotational entropy with Θ_A, Θ_B, Θ_C, σ).
6. Read entropy.py `calculate_entropy()` — trace the full entropy pipeline to find where the error accumulates.

DELIVERABLE: Write findings to /tmp/pi-document-screenshot-FynSCn/entropy-audit.md with:
- Exact line numbers of problematic code
- Paper equation number vs code implementation comparison
- Expected numerical impact of each discrepancy
- Specific fix recommendations`
});

const energyAudit = await runs.run("energy-audit", {
  label: "Audit energy.py rotational energy + E_0 vs paper",
  cwd: "/home/abhi/Projects/Py2PT",
  agent: "worker",
  task: `Audit /home/abhi/Projects/Py2PT/src/py2pt/energy.py for the rotational entropy discrepancy.

GOAL: S_rot = 13.88 vs reference 12.03 J/(mol·K) for SPC 25°C.

CONTEXT:
- Paper Eq. 23a: E = E_0 + E_trn + E_rot + E_vib
- Paper Eq. 24a: E_m = β^{-1}[∫ S^s_m(ν)W^s_{m,E}(ν)dν + ∫ S^g_m(ν)W^g_{m,E}(ν)dν]
- Paper Eq. 26: E_0 = E_MD - β^{-1}·3N·(1 - 0.5·f_trn - 0.5·f_rot)
- Paper Eq. 25a: W^g_rot,E(ν) = 0.5
- The rotational entropy via 2PT: S_rot = ∂(βE_rot)/∂T ... no, S_rot comes from Eq. 24b directly.
- But E_0 contributes to total energy and must include the -0.5·f_rot term.

TASKS:
1. Read energy.py — examine `calculate_rotational_energy()` and `_bhn` / `_W_solid` functions.
2. Check the rotational energy weighting: does the code use W^g_rot,E(ν) = 0.5 (constant) or something else?
3. Read main.py — find where E_0 is computed. Does it include -0.5·f_rot in the correction?
4. Check if `calculate_zero_point_energy()` is affecting rotational entropy (it shouldn't for rigid SPC water).
5. Read the entropy calculation in main.py — how is S_rot extracted from energy.py results?

DELIVERABLE: Write findings to /tmp/pi-document-screenshot-FynSCn/energy-audit.md with:
- Exact line numbers of problematic code
- Paper equation number vs code implementation comparison
- Whether E_0 formula is missing the -0.5·f_rot term
- Impact on total entropy (note: E_0 affects total energy, not entropy directly — clarify this)
- Specific fix recommendations`
});

const spectrumAudit = await runs.run("spectrum-audit", {
  label: "Audit spectrum.py rotational DoS vs paper",
  cwd: "/home/abhi/Projects/Py2PT",
  agent: "worker",
  task: `Audit /home/abhi/Projects/Py2PT/src/py2pt/spectrum.py for the rotational entropy discrepancy.

GOAL: S_rot = 13.88 vs reference 12.03 J/(mol·K) for SPC 25°C.

CONTEXT:
- The rotational DoS is the input to entropy decomposition.
- Paper Eq. 20 (for m = rot): relates total DoS to gas and solid components.
- Paper Eq. 22: S^g_rot(ν) = s^0_rot / [1 + (π·s^0_rot·ν / (6·f_rot·N))^2]
- s^0_rot = S_rot(ν=0) — the zero-frequency rotational DoS value.

TASKS:
1. Read spectrum.py — examine `rotational_density_of_states()`.
2. Verify the DoS computation: does it correctly compute S_rot(ν) from the angular velocity time series?
3. Check that s^0_rot = S_rot(0) is extracted correctly from the computed spectrum.
4. Check `translational_density_of_states()` for comparison — are both using the same normalization?
5. Verify the frequency grid and normalization constants.

DELIVERABLE: Write findings to /tmp/pi-document-screenshot-FynSCn/spectrum-audit.md with:
- Exact line numbers of problematic code
- Paper equation number vs code implementation comparison
- Whether s^0_rot is computed correctly
- Whether the DoS spectrum shape matches the paper's expectations
- Specific fix recommendations`
});

const fluidicityAudit = await runs.run("fluidicity-audit", {
  label: "Audit fluidicity.py + main.py pipeline for S_rot",
  cwd: "/home/abhi/Projects/Py2PT",
  agent: "worker",
  task: `Audit /home/abhi/Projects/Py2PT/src/py2pt/fluidicity.py and /home/abhi/Projects/Py2PT/src/py2pt/main.py for the rotational entropy discrepancy.

GOAL: S_rot = 13.88 vs reference 12.03 J/(mol·K) for SPC 25°C. S_tr matches (53.13 vs 53.05).

CONTEXT:
- Paper: fluidicity f_rot is determined from Eqs 12 and 13 with s^0 = S_rot(0).
- f_trn = 0.29, f_rot = 0.07 for SPC at 25°C (from paper Table 1).
- The fluidicity values are close to reference, so the error is downstream.
- But check: does the code use f_rot consistently in ALL rotational calculations?

TASKS:
1. Read fluidicity.py — examine `calculate_fluidicity()` and `calculate_delta()`.
2. Does the code compute f_rot from S_rot(0) (Eq 12/13) or does it reuse f_trn somehow?
3. Read main.py — trace the full pipeline: how are f_trn and f_rot passed to entropy.py and energy.py?
4. Check that different f values are used for translational vs rotational decomposition (not accidentally sharing).
5. Check the renormalize logic — does it affect rotational DoS differently than translational?

DELIVERABLE: Write findings to /tmp/pi-document-screenshot-FynSCn/fluidicity-audit.md with:
- Exact line numbers of problematic code
- Whether f_trn and f_rot are correctly separated in all downstream calls
- Whether the fluidicity equation for rotation matches the paper
- Whether renormalize or other pipeline steps affect rotation vs translation differently
- Specific fix recommendations`
});

return [entropyAudit, energyAudit, spectrumAudit, fluidicityAudit];
