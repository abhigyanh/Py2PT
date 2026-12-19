#!/usr/bin/env python3
"""Generate comparison plots for SPC water validation results."""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = "validation/SPC-VLcurve"
CSV = f"{BASE}/reference_table2.csv"

# --- Load reference data from CSV ---
ref_data = []
with open(CSV) as f:
    for row in csv.DictReader(f):
        ref_data.append({
            'id': int(row['id']),
            'T': float(row['T']),
            'rho': float(row['rho']),
            'S_2PT': float(row['S_2PT']),
            'f_tr': float(row['f_tr']),
            'f_rot': float(row['f_rot']),
        })

# --- Read Py2PT results from entropy files ---
n = len(ref_data)
base_results = []
renorm_results = []
ftr_base = []
ftr_renorm = []
frot_base = []
frot_renorm = []

for i in range(n):
    sid = ref_data[i]['id']
    base_file = f"{BASE}/state_point-{sid}/entropy-no-renormalize/entropy.txt"
    renorm_file = f"{BASE}/state_point-{sid}/entropy-renormalize/entropy.txt"
    
    S_base = None
    S_renorm = None
    
    if os.path.exists(base_file):
        with open(base_file) as f:
            lines = f.readlines()
        S_base = float(lines[-1].strip())
    
    if os.path.exists(renorm_file):
        with open(renorm_file) as f:
            lines = f.readlines()
        S_renorm = float(lines[-1].strip())
    
    # Read fluidicity from Py2PT.log
    f_tr_b, f_rot_b = None, None
    log_base = f"{BASE}/state_point-{sid}/entropy-no-renormalize/Py2PT.log"
    if os.path.exists(log_base):
        with open(log_base) as f:
            import re as re2
            m = re2.search(r'Fluidicity\s+([\d.]+)\s+([\d.]+)', f.read())
            if m:
                f_tr_b = float(m.group(1))
                f_rot_b = float(m.group(2))
    
    f_tr_r, f_rot_r = None, None
    log_renorm = f"{BASE}/state_point-{sid}/entropy-renormalize/Py2PT.log"
    if os.path.exists(log_renorm):
        with open(log_renorm) as f:
            import re as re2
            m = re2.search(r'Fluidicity\s+([\d.]+)\s+([\d.]+)', f.read())
            if m:
                f_tr_r = float(m.group(1))
                f_rot_r = float(m.group(2))
    
    base_results.append({
        'id': sid, 'T': ref_data[i]['T'], 'rho': ref_data[i]['rho'],
        'S': S_base, 'f_tr': f_tr_b, 'f_rot': f_rot_b,
        'diff': (S_base - ref_data[i]['S_2PT']) if S_base else None,
    })
    renorm_results.append({
        'id': sid, 'T': ref_data[i]['T'], 'rho': ref_data[i]['rho'],
        'S': S_renorm, 'f_tr': f_tr_r, 'f_rot': f_rot_r,
        'diff': (S_renorm - ref_data[i]['S_2PT']) if S_renorm else None,
    })

# --- Plot 1: Entropy vs Density ---
fig, ax1 = plt.subplots(figsize=(14, 6))

# Filter to only points where we have Py2PT results
has_result = [i for i in range(n) if base_results[i]['S'] is not None]
ref_rho = [ref_data[i]['rho'] for i in has_result]
ref_S = [ref_data[i]['S_2PT'] for i in has_result]
ax1.plot(ref_rho, ref_S, 'o-', label='Reference (S(2PT))', color='blue', markersize=8, linewidth=2)

base_rho = [d['rho'] for d in base_results if d['S'] is not None]
base_S = [d['S'] for d in base_results if d['S'] is not None]
ax1.plot(base_rho, base_S, 's--', label='Py2PT (baseline)', color='red', markersize=6, linewidth=1.5)

renorm_rho = [d['rho'] for d in renorm_results if d['S'] is not None]
renorm_S = [d['S'] for d in renorm_results if d['S'] is not None]
ax1.plot(renorm_rho, renorm_S, 'D--', label='Py2PT (renormalize: before_f)', color='green', markersize=6, linewidth=1.5)

ax1.set_xlabel('Density (g/cm³)', fontsize=13)
ax1.set_ylabel('Entropy S(2PT) (J/mol·K)', fontsize=13)
ax1.set_title('Entropy Comparison', fontsize=14)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{BASE}/entropy_comparison_density.png", dpi=150)
print("Saved entropy_comparison_density.png")

# --- Plot 2: Entropy vs Temperature ---
fig, ax2 = plt.subplots(figsize=(14, 6))
ref_T = [ref_data[i]['T'] for i in has_result]
ax2.plot(ref_T, ref_S, 'o-', label='Reference (S(2PT))', color='blue', markersize=8, linewidth=2)
ax2.plot(ref_T, base_S, 's--', label='Py2PT (baseline)', color='red', markersize=6, linewidth=1.5)
ax2.plot(ref_T, renorm_S, 'D--', label='Py2PT (renormalize)', color='green', markersize=6, linewidth=1.5)
ax2.set_xlabel('Temperature (K)', fontsize=13)
ax2.set_ylabel('Entropy S(2PT) (J/mol·K)', fontsize=13)
ax2.set_title('Entropy vs Temperature', fontsize=14)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{BASE}/entropy_comparison_temp.png", dpi=150)
print("Saved entropy_comparison_temp.png")

# --- Plot 3: Fluidicity vs Temperature ---
fig, ax3 = plt.subplots(figsize=(14, 6))
ref_f_tr = [ref_data[i]['f_tr'] for i in has_result]
ref_f_rot = [ref_data[i]['f_rot'] for i in has_result]
ax3.plot(ref_T, ref_f_tr, 'o-', label='Reference f_tr', color='blue', markersize=8, linewidth=2)
ax3.plot(ref_T, ref_f_rot, 's-', label='Reference f_rot', color='purple', markersize=8, linewidth=2)

ax3.plot(ref_T, [d['f_tr'] for d in base_results if d['f_tr'] is not None], 's--', label='Py2PT f_tr (baseline)', color='red', markersize=6, linewidth=1.5)
ax3.plot(ref_T, [d['f_rot'] for d in base_results if d['f_rot'] is not None], 'd--', label='Py2PT f_rot (baseline)', color='orange', markersize=6, linewidth=1.5)
ax3.plot(ref_T, [d['f_tr'] for d in renorm_results if d['f_tr'] is not None], 's--', label='Py2PT f_tr (renormalize)', color='green', alpha=0.7, linewidth=1.5)
ax3.plot(ref_T, [d['f_rot'] for d in renorm_results if d['f_rot'] is not None], 'd--', label='Py2PT f_rot (renormalize)', color='brown', alpha=0.7, linewidth=1.5)

ax3.set_xlabel('Temperature (K)', fontsize=13)
ax3.set_ylabel('Fluidicity', fontsize=13)
ax3.set_title('Fluidicity Comparison', fontsize=14)
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{BASE}/fluidicity_comparison.png", dpi=150)
print("Saved fluidicity_comparison.png")

# --- Print table ---
print(f"\n{'SP':>4} {'T (K)':>8} {'ρ':>10} | {'S_ref':>8} {'S_base':>8} {'S_renorm':>8} | {'Δ_base':>8} {'Δ_renorm':>8}")
print("-" * 95)
for i in range(n):
    T = ref_data[i]['T']
    rho = ref_data[i]['rho']
    S_ref = ref_data[i]['S_2PT']
    b = base_results[i]
    r = renorm_results[i]
    S_base_str = f"{b['S']:.2f}" if b['S'] is not None else "N/A"
    S_renorm_str = f"{r['S']:.2f}" if r['S'] is not None else "N/A"
    d_base = f"{b['diff']:+.2f}" if b['diff'] is not None else "N/A"
    d_renorm = f"{r['diff']:+.2f}" if r['diff'] is not None else "N/A"
    print(f"{b['id']:>4} {T:>8.2f} {rho:>10.6f} | {S_ref:>8.2f} {S_base_str:>8} {S_renorm_str:>8} | {d_base:>8} {d_renorm:>8}")

# --- Summary statistics ---
valid = [b for b in base_results if b['diff'] is not None]
if valid:
    avg_diff_base = sum(b['diff'] for b in valid) / len(valid)
    avg_diff_renorm = sum(r['diff'] for r in renorm_results if r['diff'] is not None) / len([r for r in renorm_results if r['diff'] is not None])
    print(f"\nBaseline:   avg Δ = {avg_diff_base:+.2f} J/mol·K ({len(valid)} points)")
    valid_r = [r for r in renorm_results if r['diff'] is not None]
    if valid_r:
        print(f"Renormalize: avg Δ = {avg_diff_renorm:+.2f} J/mol·K ({len(valid_r)} points)")
