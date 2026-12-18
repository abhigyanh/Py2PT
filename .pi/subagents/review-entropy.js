// Review all four audit reports and produce a consolidated fix proposal
const reports = [
  await runs.fetch("entropy-audit"),
  await runs.fetch("energy-audit"),
  await runs.fetch("spectrum-audit"),
  await runs.fetch("fluidicity-audit"),
];

const auditText = reports.map(r => `## ${r.key}\n${r.output}`).join('\n');

const review = await runs.run("consolidated-review", {
  label: "Consolidate audits and propose fix",
  cwd: "/home/abhi/Projects/Py2PT",
  agent: "worker",
  task: `Review all four audit reports and propose a concrete fix for the rotational entropy discrepancy.

CONTEXT:
- S_rot = 13.88 vs reference 12.03 J/(mol·K) for SPC 25°C (overestimate by ~1.5%)
- S_tr matches (53.13 vs 53.05)
- Paper: Lin et al. J. Phys. Chem. B 2010, 114, 8194-8197

READ THE FOUR AUDIT REPORTS ABOVE (${auditText.length} chars).

TASKS:
1. Identify the SINGLE most impactful discrepancy across all four audits.
2. Trace the exact code path from input (f_rot, DoS spectrum) to output (S_rot).
3. Compute what the corrected formula would give (estimate).
4. Write a minimal patch that fixes the issue.

DELIVERABLE: Write to /tmp/pi-document-screenshot-FynSCn/consolidated-fix.md with:
- Root cause (one paragraph)
- Exact file + line numbers of the buggy code
- The paper equation number that the code violates
- The corrected code (diff format)
- Expected S_rot after fix (numerical estimate)
- Confidence level: high/medium/low with justification`
});

return review.output;
