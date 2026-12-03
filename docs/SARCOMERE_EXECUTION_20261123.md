# Sarcomere Reconstruction Execution Plan - 2026-11-23

## Goal and Evidence Boundary

Build inspectable, region-constrained sarcomere sequences from cardiac TEM.
Preserve full Z boundaries separately from local trajectory contacts. Two adjacent
Z boundaries define a candidate sarcomere; continuations across a shared Z are
NOT extra sarcomeres. A myofibril is not the same as an entire muscle fiber.

The user requests substantial progress today and recurring implementation work.
Completion today is a target, not a guarantee of anatomical reliability.
Existing development cases have no independently verified complete region/edge
ground truth. Synthetic tests and longer chains cannot establish clinical accuracy.

## Acceptance Gates

1. Engineering: deterministic tests, reproducible commands, fresh output paths,
   immutable source graph/masks and input SHA-256, explicit solver status.
2. Structural: no cross-region accepted edges, same-Z sarcomere edges, branching,
   cycles, or nonadjacent repeated Z identities. Preserve unsupported/ambiguous
   candidates as rejected or review-needed rather than filling arbitrary gaps.
3. Matched development comparison: same inputs, all dev00-dev07 including failures,
   baseline vs official upstream algorithm vs constrained optimizer. Track coverage,
   rejected candidates, sequence lengths, invalidities and overlays. These are
   diagnostics, NOT anatomical accuracy metrics.
4. Anatomical validation: independently review valid Z identities, adjacent-Z links,
   same-myofibril membership and omissions on frozen regions. Report precision,
   recall and denominators only where labels establish them. Target >=95% reviewed
   link precision and >=80% recall on exhaustively reviewed regions, with case-level
   counts and uncertainty. These are proposed engineering acceptance targets, not
   achieved results or clinical standards. If no such annotations exist, this gate
   remains UNVERIFIED. Do not fabricate labels from model agreement.
5. Measurement: micrometer lengths only for accepted scale calibrations; sequence
   graph links are not automatically valid clinical measurements or alpha angles.

## Workstreams

### A. Freeze and Audit (local)
- [x] Inspect dirty worktree and preserve unrelated changes.
- [x] Locate 8 development inputs, region pilot and prior graphs.
- [x] Freeze source paths/hashes and structural baseline diagnostic table.
- Done: comparison manifest explicitly identifies cached segmentation vs new inference.

### B. Official SarcAsM Research Baseline (local CPU)
- [x] Download pinned upstream algorithm + license into ignored research cache.
- [x] Run its unchanged grow_line core through a narrow, audited adapter.
- [x] Map existing adjacent-Z edge midpoints, lengths and orientations to upstream
      input conventions; document artificial pixel units, do not assert clinical scale.
- [x] Report lack of region constraints and any ambiguous/cross-region links.
- Dependencies: existing graph edges and upstream availability.
- Validation: import/source hash, synthetic orientation/spacing checks and real overlays.
- Done: actual executable official baseline, not just a reimplementation called SarcAsM.
- License: academic/noncommercial restrictions and patent notice apply. No third-party
  source copied into deployable tools, no assertion that hospital deployment is licensed.

### C. Region-Constrained Sequence Optimization (local CPU)
- [x] Independently implement candidate selection with direction/spacing context,
      node/side capacities, crossing/cycle/repeated-Z safeguards and abstention.
- [x] Unit tests for straight chains, sign flips, ambiguity and topology failures.
- [x] Compare against baseline on all available development cases.
- Files: new tools/sarcomere_sequence_optimizer.py and focused tests; benchmark adapter.
- Done: tested candidate graph and per-decision audit; not a claim of anatomical success.

### D. Improve Continuous Region Evidence (resource-gated)
- [x] Inspect local/remote compute availability without terminating other tasks.
- [x] Verify compatible SAM backend + micro-SAM checkpoint and run a bounded
      prompted-region pilot in an isolated environment, or record exact blocker.
- [x] Review both prompt rounds; do not promote masks based on model scores.
- [ ] If useful, curate correction targets before training a target-domain region head.
- Server training only after memory/device/license/data prerequisites are verified.
- Do not upload private TEM to external VLM services. VLM is optional prompt/review
  assistance, not geometric truth; EM mito checkpoints are not myofibril specialists.

### E. Validation and Delivery
- [x] Run 59 regression tests and source-mutation/topology checks.
- [x] Export old / new / upstream overlays, summary CSV/JSON and blank review queue.
- [x] Export 31 balanced added / removed / ambiguous edge crops with existing Z annotations.
- [ ] Independently review anatomical correctness; cropped examples alone are not labels.
- [x] Record failures and next action; retain a human review queue.
- [x] Write reproduction commands and first-round report; reliability remains unverified.
- No long training rerun required merely to improve graph selection.
- No automatic Git commit/push or upload of private artifacts in this round.

## Coordination and Resource Rules

- Lead: upstream adapter, comparison, image review, final scientific judgment.
- Scoped worker: new independent optimizer and its tests only.
- Recurring thread task: continue one bounded next step every 45 minutes today,
  ending at 23:59 Asia/Shanghai. Inspect active work before starting another run.
- Avoid concurrent memory-heavy Python/GPU tasks; prior multi-process sweeps OOMed.
- Never overwrite old outputs or call an unfinished job completed.

## Sources

- https://github.com/danihae/SarcAsM (upstream HEAD inspected:
  49c8d5bfc25eb029274bab35305efaec2d3c2eda)
- https://sarcasm.readthedocs.io/en/latest/_modules/sarcasm/structure_modules/myofibril_analysis.html
- https://github.com/danihae/SarcAsM/blob/main/LICENSE
- https://github.com/computational-cell-analytics/micro-sam
- https://zenodo.org/records/11117495 (EM mitochondria/nuclei, not myofibril GT)

## Progress Log

- 2026-11-23: plan created; dirty work preserved; local NumPy/SciPy/NetworkX/
  scikit-image runtime verified; recurring thread task created (automation-2).
  No reliability claim, new foundation-model inference or training result yet.
- 2026-11-23 10:39 Asia/Shanghai: eight-case source-verified comparison finished.
  New dense-region routing + grid-attachment normalization + constrained MILP:
  99 -> 124 candidate edges; dev04/dev05 longest distinct-Z sequence 5 -> 8.
  No anatomical improvement established. dev02 still has no candidates.
  Official upstream core executed on all8, 28 overlapping candidate lines.
  Two CPU EM prompt rounds finished on the server and were pulled locally;
  masks not promoted. Existing annotated-Z centerline coverage at8px is79.71% pooled.
  55 tests passed. See SARCOMERE_PROGRESS_20261123.md for evidence and next priorities.
- Follow-up peer review found unsupported attachment segments in v2/v3 and
  mutable-original reuse. Both fixed with complete-polyline owner sampling and
  complete hashed snapshots. Final v4:99 ->113 candidates, dev04 longest Z5 ->7;
  dev05 is5 ->5, not8. Off-predicted-owner paths8 ->0; still NOT anatomical accuracy.
  v4 replaces the interim124-edge/8-Z claims.59 tests pass; missing-original
  snapshot reuse smoke test matches the frozen candidate file exactly.
- Portable server run finished in an isolated research directory. All32 comparison
  rows agree with local v4 at1e-12 tolerance despite different SciPy/pandas/skimage
  versions.31 balanced edge-review crops exported; independent anatomical review
  remains open. Next scheduled runs should follow the progress note's next steps,
  not repeatedly count unchanged candidates. No shared GPU job was interrupted.
- Next bounded work completed: adjacent-Z-guided SAM prompt and box-expansion
  studies (111 proposals from5 distinct ROI targets/repeated conditions), none
  promoted. Found pixel-only400px cutoff mismatch across calibrated images.
  Exact-hash accepted OCR calibration available for5/8 cases: matched subset
  candidate paths78 ->81, dev02 zero ->3 local paths covering2 parent-Z pairs;
  four same-scale controls unchanged. Three needs_review cases skipped, no defaults.
  Main v4 stays unchanged.69 tests pass. See
  SARCOMERE_Z_GUIDED_SCALE_PROBE_20261123.md for inputs, caveats and next actions.
