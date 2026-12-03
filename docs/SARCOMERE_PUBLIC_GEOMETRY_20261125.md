# Public-data geometry pilot for sarcomere modeling (2026-11-25)

## Purpose

Test whether openly released cardiac Z-disc geometry can provide a physically scaled prior for local Z-disc adjacency, without using new physician annotations. This is a research-only analysis. It does not replace the project's Z-line detector or production SarcGraph output.

## Public source and provenance

- Murray et al., *Cardiac myofibril networks induce shear stress*, 2026. The study reports 1,138 Z-disc instances from sheep cardiac SBF-EM regions; see the [paper](https://www.nature.com/articles/s41540-026-00696-1).
- Source code: [CellSMB/CardiacMyofibrilsInduceShearStress](https://github.com/CellSMB/CardiacMyofibrilsInduceShearStress), commit `035d08c4e5114a32b9706cf414cf97d9abfc55a5`.
- Dataset DOI: [10.26188/31883983](https://doi.org/10.26188/31883983).
- The local analysis uses the upstream `rot_norm_whole.csv` instance summary. There is a **10x scale discrepancy in the source**: morphology and mesh code set `PIXX/PIXY/PIXZ = 11/11/50` nm, while the paper's methods and `_angHist.py` use `0.11/0.11/0.50` um. The former is more consistent with the reported 6,000 x 6,000 x 359-voxel block containing cardiomyocytes of tens of microns, but that is an inference, not a resolved calibration. The CSV SHA-256 is `3afaae6feef2f17fb4f5a86143bae7222f7131ebaec8f36de7c5e208325b8bd6`.
- The official [Figshare item API](https://api.figshare.com/v2/articles/31883983) lists 18 segmentation arrays. A range read of `seg_0.npy` verified the NPY header as `(1000, 1000, 100)`, `uint16`; the file is 200,000,128 bytes. Because the download stream was only about 20 KB/s, no complete array was retained locally. The pilot therefore used the checked-in geometry table, not those arrays. The paper states that raw microscopy is available upon request; the instance table has no manually labeled adjacency.

## Method

1. Convert each published instance centroid into microns using the source voxel spacing.
2. Canonicalize the sign of PCA normals, since eigenvector direction is sign-ambiguous.
3. For each Z-disc pair, measure projected separation along both normals, lateral offset, and normal angle.
4. Generate local mutual-nearest proposals over a deterministic sweep of 48 hand-specified geometry settings: axial range 2.4-3.6 um, lateral range 0.3-1.0 um, and normal-angle limits 10-30 degrees.
5. Report edge support as the fraction of settings that propose an edge. Support is a sensitivity/stability statistic, **not** a calibrated probability or accuracy. The >=0.75 tier is a convenient conservative reporting tier, not a learned threshold.

The proposal graph is intentionally local. A union over settings may create branching; this pilot does not solve global myofibril tracking, gaps, or competing paths.

## Cross-check against the project's 2D development candidates

The eight currently packaged development images were visually checked at their scale-bar labels: `dev00`, `dev01`, and `dev03`-`dev07` show 2 um; `dev02` shows 1 um. The horizontal bars measured 286 px for the 2-um images and 238 px for the 1-um image. This is an image-specific calibration; the detector's default 1-um assumption would be wrong for seven of these eight images.

Applying those calibrations to the already generated 2D candidate-pair tables gives median candidate lengths of 0.56-1.57 um across cases (case medians in `development_local_spacing_audit.csv`, pooled median about 1.42 um), versus 2.55 um for the public 3D geometry-stable proposals under the 11/11/50-nm interpretation. These are **not equivalent samples**: local edges are unverified 2D candidates and public edges are unverified 3D geometric proposals. The difference is a transfer warning, not evidence that either method is right or wrong. Do not impose the public median as a hard local link length.

## Second public-data audit: paired SBF-SEM sample

The [CellSMB cardiac SBF-SEM segmenter repository](https://github.com/CellSMB/sbfsem-cardiac-cell-segmenter-v1) contains an 11-slice raw sample and binary cell1/cell2 masks for myofibrils and mitochondria (cell1 also has nucleus). The repository README says the raw substack is binned to 100 nm and the algorithmic masks are a separate output; high-resolution full data requires contacting the authors. This is a same-domain public example for coarse semantic-region transfer, but it contains no Z-disc labels and no instance-level myofibril IDs.

Local audit: raw TIFF `11x466x2156 uint16`; cell1 myofibril mask `11x932x4312 uint8` with values `{0,255}` (2x spatial sampling relative to raw). The foreground fraction is 19.4%. Across slices, the 4-connected 2D component count ranges from 3,791 to 4,300; in 3D 6-connectivity, the largest component contains 96.4% of all foreground voxels. This indicates the sample mask is not a usable instance map: it is very fragmented per slice but nearly one merged foreground object in 3D. These counts describe the released algorithmic mask, not true biological topology.

## Results

| Assumed voxel scale | Support threshold | Candidate edges | Linked nodes | Isolated nodes | Nontrivial components | Largest component |
|---|---:|---:|---:|---:|---:|---:|
| 0.011/0.011/0.050 um (core constants) | 0.50 | 502 | 732 | 406 | 230 | 13 |
| 0.011/0.011/0.050 um (core constants) | 0.75 | 281 | 447 | 691 | 166 | 8 |
| 0.011/0.011/0.050 um (core constants) | 0.90 | 17 | 30 | 1,108 | 13 | 4 |
| 0.11/0.11/0.50 um (paper/plot script) | 0.50-0.90 | 0 | 0 | 1,138 | 0 | 0 |

Under the core-code scale assumption, the >=0.75 tier has median projected separation 2.547 um and median maximum lateral offset 0.209 um. Under the 10x alternative, no candidate survives the current physical thresholds. Thus the adjacency result is conditional on resolving the scale discrepancy; neither run is evidence of link accuracy. Even under the core-code assumption, the largest component has only 8 nodes and 691 instances are isolated, so the method does not reconstruct long myofibrils.

## Outputs

Generated under `outputs/research/public_sarcomere_geometry_consensus_20261125_v4/` (core-code scale assumption), and `outputs/research/public_sarcomere_geometry_scale_sensitivity_20261125_v2/` (10x alternative):

- `public_zdisc_nodes.csv`: source instance IDs, scaled centers, normals, and instance fields.
- `candidate_edges.csv`: all pairs proposed in at least one setting, with source IDs and support.
- `stable_candidate_edges.csv`: proposals with support >=0.75.
- `support_threshold_graph_stats.csv`: connectivity diagnostics at support thresholds 0.50, 0.75, 0.90.
- `summary.json`: source hashes, parameter sweep, counts, and limitations.
- `public_zdisc_geometry_consensus.png`: spatial proposals and sensitivity distribution.
- `development_scale_labels.csv`: image-specific scale-bar labels visually checked from the eight local development images.
- `development_local_spacing_audit.csv` and `scale_bar_review.jpg`: calibrated lengths for the existing local 2D candidate pairs and the visual scale-bar review sheet.
- `outputs/research/public_sbfsem_sample_20261125/`: fetched public sample zip, extracted paired TIFFs, `audit_v2.json`, and an overlay preview.

Reproduce from the repository root:

```powershell
python -m py_compile tools/public_sarcomere_geometry.py tools/analyze_public_sarcomere_geometry.py tools/audit_public_local_spacing.py tools/audit_public_sbfsem_sample.py tools/test_public_sarcomere_geometry.py
python -m unittest discover -s tools -p test_public_sarcomere_geometry.py -v
python tools/analyze_public_sarcomere_geometry.py --csv outputs/research/public_cardio_myofibril_shear_20261125/_csv/rot_norm_whole.csv --output outputs/research/public_sarcomere_geometry_consensus_20261125_v4 --voxel-size-um 0.011 0.011 0.050
python tools/analyze_public_sarcomere_geometry.py --csv outputs/research/public_cardio_myofibril_shear_20261125/_csv/rot_norm_whole.csv --output outputs/research/public_sarcomere_geometry_scale_sensitivity_20261125_v2 --voxel-size-um 0.11 0.11 0.50
python tools/audit_public_local_spacing.py --development-root outputs/research/sarcgraph_development_inputs --candidate-root outputs/research/sarcgraph_texture_development_v2 --scale-labels outputs/research/public_sarcomere_geometry_consensus_20261125_v4/development_scale_labels.csv --public-edges outputs/research/public_sarcomere_geometry_consensus_20261125_v4/stable_candidate_edges.csv --output outputs/research/public_sarcomere_geometry_consensus_20261125_v4/development_local_spacing_audit.csv
python tools/audit_public_sbfsem_sample.py --root outputs/research/public_sbfsem_sample_20261125/extracted/sbfsem-cardiac-cell-segmenter-master --output outputs/research/public_sbfsem_sample_20261125/audit_v2.json
```

Output directories/files must not already exist. Python dependencies used are NumPy, pandas, Matplotlib, Pillow, and SciPy.

## What this establishes and does not establish

Established: the published 3D geometry can be converted to physical units and used to produce a reproducible set of locally stable adjacency candidates; the small synthetic tests check periodic-chain linking, clear parallel-bundle separation, and invalid-input rejection.

Not established: anatomical correctness of any candidate edge, transfer from sheep SBF-EM to human cardiomyopathy TEM, complete myofibril identity, improved image segmentation, or a reliable end-to-end sarcomere reconstruction. No image-model training was performed and no production masks or checkpoints were changed. The existing project development images and weak labels have previously informed development, so they cannot serve as independent validation.

## Recommended next research step

Use this as a **bounded physical prior**, not as truth: on the existing 2D development pipeline, retain the original image-derived Z candidates and compare the current graph with a research-only candidate scorer that combines calibrated pixel scale, tangent/normal continuity, intervening-Z checks, and myofibril-region support. Preserve uncertain alternatives rather than forcing a single path. Evaluate fragmentation, cross-bundle links, and sensitivity on all available cases, while labeling the results development-only. A claim of reliability still requires a genuinely independent source with paired images and relation/instance ground truth; public geometry summaries alone cannot provide that.
