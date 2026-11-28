# MetricReplay

[简体中文](README.zh-CN.md)

**Find the fewest scoring-rule changes that reverse the ranking of two anomaly detectors.** MetricReplay keeps both models’ saved pixel-level predictions and the ground-truth masks fixed. It recomputes AU-PRO with valid combinations of two scoring protocols and reports the smallest set of substitutions that changes which model leads. The JSON report can be verified by replaying the audit. An optional standalone HTML report shows the scores and curves.

## Run the demo

From the repository root with Python 3.10 or later, run the following commands.

```sh
python -m pip install .
metricreplay audit examples/joint_flip/study.json --json report.json --html report.html
metricreplay verify examples/joint_flip/study.json report.json
```

The included analytic fixture has two images, four defect regions, and 100 background pixels. Changing either rule alone preserves A’s lead. Changing both reverses it. Open the [demo report](examples/joint_flip/report.html) to see the audit.

| Rules substituted from the target protocol | Model A | Model B |
| --- | ---: | ---: |
| None | **0.89166667** | 0.50000000 |
| False-positive rate limit from 0.30 to 0.05 | **0.60000000** | 0.25000000 |
| Region weighting changes to equal weight per defective image | **0.81666667** | 0.66666667 |
| Both rules | 0.40000000 | **0.50000000** |

The example uses synthetic score maps with known answers. Its motivation is a historical anomaly-detection result. Anomalib issue #3718 reports that EfficientAD-M and PatchCore swapped ranks in MVTec AD’s `bottle` category when the same maps and masks were scored by two implementations of AU-PRO. That comparison used a separate 13.5 GB archive, and the issue does not attach the exact reproduction scripts. [Reported historical comparison](https://github.com/open-edge-platform/anomalib/issues/3718) · [Published score maps](https://zenodo.org/records/10523601)

## Audit your own predictions

Feed the tool per-pixel anomaly scores from two model runs on the same test images. Use aligned binary masks, with `1` for a defect pixel and `0` for background. The score maps and masks may have different resolutions if they cover the same complete frame. The `full_frame` geometry declaration means you have already accounted for any cropping, padding, or coordinate transforms before packaging the inputs.

### Package individual arrays

Save each score map and mask as a two-dimensional `.npy` array. In the CSV, give every sample a unique ID, set the category for the category-average calculation, and specify paths relative to the CSV.

```csv
id,category,mask,left,right
bottle-000,bottle,masks/bottle-000.npy,model-a/bottle-000.npy,model-b/bottle-000.npy
```

```sh
metricreplay pack samples.csv study_dir --name NAME --left-label A --right-label B
```

Choose a new output directory for `pack`. In `study_dir/study.json`, set `baseline` and `target` to the two protocols you want to compare, then run `metricreplay audit` on that study. Include the normal and defective test images used in your evaluation.

### Use existing NPZ files

Keep one `.npz` archive for each model and one for the masks. The archive keys must match the sample IDs in `samples` exactly. Mask arrays must be binary, and larger finite score values indicate more anomalous pixels. Relative paths resolve from the study JSON file. To try this manifest with the bundled arrays, save it as `examples/joint_flip/study-npz.json` and run `metricreplay audit examples/joint_flip/study-npz.json`.

```json
{
  "schema_version": 1,
  "name": "Two rules change the winner",
  "models": {"A": "a.npz", "B": "b.npz"},
  "masks": "masks.npz",
  "samples": {"one-defect": "fixture", "three-defects": "fixture"},
  "geometry": "full_frame",
  "baseline": {
    "resize": "bilinear",
    "connectivity": 4,
    "region_weighting": "region",
    "fpr_limit": 0.30,
    "interpolation": "linear"
  },
  "target": {
    "resize": "bilinear",
    "connectivity": 4,
    "region_weighting": "image",
    "fpr_limit": 0.05,
    "interpolation": "linear"
  }
}
```

| Rule | Available values and effect |
| --- | --- |
| `resize` | `nearest` or `bilinear` resamples a full-frame score map to mask size. |
| `connectivity` | `4` or `8` defines the ground-truth connected components. |
| `region_weighting` | `region` gives all regions equal weight. `image` gives all defective images equal weight and splits each image’s weight equally across its regions. |
| `fpr_limit` | A number in `(0, 1]` limits the background false-positive rate over which the area is computed. |
| `interpolation` | `linear` connects consecutive curve points. `step` integrates the left-endpoint value between them. |

Each category pools all of its background pixels to measure false positives. The evaluator represents score-map values as `float64`. It accepts integer and extended-precision floating-point arrays when every value can be converted to `float64` without loss. It sweeps distinct score thresholds, so equal-score pixels enter together. It divides the integrated per-region overlap by the FPR limit. The final score is the equal-weight mean of category scores. Every category needs background pixels and defect regions.

The optional `forbidden` field is a list of partial rule objects. Each object excludes combinations matching all the fields it specifies. Both endpoint protocols must be allowed. The optional absolute `margin` defaults to `1e-9`. The audit preserves the decimal value written in the study and counts differences at or below it as ties. It recomputes overall and category gaps near this boundary with exact rational arithmetic before deciding the ranking. The HTML report uses those ranking decisions. Displayed scores may round to the same value even when a tiny gap separates them. If the numeric `study.margin` in the JSON receipt rounds the original decimal, `study.margin_decimal` records the exact value as text.

## Read the audit

The search varies fields on which the two protocols differ and uses only the values supplied by those protocols. A minimum applies to that finite set of allowed combinations, for these predictions and masks. The report records all tested combinations and all equally small sets of rules that reverse the ranking. A baseline tie is reported separately. Keep the study and NPZ archives with your JSON report. `verify` recomputes the results and verifies the input hashes and recorded NumPy and SciPy versions.

Run `audit` without output flags to print the full JSON report. Use `--fail-on-flip` when checking that a change to the evaluation rules leaves the ranking intact in CI. Exit status `0` means the requested operation completed. Status `1` means the requested flip check found a reversal or verification found a mismatch. Status `2` means an input, runtime, or output error.

## Development

```sh
python -m pip install .
python -m unittest discover -s tests -v
```

See the [prior art audit](docs/PRIOR_ART.md) for the public projects and research reviewed. The project’s contribution is the runnable audit workflow and its minimum-cardinality check. [MIT license](LICENSE)
