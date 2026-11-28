# Prior art audit / 原创性核对

**Search date / 检索日期** 2026-11-28

The public papers, repositories, and package documentation reviewed for this release did not reveal an exact match for the workflow below. This supports a claim about the independently developed software workflow. The search cannot establish priority, and the project makes no claim to a new metric or search algorithm.

本次核对覆盖了可检索的公开论文、源码仓库和包文档，未找到完整实现下述流程的同类项目。可主张的差异在于独立实现的审计流程。公开检索无法证明全球首创，项目也不主张发明了新的指标或搜索算法。

## What we checked / 核对范围

The target workflow holds two models’ saved anomaly score maps and the aligned ground-truth masks fixed. Starting from a baseline and target scoring protocol, it tests valid hybrids made by substituting declared rules from the target. It finds a strictly reversed model ordering with the fewest rule substitutions and gives a configuration that reproduces the reversal, together with evidence that rules out every smaller valid combination in the declared search space.

目标流程固定两组模型已保存的异常分数图和对齐的真值掩码。从基准和目标两套评分协议出发，组合替换声明的规则，找出使两模型严格反转所需的最少替换项。输出可复跑的协议，以及在声明的搜索空间内排除所有更小合法组合的证据。

## Closest public work / 最接近的已有工作

| Work | Verified overlap | Scope of the finding |
| --- | --- | --- |
| [Anomalib issue #3718](https://github.com/open-edge-platform/anomalib/issues/3718) | The reporter compared identical saved inputs under MVTec’s reference evaluator and anomalib v1.1.1 and documented a ranking reversal on `bottle`. | This historical reproduction diagnoses a specific scoring implementation difference. The issue does not describe a reusable minimum-cardinality search over valid mixed protocols. |
| [AUPIMO](https://github.com/jpcbertoldo/aupimo/blob/main/README.md) and [Industrial Anomaly Detection Benchmark](https://github.com/CJR1-eng/industrial-anomaly-detection-benchmark) | AUPIMO provides saved anomaly maps and scripts to recompute benchmark metrics. The industrial benchmark freezes and hashes maps when comparing aggregation rules. | Both establish fixed-map rescoring as prior art. The reviewed materials do not describe searching interacting rule substitutions for a minimum-size ranking-flip witness. |
| [MIRTO, §2.7](https://arxiv.org/html/2610.02136v1#S2.SS7) and [§3.2](https://arxiv.org/html/2610.02136v1#S3.SS2) | The brain MRI anomaly segmentation study evaluates combinations of protocol choices, measures pairwise ranking reversals, and attributes variance to axes and interactions. | This is the closest methodological overlap. The study reports flip shares, variance shares, and order agreement. The paper does not describe computing the fewest substitutions from a named baseline and emitting a replay configuration with a minimum-cardinality check. The [linked repository](https://github.com/soumickmj/MIRTO) was a placeholder at review time. |
| [EvalAnchor](https://pypi.org/project/evalanchor/) and [RankShift](https://arxiv.org/abs/2611.10679) | EvalAnchor compares rankings across models, datasets, and metrics in zero-shot multi-label classification. RankShift studies ranking instability across document-parsing benchmark dimensions. | Both establish systematic ranking-instability analysis. Their public descriptions and reviewed materials do not describe finding the smallest joint substitution of evaluator rules on aligned anomaly score maps. |
| [TRACE](https://arxiv.org/abs/2610.11678) | TRACE applies controlled interventions and rescores fixed agent trajectories to diagnose verifier effects. | Controlled replay and separation of scoring from model behavior have prior art. TRACE addresses paired interventions in agent evaluation. |
| [Multiverse analysis](https://doi.org/10.1177/1745691616658637), [decision-analysis sensitivity](https://doi.org/10.1111/j.1540-5915.1997.tb01306.x), and [delta debugging](https://www.st.cs.uni-saarland.de/publications/files/zeller-tse-2002.pdf) | Multiverse analysis examines alternative specifications. Decision-analysis work studies how changes in criterion weights or alternative scores affect rankings. Classical `ddmin` reduces failure-inducing inputs to a 1-minimal case. | These are established techniques. Checking every feasible smaller combination within a finite domain can establish an exact minimum cardinality. A 1-minimal result only establishes that deleting any one selected change loses the tested outcome. |

最接近的方法先例是 MIRTO。它已经把多项评测规则组合起来，计算排名反转比例，并评估规则及其交互对分数方差的贡献。本项目的核对重点是更具体的输出，即从给定基准协议出发，找出触发反转所需的最少替换项，同时提供可重跑的协议和排除更小组合的证据。

## Interpreting a result / 如何理解结论

Minimum cardinality is relative to the fixed input data, the declared rule substitutions, the feasible combinations, and the configured tie tolerance. Only a lead in the opposite direction beyond the tolerance qualifies. Ruling out a smaller witness requires completed evaluations of the smaller feasible combinations. A verified witness shows the effect of an intervention on this fixed evaluation.

最小性只针对固定输入、声明的替换规则、合法组合与平局容差。平局不算严格反转。运行失败或未经检查的组合不能作为排除更小解的证据。反转结果说明具体规则对这次固定评测的影响。

## Search record / 检索记录

Searches combined `rank reversal`, `ranking flip`, `evaluation protocol`, `fixed predictions`, `anomaly score maps`, `AU-PRO`, `minimum subset`, `minimum-cardinality`, `counterfactual`, `multiverse`, and `delta debugging`. Example queries included `"rank reversal" "minimum subset" "evaluation" machine learning metrics benchmark counterfactual`, `"ranking reversal" "evaluation protocol" "multiverse" machine learning benchmark leaderboard search counterfactual`, and `"AU-PRO" "ranking" "sensitivity" "evaluation" anomaly benchmarks evaluator settings`. The work linked above was inspected directly. This was a targeted search of public results, so unindexed or private implementations are outside its coverage.
