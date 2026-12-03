# 长 Z 边界局部方向槽位可行性试验（2026-11-26）

## 要回答的问题

对象级 SarcGraph 的接触点退化为单个 Z 质心投影，无法表示同一条长 Z 上不同位置分别属于不同束段。本试验检查：在不把纹理轨迹当肌原纤维中心线的前提下，沿完整预测 Z 拟合线采样局部位置，邻近 TEM 纹理方向能否在同一父 Z 的不同区段，为不同 SarcGraph 候选邻居提供稳定、连续的软支持。

## 方法边界

- 只使用 8 张冻结开发图、对应同一版 Z 对象和 652 张预修剪候选池中的开发图邻居；没有重训或改动任何分割权重。
- 每 4 个缩放网格像素在完整 Z 线段上采样一个位置；在 Z 线两侧多个偏移处读取多尺度结构张量切线方向和相干度。
- 对每个采样点，以“该点至已有候选邻居的对象质心”方向和局部纹理切线计算软一致性；三种尺度分别排序。这里只寻找同一父 Z 上可能出现不同邻居支持的区段，不生成已接受的肌节边，也不把槽位命名为新的 Z 实例。
- 探索性筛选为：局部质量与最高方向分数均至少 0.1，最佳/次佳分差至少 0.05，且三个尺度的最佳邻居相同；要求至少 3 个连续采样点才称为持续区段。阈值未经独立校准。
- 没有使用周期作为硬条件：已有全图周期/相位审计覆盖很低，强行加入会制造缺失值偏差。也没有将任何纹理轨迹用作中心线。

## 结果

| 项目 | 结果 |
|---|---:|
| 开发图 | 8 |
| Z 边界采样位置 | 4,511 |
| 有对象级候选邻居的 Z | 625 |
| 三尺度局部方向最佳邻居一致的位置 | 2,842/4,511（63.0%）|
| 至少两个不同邻居在某处得到探索性支持的 Z | 71/625 |
| 两个不同邻居各自都具有至少 3 个连续支持位置的 Z | 10/625（1.6%）|

63% 的尺度一致率只说明结构张量尺度之间的排序一致，不代表真实束段。10 个持续多邻居假设是有界的小样本信号，尚不足以构建覆盖整图的可靠槽位图；绝大多数 Z 没有两个持续支持段，不能靠降低门槛把它们补出来。

原分辨率叠加图把完整父 Z（青色）、目标候选 Z（各色）和沿父 Z 采样位置发出的候选方向显示出来。目视抽查的 dev03/Z54 示例中，一个邻居是很短的预测片段，若干候选方向经过纹理复杂/非典型肌原纤维区域；这提醒了我们，**局部方向同意不等于同束身份或正确的相邻 Z**。图中的线均未核验。

- [dev03 / Z54 原分辨率局部假设图](/D:/work/fenge/outputs/research/sarcgraph_local_z_slot_support_dev8_20261126_v2/slot_hypothesis_visuals_final/dev03_z54_slot_hypotheses.jpg)
- [10 个持续多邻居假设清单](/D:/work/fenge/outputs/research/sarcgraph_local_z_slot_support_dev8_20261126_v2/slot_hypothesis_visuals_final/review_manifest.csv)
- [逐采样点方向支持字段](/D:/work/fenge/outputs/research/sarcgraph_local_z_slot_support_dev8_20261126_v2/local_z_slot_profiles.csv)
- 输入 SHA-256：同一结果目录的 `input_manifest.json`；源图 SHA-256 同时记录于 profile 结果的 `input_manifest.json`。

## 判断与阶段门

本轮说明“局部采样的方向先验能给不同邻居产生空间上不同的软支持”在少量 Z 上可运行；不说明这些位置属于不同肌原纤维，也不说明目标邻居正确。由于覆盖率低，当前还不适合把所有长 Z 自动切成槽位并批量链接。

| 阶段 | 状态 |
|---|---|
| Z 像素检测 | 未通过/未改变；仍用冻结预测 |
| 束段连续性 | 未通过/不可验证；结构张量不是束身份 |
| 长 Z 局部支持区 | 探索性原型；10/625 有两个持续邻居区段，未经人工确认 |
| 槽位到束段归属 | 未实现 |
| 同束相邻连接 | 未验证；未生成已接受边，缺少邻接真值 |
| 全图可靠序列 | 未达到 |

## 下一步

在对象级重排之上继续加特征没有意义。下一步只在这 10 个可视假设及其附近的反例上，做局部槽位候选的互选与端点复核：候选目标 Z 端也必须有连续的局部方向支持，连接在两端都应横交 Z 边界，并检查可用的局部周期/间距是否相容；对单端支持、短碎片目标、方向冲突或尺度未知一律弃权。先验证局部候选的图像合理性和跨尺度/扰动稳定性，再决定是否扩展到 652 张。由于目前没有人工关系标注，这一步仍只能建立候选优先级，不能校准准确率。

## 复现

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_pilot_sarcgraph_local_z_slot_support.py tools/test_render_sarcgraph_local_z_slot_hypotheses.py -v
python tools/pilot_sarcgraph_local_z_slot_support.py `
  --inputs outputs/research/sarcgraph_development_inputs `
  --candidates outputs/research/sarcgraph_preprune_candidates_652_20261126_v1/preprune_candidate_pool.csv `
  --z-objects outputs/research/sarcgraph_physical_constraints_652_20261126_v3/z_objects.csv `
  --output outputs/research/sarcgraph_local_z_slot_support_rerun
python tools/render_sarcgraph_local_z_slot_hypotheses.py `
  --inputs outputs/research/sarcgraph_development_inputs `
  --profiles outputs/research/sarcgraph_local_z_slot_support_rerun/local_z_slot_profiles.csv `
  --z-objects outputs/research/sarcgraph_physical_constraints_652_20261126_v3/z_objects.csv `
  --output outputs/research/sarcgraph_local_z_slot_visuals_rerun
```

## 双端互选与横交几何审计（2026-11-27）

针对上一节 10 个多槽位假设，只对已有 20 个 parent→candidate 邻居关系做只读审计。目标端也必须沿自己的 Z 边界出现至少 3 个连续采样点、跨尺度方向一致且互选回 parent，才算“双端支持”。随后用两端局部槽位中位点构成的线段，测量它与两条拟合 Z 边界方向的绝对余弦；探索性阈值 `<=0.65` 表示连接方向在两端都近似横交 Z。该几何阈值沿用既有探索条件，没有经过解剖标签校准。

| 审计项 | 结果 |
|---|---:|
| 单向 parent→target 关系 | 20 |
| 有持续双端互选支持的有向关系 | 6 |
| 去除正反重复后的互选 Z 对 | 4 |
| 去重后的槽位对组合 | 4 |
| 双端横交探索条件通过 | 1/4 |

唯一满足横交条件的是 dev03 的 Z54–Z51。图上这条线段横交两端拟合 Z 方向，但周围纹理复杂；只能说几何和双端纹理选择相容，不能据此断定两者属于同一肌原纤维或是正确相邻 Z。dev05 的 Z54–Z64 互选虽存在，但两端绝对余弦约 0.66/0.67，未通过探索阈值。其余互选也未通过。故本轮**没有接受任何肌节连接**，也没有扩大到 652 张或更改 SarcGraph 基线。

- [dev03 Z54–Z51 双端互选候选（未验证）](/D:/work/fenge/outputs/research/sarcgraph_two_ended_slot_reciprocity_dev8_20261126_v3/reciprocal_pair_visuals/dev03_Z54_to_Z51_pair00.jpg)
- [全部方向关系审计表](/D:/work/fenge/outputs/research/sarcgraph_two_ended_slot_reciprocity_dev8_20261126_v3/relation_audit.csv)
- [槽位坐标、距离及两端夹角审计表](/D:/work/fenge/outputs/research/sarcgraph_two_ended_slot_reciprocity_dev8_20261126_v3/slot_pair_audit.csv)
- 汇总与输入哈希位于同目录 `summary.json`、`input_manifest.json`；运行输出：`outputs/research/sarcgraph_two_ended_slot_reciprocity_dev8_20261126_v3/`。

这次实验只证明“互选 + 两端横交检查”能在小样本里压低候选数，**不构成准确率提升证据**。关系 ROI 仍未人工复核（0/16），不存在独立束段身份或邻接真值。Z 像素检测、全图肌束连续性、束段归属、邻接准确度和全图稳定性依然未过门；可靠完整肌节结构尚未实现。后续先做候选局部多尺度/小扰动稳定性审计，并继续将结果作为待核验图，不把这些阈值转成生物学判定。

本轮工具及测试：`tools/audit_sarcgraph_two_ended_slot_reciprocity.py`、`tools/test_audit_sarcgraph_two_ended_slot_reciprocity.py`（5 项测试通过）。复现命令：

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_audit_sarcgraph_two_ended_slot_reciprocity.py -v
python tools/audit_sarcgraph_two_ended_slot_reciprocity.py `
  --profiles outputs/research/sarcgraph_local_z_slot_support_dev8_20261126_v2/local_z_slot_profiles.csv `
  --review-manifest outputs/research/sarcgraph_local_z_slot_support_dev8_20261126_v2/slot_hypothesis_visuals_final/review_manifest.csv `
  --z-objects outputs/research/sarcgraph_physical_constraints_652_20261126_v3/z_objects.csv `
  --inputs outputs/research/sarcgraph_development_inputs `
  --output outputs/research/sarcgraph_two_ended_slot_reciprocity_rerun
```

## 局部槽位强度扰动稳定性（2026-11-27）

为检查方向槽位是否依赖某个偶然灰度，对上一轮 10 个 parent Z 及其候选邻居所在的 5 个病例、26 个 Z profile、278 个采样位置，固定几何和候选池，仅对图像做亮度×0.9、对比度×0.8/1.2、gamma 0.9/1.1 五种轻微扰动，并与原图 profile 对照。没有重训、没有移动边界、没有添加链接。阈值沿用未校准的试验阈值。

| 结果 | 观察 |
|---|---:|
| 五种扰动中，局部最佳邻居与原 profile 完全一致 | 4/5 种；对比度×1.2 为 99.28%（276/278）|
| 原图有持续单端支持的 20 个有向关系 | 各扰动为 19–20 个 |
| 双端互选、且每端连续支持的唯一 Z 对 | 4 对在全部 6 个版本（含原图）都出现；gamma 0.9 另出现 1 对，未跨扰动复现 |
| 双端横交 Z 的槽位对 | 1 对在全部 6 个版本中保持；仍只是几何/纹理一致候选 |

结果说明这些局部方向排序对轻微全图强度变化大体稳定，但这不是模型在真实采集差异下的鲁棒性，更不是解剖正确性。一个额外互选关系只在 gamma 0.9 下出现，显示持续 run/阈值的边界候选会跳变；稳定的 4 对也没有束段身份真值。唯一横交候选 dev03 Z54–Z51 在各扰动下保持，但依旧没有被“接受为连接”。因此这轮只通过了一个很窄的**强度扰动一致性检查**，连续束段、槽位归属、邻接准确率、全图稳定性仍未通过/不可验证；可靠完整肌节结构仍未实现。

- 逐位置 winner 与资格状态：[position_stability.csv](/D:/work/fenge/outputs/research/sarcgraph_slot_perturbation_stability_20261127_v3/position_stability.csv)
- 逐关系互选和横交结果：[relation_stability.csv](/D:/work/fenge/outputs/research/sarcgraph_slot_perturbation_stability_20261127_v3/relation_stability.csv)
- 汇总、定义和输入 SHA-256：同目录 `summary.json`、`input_manifest.json`。
- 工具/测试：`tools/audit_sarcgraph_slot_perturbation_stability.py`、`tools/test_audit_sarcgraph_slot_perturbation_stability.py`（3 项测试通过）。

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_audit_sarcgraph_slot_perturbation_stability.py -v
python tools/audit_sarcgraph_slot_perturbation_stability.py `
  --profiles outputs/research/sarcgraph_local_z_slot_support_dev8_20261126_v2/local_z_slot_profiles.csv `
  --review-manifest outputs/research/sarcgraph_local_z_slot_support_dev8_20261126_v2/slot_hypothesis_visuals_final/review_manifest.csv `
  --candidates outputs/research/sarcgraph_preprune_candidates_652_20261126_v1/preprune_candidate_pool.csv `
  --z-objects outputs/research/sarcgraph_physical_constraints_652_20261126_v3/z_objects.csv `
  --inputs outputs/research/sarcgraph_development_inputs `
  --output outputs/research/sarcgraph_slot_perturbation_stability_rerun
```
