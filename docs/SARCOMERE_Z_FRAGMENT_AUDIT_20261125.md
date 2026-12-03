# 肌节结构：Z 标注片段级检测审计（2026-11-25）

## 目的与口径

对已有 8 张冻结开发图，把医生现有 class-10 Z mask 按 8 连通组件拆成可定位片段；逐片计算其中心线像素到模型 Z mask 的 4/8/16 px 距离覆盖，并统计 8 px 范围内模型连通域数量。目标是给 Z 线误差定位，不把未标区域当负例。

标注是部分、非穷尽的：这里的“0 个邻近预测”只表示这个已标片段周围没有预测支持；模型在未标区域的任何预测仍然是未知，不能计作假阳性。一个连通标注片段也不等于一整条解剖学 Z 线。

工具：[audit_z_detection_by_fragment.py](/D:/work/fenge/tools/audit_z_detection_by_fragment.py)。运行时核验每张原图/标注/预测哈希与开发清单一致。

## 结果

共纳入 428 个医生已标 Z 连通片段（每片中心线至少 5 px）。

| 开发图 | 已标片段数 | 片段覆盖率中位数（8 px） | 覆盖低于 50% | 覆盖低于 80% |
|---|---:|---:|---:|---:|
| dev00 | 95 | 84.6% | 34 | 43 |
| dev01 | 19 | 95.8% | 1 | 4 |
| dev02 | 5 | 71.6% | 0 | 5 |
| dev03 | 53 | 72.9% | 22 | 29 |
| dev04 | 63 | 92.9% | 14 | 19 |
| dev05 | 112 | 100.0% | 4 | 16 |
| dev06 | 36 | 89.7% | 13 | 15 |
| dev07 | 45 | 87.6% | 11 | 15 |

合并 428 片中，99 片（23.1%）中心线覆盖低于 50%，47 片（11.0%）在 50%–80% 之间，282 片（65.9%）达到 80% 以上；78 片在 8 px 内没有任何预测连通域，22 片邻近多个预测连通域。

这些结果支持下一步以“已标 Z 的低覆盖局部”为重点，分别检查真实漏检、标注片段本身不完整、预测断裂或错位。**22 片多连通域只是预测碎片提示**，不直接等于同一 Z 被模型切裂；必须结合原图和 mask 复核。也不对未标位置推断预测精确率。

## 复核图与文件

每个病例导出低覆盖片段局部图：绿线为 8 px 内有预测支持的已标 Z 中心线，红线为缺少近邻预测的已标中心线，青色轮廓为预测 Z mask。它们是定位图，不是人工判读结论。

dev04 示例：[低覆盖片段复核图](/D:/work/fenge/outputs/research/z_fragment_coverage_audit_20261125_v3/dev04_lowest_coverage_review.jpg)

全量结果：`outputs/research/z_fragment_coverage_audit_20261125_v3/`

- `z_fragment_audit.csv`：片段级 coverage、bbox、附近预测组件数。
- `case_summary.csv`：病例/开发图汇总。
- `*_lowest_coverage_review.jpg`：每图最低覆盖片段的确定性抽样局部图。
- `run_manifest.json`：输入哈希、统计口径和限制。

复现：

```powershell
python tools/audit_z_detection_by_fragment.py `
  --inputs outputs/research/sarcgraph_development_inputs `
  --output outputs/research/z_fragment_coverage_audit_rerun
python -m unittest discover -s tools -p 'test_z_detection_by_fragment.py' -v
```

新增 2 项工程测试通过，检查部分标注覆盖计算、无预测的已标片段和输入维度异常。

## 对建模路线的影响

这项审计为 Z 检测器改进提供了片段级问题清单，但没有自动修补 mask，也没有训练新网络。下一步应从长、低覆盖且局部图像结构明确的 Z 片段入手，判断漏检/断裂/错位的具体类型；只有通过可靠的正例/负例构造和独立检查后，再评估中心线热图或细脊线检测器。现有片段 coverage 不能取代完整 Z 线标注或肌节邻接真值。
