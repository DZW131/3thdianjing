# 以可靠结构为目标的第三轮实测

## 目标和本轮结论

目标仍是可见二维肌节结构的可靠建模，不将更长链、更多实例或更高弱标签Dice当成完成。
本轮完成5组服务器训练消融、原Z同口径对照、16个ROI的学习型实例划分，以及12张关键冲突卡。
**尚未达到可靠建模：原Z应保留，新Z头不替换，当前亲和度划分有严重碎裂，不进入生产流程。**

这不是在既有图上继续增加补线规则；本轮直接检验区域归属学习能否支持实例划分。
病例、ROI、已有标注、旧mask和既有基线权重均未改变。

## 实际训练

在10.15.20.178的隔离研究目录运行，与前轮使用相同6训练/2诊断病例组、12/4 ROI。
每组冻结micro-SAM v2电镜编码器，仅训练同一小头60 epoch，seed和训练预算固定。
五组均退出码0，结果和实际源码/依赖快照、头权重均已回传本地。
未停止其他任务，单进程显存上限35%；本轮没有下载EM-DINO或修改基线环境。

| 组别 | 相对第二轮的变化 |
| --- | --- |
| v3_group | 亲和度按同实例、不同非零实例、前景/背景三组分别均衡 |
| v3_pu | 增加Z的非负PU风险约束 |
| v3_combined | 两项合用 |
| v3_prior_half | 组合版的先验乘0.5 |
| v3_prior_double | 组合版的先验乘2 |

PU参考Kiryo等的非负风险估计，用PyTorch logistic loss实现；不是其Chainer代码复现或新论文结果。
公式：pi E_P[l(f,+)] + max(0, E_U[l(f,-)] - pi E_P[l(f,-)])。
U为全图网格的边缘分布样本，没有把每个未标像素直接定为负例。
正例是医生已标Z，另保留已明确标出其他结构的监督负例。
先验仅从训练ROI的旧Z预测最大池化占比估计：0.0430682；敏感性值0.0215341、0.0861364。
没有从留出病例估先验。医生选择标注的偏差和真实先验均未知，因此不能声称无偏保证成立。
来源：https://proceedings.neurips.cc/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html
作者实现：https://github.com/kiryor/nnPUlearning 。

## 同口径诊断

下表都是反复用于开发的4个ROI、96平方网格、已有部分标签或AI候选ID上的诊断，
不是原生全图准确率，不是独立测试，不是医生确认的跨束性能。

| 方法 | 部分Z Dice | 已标Z召回 | Z预测占全网格比例 | 不同候选ID负对拒绝率 |
| --- | ---: | ---: | ---: | ---: |
| 第二轮电镜头 | 0.5557 | 0.7955 | 0.1820 | 0.3377 |
| 仅分组均衡 | 0.5464 | 0.7535 | 0.1611 | 0.4805 |
| 仅PU | 0.5538 | 0.6619 | 0.1079 | 0.4545 |
| 组合版 | 0.5411 | 0.6004 | 0.0891 | 0.6364 |
| 组合/先验减半 | 0.5423 | 0.6192 | 0.0931 | 0.6494 |
| 组合/先验加倍 | 0.5092 | 0.5464 | 0.0754 | 0.7273 |
| 原Z模型，同样格点口径 | 0.7987 | 0.6706 | 不在此表比较 | 不适用 |

结论：PU减小了宽块Z预测，但以明显漏检增加为代价，并非整体改善；先验变化表现也不是单调的。
原Z模型在这一口径明显更好，正式研究链继续使用其完整Z边界，而不推广新Z头。
亲和度分组改善了不同候选ID负对拒绝，但分母仍只有77对，且同候选ID接纳率下降。
不能把33.8%到63.6%直接称为真实跨束错误改善。

详细表：`outputs/research/sarcomere_relation_ablation_audit_20261125/comparison.csv`。
4张新旧/原图/医生已有标注对照也在该目录，完整开发失败图保留。
所有消融目录：`outputs/research/sarcomere_relation_ablation_20261125/`。

## 亲和度到实例：已执行，但未通过

不改变旧预测前景支撑和完整旧Z，使用新亲和度做带吸引/排斥的图划分。
实现参考Mutex Watershed的排序合并与互斥约束，用NetworkX UnionFind支撑；
是独立研究实现，不冒充官方affogato，尚未与官方实现逐例交叉验证。
同分边使用确定性顺序；没有删除小实例或按视觉效果挑阈值。

输出：`outputs/research/sarcomere_learned_instances_20261125/`，含16张实例TIFF与叠加图。
每图得到206到1482个候选ID，存在大量单网格像素实例；例如dev04_roi00共710个、其中638个单像素。
这是严重过分割，不是找到了更多真实肌原纤维。部分图还同时保留大粘连块。
因此不接着用这些ID生成完整肌节长度或alpha角，也不发布为可供医生使用的最终预测。

该试验说明：把受弱标签偏差影响、未充分校准的亲和度直接交给结构划分算法，会放大错误；
图算法不能代替可靠实例监督。粗特征/网格分辨率也限制Z和细边界表达。
当前不能只增加epoch或调整删碎片阈值来宣称解决问题。

## 小型关键关系审查队列

导出12张冲突卡：每类最多6张，仅从训练病例选择、每ROI/类别最多一条，
包含“旧ID相同而学习结果想拆开”和“旧ID不同而学习结果想合并”。
文件：`outputs/research/sarcomere_relation_conflicts_20261125_v2/review.csv`及对应JPG。
审查字段保持空白；旧ID与模型冲突不意味着任何一方正确。
这将后续需要确认的信息收敛到关键束段关系，不要求重新穷尽标整张图。
两点连线仅定位冲突，不代表已确认的肌节边；图片保留纵横比，不能用于物理测量。

## 复现和检查

```bash
python tools/pilot_sarcomere_weak_relations.py --data outputs/research/sarcomere_relation_rois_20261125_v2 --checkpoint /path/to/vit_b_em_organelles_v2.pt --output outputs/research/combined_rerun --epochs 60 --device cuda --acknowledge-weak-labels --z-negative-policy annotated --loss-policy pu-group --z-prior-multiplier 1 --arms em_frozen_encoder
python tools/audit_sarcomere_relation_ablation.py --data outputs/research/sarcomere_relation_rois_20261125_v2 --baseline outputs/research/sarcomere_weak_pilot_20261125_v2 --experiments outputs/research/sarcomere_relation_ablation_20261125 --output outputs/research/ablation_audit_rerun
python tools/partition_sarcomere_affinities.py --data outputs/research/sarcomere_relation_rois_20261125_v2 --result outputs/research/sarcomere_relation_ablation_20261125/v3_combined --output outputs/research/instance_rerun
python tools/export_sarcomere_relation_conflicts.py --data outputs/research/sarcomere_relation_rois_20261125_v2 --result outputs/research/sarcomere_relation_ablation_20261125/v3_combined --output outputs/research/conflicts_rerun
python -m unittest discover -s tools -p 'test_sarcomere*relation*.py'
python -m unittest discover -s tools -p 'test_sarcomere_affinity_partition.py'
```

沿用已有torch、segment-anything、numpy、Pillow、scipy、networkx；输出必须为新目录。
39项关系/损失测试和5项实例划分测试通过，语法检查通过；这些不构成解剖验收。
全部结果仅本地/授权服务器保存，没有公开患者图像，没有提交或推送代码。

## 后续验收边界

先保留原Z，集中改善高分辨率束段边界和可信的同束/异束监督，再重试学习型实例划分。
进入完整网络之前，必须同时解决明显碎裂、大块粘连和长Z局部归属；不能仅挑好看的ROI。
最终可靠性需要未参与开发的病例及独立复核的结构关系、遗漏和覆盖范围，报告精度、召回、
误连与弃权比例。当前这一独立验收仍未完成，不作成功承诺或宣称整条肌原纤维已经恢复。
