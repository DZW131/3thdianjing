# 用户目视确认后的弱监督试验

## 数据依据

用户在会话中明确说明：“没有做校正，但我看过了。你直接做就行”。
据此启动可逆的弱监督试验，没有将16份原复核记录改为医生已精修，没有虚构复核人、
复核时间或邻接标签。本轮使用现有ROI的AI区域ID和医生已有部分语义标注，
不能认为236个候选身份和结构关系都获得了独立专家认证。

## 实际执行

服务器10.15.20.178，已核验已有SSH主机密钥。独立目录：
`/home/duyanhong/Workspace/3thdianjing_sarcomere_prior/outputs/research/relation_weak_pilot_20261125`。
沿用隔离研究环境，无新依赖安装，不停止其他任务；每进程CUDA显存上限为总显存35%。

- 使用已核验micro-SAM v2电镜细胞器权重，不是EM-DINO，也不是肌原纤维专用权重。
- 与同架构随机冻结编码器作匹配对照；两者都只训练相同的小型卷积头。
- 6个病例组/12个ROI训练，2个病例组/4个ROI诊断留出；留出组101165、101297。
- 16个ROI原生768平方；SAM输入1024平方，特征64平方，监督/输出网格96平方。
- 区域、Z、4个偏移亲和度共6通道；未知区域忽略。亲和度权重每通道0.1。
- AdamW，lr=0.001，weight_decay=0.0001，batch=2，固定60 epochs，不按留出最佳epoch选模。
- 两轮、每轮两个编码器臂均已在5090实际训练成功，退出码0。各轮训练部分约15秒，
  不包括准备、数据传输和回传时间。没有替换旧分割或连接模型。

第1轮：Z正例为医生已标Z，负例仅为医生已标线粒体。Z的部分标签Dice高达0.9538，
但dev06可视化出现大片非Z组织被涂为Z，因此判为不适用，不能宣传为95%分割准确率。
保留目录：`outputs/research/sarcomere_weak_pilot_20261125`。

第2轮：Z负例扩展为医生已明确标出的其他类别1..13（排除10），未标0仍忽略。
同格同时有Z正例与非Z负例的格子忽略，减少粗网格冲突。
目录：`outputs/research/sarcomere_weak_pilot_20261125_v2`。

## 第二轮结果与结论

下表仅对诊断留出ROI的已知弱标签格点/像素对统计，不是原生全图、独立测试或解剖准确率。

| 任务 | 随机冻结特征 Dice / IoU | 电镜冻结特征 Dice / IoU |
| --- | --- | --- |
| 区域弱标签一致性 | 0.9356 / 0.8791 | 0.9324 / 0.8734 |
| 部分Z/已标非Z一致性 | 0.3890 / 0.2415 | 0.5557 / 0.3847 |
| 候选ID亲和度一致性 | 0.9330 / 0.8745 | 0.9267 / 0.8634 |

电镜特征对这一设置的Z判别有帮助，但区域和亲和度Dice未优于随机特征对照。
dev06等图仍有宽块Z误检，故不接入正式肌节网络，不能宣称可靠重建成功。
第二轮负例策略由第一轮dev06可视化启发，因此该留出集是参与开发诊断的数据，
并非完全不参与模型设计的测试集。原始report中的“no holdout tuning”表述过宽：
仅未搜索最佳epoch/阈值，不能据此声称没有使用留出图指导策略。独立audit记录此更正。

进一步审计：亲和度有效对37654，正对36908，负对746；其中不同非零候选实例仅77对。
“全部连接”常数预测的Dice可达0.98999，比两个模型还高。
所以亲和度Dice不适合单独判断分束；应同时看不同束负对召回、specificity、balanced accuracy，
并区分前景/线粒体负对与真正跨束负对。现有77对也源于AI候选ID，不是77个人工确认关系。

限制还包括：原区域ID有错误拆分/合并，可能被蒸馏到新头；区域负例只含已标线粒体，
不是穷尽背景；没有训练人工邻接关系头；没有计算可信肌节长度或alpha角。
将全部候选看过一次不能补齐缺失的明确束段/邻接监督。延长epoch不能单独解决这一问题。

## 复现

源码：`tools/pilot_sarcomere_weak_relations.py`、`tools/sarcomere_relation_targets.py`。
每轮实际源码快照都已回传为结果目录下source_used.py，第一轮/第二轮结果均保留。
电镜权重SHA-256：
`b5000dc63885c7e1264f3c606e684fe18b32c2a32779f548571649159835b0ec`。
小预测头权重本地与服务器均保留；独立audit保存头权重哈希。
原始大编码器权重不重复复制到每轮结果，也不上传GitHub。

在已具备segment-anything、torch、numpy、Pillow的隔离环境中：

```bash
python tools/pilot_sarcomere_weak_relations.py --data outputs/research/sarcomere_relation_rois_20261125_v2 --checkpoint /path/to/vit_b_em_organelles_v2.pt --output outputs/research/weak_rerun --epochs 60 --device cuda --acknowledge-weak-labels --z-negative-policy annotated
python tools/report_sarcomere_weak_pilot.py --data outputs/research/sarcomere_relation_rois_20261125_v2 --result outputs/research/sarcomere_weak_pilot_20261125_v2 --output outputs/research/weak_audit_rerun
python -m unittest discover -s tools -p 'test_sarcomere*relation*.py'
```

审计命令用于本次已含source_used.py的回传结果；自行重跑后需保留实际运行源码快照再审计。
两臂均为固定种子单次探索，不提供显著性或泛化结论。34项相关测试通过，非解剖验证。
下一轮重点是非Z组织负监督、亲和度不同实例负对均衡及有效拓扑验收，而不是继续补线。
