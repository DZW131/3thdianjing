# 肌节束段：可编辑预标注与训练目标导入

## 本轮完成状态

这是2026-11-25局部束段学习的第二步，不是新的连接规则或已训练模型。
已将16个开发ROI转换为236个可编辑候选多边形，建立人工复核记录与训练目标导入工具。
候选仅取现有区域与医生已有部分Z；单ROI最多6个区域候选、12个Z候选，存在最小面积过滤。
不保证候选完整。区域轮廓按原ID分别处理，不将相邻不同ID先做二值合并。
同ID内部的断开部分也分别提供候选身份，是否同束必须复核，不擅自认定。

实际输出：

- `outputs/research/sarcomere_labelme_review_20261125/`：16个ROI，每个含raw.png、raw.json、
  reference.png（三联参考图）、review_record.json。
- `outputs/research/sarcomere_review_import_check_20261125/manifest.json`：实际导入检查为
  reviewed=0、pending=16、ready_for_training=false。没有新增人工GT或模型性能指标。
- `tools/sarcomere_relation_review.py`：导出、栅格化、关系校验及导入。
- 28项相关测试通过，含12项新增复核测试；语法检查通过。

原ROI及旧模型/原图不变。候选外轮廓会省略孔洞，局部粘连也可能保留，须编辑修正。
参考图和候选都不是人工真值。没有在本机安装或交互验证LabelMe GUI，不能声称GUI已跑通。

## 如何校正

LabelMe是本地多边形编辑器，官方代码与安装说明：
https://github.com/wkentaro/labelme 。本项目只交换JSON，不复制其GPL代码到模型部署程序。
在独立环境安装，避免修改训练环境。以下是官方CLI的使用方式，GUI本轮未验证：

```powershell
python -m venv .venv-labelme
.venv-labelme/Scripts/python.exe -m pip install labelme
.venv-labelme/Scripts/labelme.exe outputs/research/sarcomere_labelme_review_20261125/dev04_roi00/raw.json
```

使用本地编辑功能，不启用外部AI上传。先核对原图，再修改、拆分、删除或补画候选。

| 多边形名称 | 意义 |
| --- | --- |
| `bundle:1`、`bundle:2`等 | 不同局部束段身份；同一局部段可由多个同名多边形表示 |
| `z:1`、`z:2`等 | Z边界身份，不是肌节中点；同一Z的断片可经复核使用同名 |
| `bundle_background` | 明确审查的非肌原纤维背景 |
| `z_background` | 明确审查的非Z区域，不自动从bundle背景推导 |

每个实际校正并认可的多边形，把自身flags中的`reviewed`设为true。
保留但未认可的候选仍为false，导入时忽略。未画区域始终未知，不默认背景。
不同束段或前景/背景有重叠会报错，需要人工消除；Z可以与束段重叠，二者使用独立mask。
孔洞通过编辑轮廓分成不覆盖孔洞的多边形处理，不用背景覆盖前景来依赖绘制顺序。

最后填写同目录的review_record.json：

- reviewed：确实完成此次复核后才设为true。
- reviewer：实际复核者；不可自动填医生姓名。
- reviewed_at：实际时间，带时区，例如ISO格式结尾为+08:00。
- provenance：human_review。
- image_sha256：保持导出记录的值；不得替换原图。
- annotation_sha256：校正后raw.json的SHA-256。后续再编辑需要重新复核并更新哈希。

PowerShell计算哈希（小写）：

```powershell
(Get-FileHash outputs/research/sarcomere_labelme_review_20261125/dev04_roi00/raw.json -Algorithm SHA256).Hash.ToLowerInvariant()
```

## 结构关系

在review_record.json的relations数组填写实际复核的关系。对象引用必须对应已复核多边形。
未填写关系不当作负例；decision支持yes/no/uncertain，uncertain不参与监督。

```json
{
  "object1": "z:1",
  "object2": "z:2",
  "type": "adjacent_sarcomere",
  "bundle": "bundle:1",
  "decision": "yes"
}
```

上面仅为格式示例，不是对任何真实ROI的判断。
支持same_z_boundary（Z/Z）、same_local_bundle（束段/束段）、z_in_bundle（Z/束段）、
adjacent_sarcomere（Z/Z并指定束段）、branch（束段/束段）。
“同束”不等于“相邻”，中间若有漏检Z就不能确认直接相邻。裁块外、出平面及模糊处记uncertain。
同一实例已用同名多边形表达时，无需再给自己添加自关系。
当前没有穷尽审查范围，不能用此关系清单直接报告完整邻接召回或未标关系的precision。

## 复现与导入

```powershell
python tools/sarcomere_relation_review.py export --source outputs/research/sarcomere_relation_rois_20261125_v2 --output outputs/research/sarcomere_labelme_review_rerun
python tools/sarcomere_relation_review.py import --source outputs/research/sarcomere_labelme_review_20261125 --output outputs/research/sarcomere_reviewed_targets_rerun
python -m unittest discover -s tools -p "test_sarcomere_relation*.py" -v
```

输出目录必须不存在。依赖numpy、Pillow、scipy、scikit-image；不需要LabelMe GUI或GPU来导入。
导入只接受有真实人工声明、带时区时间、图像/标注哈希匹配且几何合法的记录。
这是可追踪的复核声明，不等于程序能够认证复核者身份或保证其解剖判断正确。

导入后每个已复核ROI生成原图、复核JSON/记录快照、relations.json与supervision.npz：
bundle_ids、z_ids、affinity、affinity_valid、offsets_rc。mask中65535为未知，0为明确背景。
所有与未知或越界相连的亲和度对忽略；背景/背景也不贡献亲和度损失。

当前导入器始终保留ready_for_training=false，因为病例划分与独立验证还没有建立。
需在后续训练入口明确训练/验证病例，核验正负监督及来源，再允许训练。
这16个ROI都是历史开发图，不能作为新独立测试集。单病例不同ROI不能跨训练/测试。

## 电镜编码器核查

本轮检查官方公开接口：
https://github.com/pku-maleilab/omniem-package
https://github.com/pku-maleilab/omniem-train

官方omniem包提供EMEncoder特征提取，当前列出的emdinov1是ViT-L/14，
要求Python>=3.10，权重独立下载，不包含在wheel内。推理包标注MIT许可，
这不自动覆盖所有权重、数据及其他组件的使用条款。
本轮未下载/加载该权重，未完成本机或服务器显存、速度与微调兼容性实测，
没有声称已接入模型。公开预训练任务列表未提供本项目肌原纤维专用预测头。
后续先做冻结特征+小预测头，避免直接全量微调大编码器；具体配置以资源实测为准。

下一步需要真实复核，而不是再生成一轮伪标签。优先审查dev04_roi00等存在明确Z/区域归属
问题的样本及正常对照，取得可靠的实例正负关系后，再跑最小训练闭环。
