# 肌节结构建模研究模块

## 范围

本模块不修改 `train.py`、`evaluate.py` 或既有模型权重。输入缓存的 Z 线分割和
肌原纤维区域预测，研究完整 Z 边界、局部接触节点、相邻肌节路径和跨 Z 序列延续。
目前是开发集上的候选重建，不是经医生验收的可靠实例分割，更不是临床测量结果。

当日方案：[SARCOMERE_EXECUTION_20261123.md](SARCOMERE_EXECUTION_20261123.md)。
当日结果：[SARCOMERE_PROGRESS_20261123.md](SARCOMERE_PROGRESS_20261123.md)。
后续独立实验：[Z引导提示与尺度归一化](SARCOMERE_Z_GUIDED_SCALE_PROBE_20261123.md)。

## 环境

图结构部分只需要 CPU，不应重装原训练环境：

```bash
python -m venv .venv-sarcomere-graph
# Linux: source .venv-sarcomere-graph/bin/activate
# PowerShell: .venv-sarcomere-graph/Scripts/Activate.ps1
python -m pip install -r requirements-sarcomere-graph.txt
```

已运行环境：Python 3.13.5、NumPy 2.2.6、SciPy 1.16.1、pandas 2.3.1、
NetworkX 3.1、Pillow 11.3.0、scikit-image 0.26.0。未在全新环境再次完整安装验证。
神经网络提示试验使用服务器独立 venv，继承已有 PyTorch 2.11.0+cu128；实际用 CPU、2线程，未占用 GPU。

## 输入和坐标

下面是本次已有的私有中间文件，不随 GitHub 分发；没有这些文件不能只靠本仓库复现数值。
路径均从仓库根目录解释，可用命令参数改成其他目录：

```text
outputs/research/sarcgraph_development_inputs/devXX/
    image.jpg              原图（本轮不重新进行神经网络分割）
    prediction.png         原始类别 ID mask，class 10 = Z 线
    annotation.png         医生已有标注；非穷尽标注，不是完整实例/连接 GT
outputs/research/sarcgraph_texture_development_v2/devXX/prediction/z_objects.csv
    p1_x,p1_y,p2_x,p2_y     既有 Z 几何对象；历史 x 为 row，y 为 column
outputs/research/region_eight_case_20261119/
    devXX_scale0.25_labels.png   0=其他，1=肌原纤维，2=线粒体；弱区域模型预测
```

图 JSON 使用原图 `row,column`；SAM 提示明确使用 `x,y`，即 `column,row`。
region mask 为 0.25 倍原图尺寸；不能混淆网格像素与原图像素。
本轮未正式接入微米尺度，不应将输出像素距离直接写成微米。

区域模型是已有小型试验模型，不是新下载的成熟肌原纤维模型。其权重：
`outputs/research/myofibril_region_20261112/region_learning_v2/region_pilot.pt`，
SHA-256 `c578a60c1d0135363f11f7b815b3f1d46dee3ebc4c13ba500db8dc78064e8375`。
该权重和输入数据需由项目维护者另行提供，未在本轮上传 GitHub。

## 官方资源

PowerShell 下载到被忽略的研究缓存，默认只下载官方线生长源码和许可证：

```powershell
./tools/fetch_sarcomere_research_assets.ps1 -Destination outputs/research/sarcasm_upstream_20261123
# 另需约 375 MB 的 EM 提示分割权重时增加 -IncludeSamWeights
```

SarcAsM 提交固定为 `49c8d5bfc25eb029274bab35305efaec2d3c2eda`。
适配器校验源码 SHA-256，然后执行未修改的 `grow_line` 函数；未运行其完整荧光检测网络。
SarcAsM 是学术/非商业受限许可，并含专利声明；医院部署或再分发需核实授权。
第三方源码只放研究缓存，不并入本项目部署源码。

EM 权重为官方 micro-SAM **v2**，不是当前注册表的 v3，也不是肌原纤维专用权重：
- 发布记录：https://zenodo.org/records/11111294
- 文件：`vit_b.pt`，375,023,106 bytes
- 官方 MD5：`914142eacd8bc11db398f25fadd43153`
- 校验后记录的 SHA-256：`b5000dc63885c7e1264f3c606e684fe18b32c2a32779f548571649159835b0ec`
- 本地缓存名：`vit_b_em_organelles_v2.pt`

## 图结构对照

以下命令参数均已进行实际入口检查。输出目录必须是新的。
可不使用历史缓存，`--cached-review` 指向不存在的目录时会重新生成图；
重新生成的是图结构，仍使用缓存的神经分割结果，不是重新训练/推理分割网络。

```bash
python tools/prepare_sarcomere_sequence_benchmark.py --inputs outputs/research/sarcgraph_development_inputs --nodes outputs/research/sarcgraph_texture_development_v2 --regions outputs/research/region_eight_case_20261119 --cached-review outputs/research/sarcomere_visual_review_20261119 --candidate-mode region-interior --output outputs/research/sarcomere_prepared_rerun
python tools/benchmark_sarcomere_sequences.py --prepared outputs/research/sarcomere_prepared_rerun --upstream-source outputs/research/sarcasm_upstream_20261123/myofibril_analysis.py --output outputs/research/sarcomere_comparison_rerun
python tools/audit_sarcomere_known_z.py --inputs outputs/research/sarcgraph_development_inputs --output outputs/research/known_z_rerun
python tools/export_sarcomere_edge_review.py --prepared outputs/research/sarcomere_prepared_rerun --comparison outputs/research/sarcomere_comparison_rerun --annotations outputs/research/sarcgraph_development_inputs --output outputs/research/edge_review_rerun --per-category 2
```

`--candidate-mode skeleton` 是原骨架候选的消融对照。内部最短路径使用 scikit-image 的
minimum-cost path，限制同预测 region；MILP 选择再约束节点两侧容量、交叉、闭环和重复 Z。
方向/间距是启发式一致性项，不是从医生数据学习或临床标定的概率。
整个接触点到接触点的折线路径以不大于1/4网格像素间隔检查区域归属，越界候选拒绝；
这仍是相对于预测区域的检查，不是医生确认的真实肌原纤维归属。
完整 Z 不会合并成单一全局中点；跨 Z 延续仍由独立关系记录，不增加肌节数量。

输出：
- `comparison.csv`：逐图拓扑诊断及官方核心函数对照；不同节点定义的计数不能直接等同。
- `devXX/comparison.png`：原 Z、旧图、官方核心线生长、约束图四栏对比。
- `devXX/optimized_graph.json`、`optimizer.json`：候选图、每条决策和求解状态。
- `human_review_queue.csv`：空白审查队列，绝不是已经完成的医生审查。
- `manifest.json`：输入/脚本校验值、复现来源和限制。准备清单含本机绝对路径；
  v4将数据独立冻结并按相对快照路径读取，历史绝对路径仅作来源审计。
  可复制完整prepared目录再运行；缺少完整快照的早期版本必须重新准备，不能静默回退到原数据。
  使用`--frozen-input`时会先校验全部快照，原始目录不存在也不触发重新生成。

## 电镜提示试验

在 Linux 上复用原 PyTorch，但不改动原环境的包：

```bash
bash tools/setup_sarcomere_prompt_pilot.sh /path/to/research/sam_pilot /path/to/base-env/bin/python backend-only
/path/to/research/sam_pilot/env/bin/python tools/pilot_myofibril_sam_prompts.py --inputs /path/to/inputs --regions /path/to/regions --checkpoint /path/to/vit_b_em_organelles_v2.pt --expected-md5 914142eacd8bc11db398f25fadd43153 --output /path/to/fresh/results --device cpu --threads 2 --max-regions 2 --prompt-mode local
```

这是 micro-SAM 电镜权重 + `segment-anything==1.0` 原版预测器，不是安装完全部 micro-SAM 软件。
保留每个提示的3个 mask、模型分数、提示遵守率及叠加图；这些分数不是解剖准确率。
提示来自已有预测，可能本身有错。任何候选均不自动替换原区域 mask。
校园网 TLS 阻断时应从可验证的官方入口下载并校验后传到服务器，不关闭证书验证。

## 检查与限制

```bash
python -m unittest discover -s tools -p test_sarcomere_sequence_optimizer.py -v
python -m unittest discover -s tools -p test_sarcomere_region_routes.py -v
python -m unittest discover -s tools -p test_sarcasm_research_adapter.py -v
python -m unittest discover -s tools -p test_myofibril_sam_prompts.py -v
python -m unittest discover -s tools -p test_sarcomere_known_z.py -v
```

官方适配器测试需要上述已下载的受限许可源码，否则相关项明确 skip。
本轮59项新旧相关测试通过，不等于独立解剖学验证。已知问题：区域粘连、缺 Z、
切向接触身份歧义和严重漏覆盖图；未证明临床精度，也未替换任何生产模型。

完整8图流程还在服务器隔离目录复跑，32行对照表与本地一致，详见当日记录。
`tools/package_sarcomere_research_run.py`可将代码依赖和独立快照打包供授权环境复跑；
它会明确标记包含私有TEM图像，**不能将此数据包上传公开仓库**。
