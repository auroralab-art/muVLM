<div align="center">

# muVLM 项目

**纯 PyTorch 白盒视觉语言多模态框架（Qwen2.5-VL → Qwen4）**

![Version](https://img.shields.io/badge/version-v26.12.8-4338ca)
![Models](https://img.shields.io/badge/models-Qwen2.5--VL%20%E2%86%92%20Qwen4-1d4ed8)
![Runtime](https://img.shields.io/badge/runtime-Zero%20transformers%20%2F%20peft-334155)
![GPU](https://img.shields.io/badge/GPU-12GB%2B%20Single%20GPU-0f766e)

面向科研魔改与消费级单卡定制，运行期不依赖 `transformers` 与 `peft`，沿用熟悉的类 YOLO 配置与训练习惯，一套代码打通结构改造、微调、高速推理与四大热门垂直方向。

[为什么选 muVLM](#为什么选-muvlm) · [上手预览](#上手体验与整体流程) · [能力与实测](#能力速览与实测表现) · [产线选型](#产线选型) · [入手须知](#入手须知) · [价格与获取](#价格与获取方式) · [常见问题](#常见问题与使用说明) · [更新日志](#更新日志)

<br/>

| 纯 PyTorch 白盒底座 | 12GB 单卡实测跑通 | 高速并发推理 | 四大垂直方向一体 |
| :---: | :---: | :---: | :---: |
| 运行期零 `transformers` / `peft`<br>逐层可读可断点 | 0.8B 全参 `10.34 GiB`<br>2B LoRA `8.62 GiB` | 单路最高 `151.1 tok/s`<br>8 路并发 `224.1 tok/s` | 统一感知 · 文档 OCR<br>GUI Agent · 视觉检索 |

</div>

> [!NOTE]
> 本仓库为 **`muVLM` 项目介绍与更新日志主页**，不包含项目源码与预训练权重。

---

## 为什么选 muVLM

纯视觉检测越来越难发高区之后，不少课题组和同学开始转向视觉语言大模型（VLM）。但真正动手做实验时，很快会遇到两个现实问题：一是拿现成微调平台换私有数据跑标准 LoRA 门槛低、论文难出区分度，而一旦想做真正的结构改动（比如替换注意力层、混排线性注意力与全注意力、改造视觉特征注入），面对 `transformers`、`peft`、`accelerate` 的多层封装往往要到处打补丁；二是实验室常见的 12GB / 24GB 消费级单卡跑 3B 模型容易显存溢出，训完还要另外拼仓库做评测、视觉 CoT、JSON 格式约束或垂直任务。

`muVLM` 从底层用纯 PyTorch 重写了视觉编码、跨模态桥接、语言解码、训练循环和推理缓存，沿用类 YOLO 的配置与脚本习惯，把精力留给结构设计与消融实验。

### 与通用微调平台的定位差异

| 对比维度 | 通用微调平台（如 LLaMA-Factory / ms-swift） | `muVLM` 项目 |
| :--- | :--- | :--- |
| **定位侧重** | 支持模型清单广，适合拿现成权重快速跑标准 LoRA | 专注 Qwen-VL 主线，面向结构魔改与消费级单卡定制 |
| **改模型结构** | 依赖 `transformers` / `peft` 封装，改层常需修改多处库源码 | 纯 PyTorch 白盒展开，新模块放入自定义目录并在 YAML 按层替换 |
| **依赖与排查** | 依赖链较重，库版本升级易引起冲突，排错链路长 | 运行期零 `transformers` / `peft`，全链路可直接打断点查看张量 |
| **单卡效率与闭环** | 偏重多卡通用训练，高速推理、评测与格式控制常需额外拼库 | 面向 12GB / 24GB 单卡优化显存与吞吐，训、评、CoT 与 JSON 约束一体 |
| **垂直方向扩展** | 通常需分别寻找并维护多个独立仓库 | 同一套底座内置统一感知、文档 OCR、GUI Agent 与视觉检索重排 |

---

## 上手体验与整体流程

```mermaid
flowchart TD
    A["官方权重: Qwen2.5-VL / Qwen3-VL / Qwen3.5 / Qwen4 模板"] --> B["离线转换: 自动识别家族 · 一键映射为本地规范权重包"]
    B --> C["muVLM 纯 PyTorch 白盒底座 (运行期零 transformers / peft)"]
    M["科研魔改: 自定义模块 + YAML 按层替换"] -.->|"不改主干"| C
    C --> D1["单卡微调: YOLO/COCO 一键转数据 · 全参 SFT / 原生 LoRA"]
    C --> D2["高速推理: CUDAGraph / 8路并发 / 视觉 CoT / 以图思考 / JSON 约束"]
    C --> D3["评测与交互: VQA/OCR/感知/GUI/检索 · 纯 PIL 可视化 · 可选 Web Demo"]
```

仓库根目录直接提供 `train.py`、`train_lora.py`、`val.py`、`predict.py` 四个直跑入口，并配套轻量 `muvlm` 命令行、6 个开箱示例以及可选 6-Tab Gradio 交互演示面板；Python API 同样十来行就能串起训练、评测与结构化推理：

```python
from muvlm import MuVLM

# 1. 12GB 单卡 LoRA 微调（模型、数据、训练三份 YAML 解耦，支持局部参数覆写）
model = MuVLM("weights_muvlm/qwen3_5_0_8b")
model.train(
    data="muvlm/cfg/datasets/example_sft.yaml",
    cfg="muvlm/cfg/train/lora_5070_12g.yaml",
    epochs=3, micro_batch=2, grad_accum=8,
    overrides={"tune.decoder.lora_r": 16, "tune.decoder.lr": 1.0e-4},
)

# 2. 训练完直接出多项评测指标（自动剥离思维链，共享一次批量生成）
best = MuVLM("runs/muvlm/qwen3_5_0_8b_lora/checkpoints/best")
metrics = best.val(
    data="muvlm/cfg/datasets/example_sft.yaml",
    eval_tasks=("val_loss", "vqa_acc", "ocr_ned", "grounding_iou"),
    enable_thinking=True,
)

# 3. 视觉思维链 + 严格 JSON 输出（思考结束后严格按约定格式交结果）
res = best.predict(
    images="sample.png",
    prompt="检查图片中的缺陷数量与类型，输出结构化结果。",
    enable_thinking=True,
    json_schema={"type": "object", "properties": {"count": {"type": "integer"}, "label": {"type": "string"}}},
)
print(res.thinking, res.answer)
```

---

## 能力速览与实测表现

### 核心能力矩阵

| 类别 | 支持范围 | 科研与落地用途 |
| :--- | :--- | :--- |
| **模型家族** | Qwen2.5-VL、Qwen3-VL、Qwen3.5（已实机精度对齐）；预置 Qwen4 架构模板 | 覆盖主流跨代视觉语言架构，换代做对比实验无需换仓库 |
| **训练与微调** | 全参 SFT、原生 LoRA、分层冻结、分组学习率、断点续训 | 12GB / 24GB 单卡可稳跑，支持保存轻量增量权重或导出完整权重 |
| **科研结构魔改** | 自定义注意力、FFN/MoE、视觉编码、跨层注入与残差适配器 | 新模块放入自定义目录即可在 YAML 中按层替换，不动框架主干 |
| **推理与格式控制** | 完整输出、流式对话、多轮上下文、视觉 CoT、以图思考（Zoom-In）、严格 JSON / 选项约束 | 深度思考与固定格式输出直接联动；小目标看不清时模型自主裁切放大再推理 |
| **内置评测** | 损失/困惑度、VQA、OCR、视觉定位、检测/指点、文档解析、GUI 定位、检索排序 | 一次批量生成出齐多项指标，不用拼接第三方评测库 |
| **四大垂直方向** | Next-Point 统一感知、复杂文档解析与 OCR、GUI Agent、多模态视觉检索与重排 | 兼容 Rex-Omni、olmOCR、UI-TARS、ColQwen 等生态模型，一套底座跨方向复用 |
| **数据迁移与交互体验** | YOLO / COCO 一键转数据、环境体检 `doctor`、纯 PIL 画框出图、可选 6-Tab Gradio 演示面板 | 现成检测数据集免拷贝直接转 SFT 语料；零 OpenCV 可视化，支持网页端多任务交互测试 |

<details>
<summary><strong>展开查看四大垂直方向能力与调用预览（统一感知 / 文档 OCR / GUI Agent / 视觉检索）</strong></summary>

| 垂直方向 | 兼容代表生态 | 核心能力 |
| :--- | :--- | :--- |
| **Next-Point 统一感知** | Rex-Omni 及自训 `<0>..<999>` 坐标模型 | 用离散坐标 token 统一完成检测、指点、指代、版面、OCR、关键点与 GUI 定位；支持给现有 Qwen 模型扩展坐标词表并开启坐标语法约束 |
| **文档解析与结构化 OCR** | olmOCR / RolmOCR / Nanonets-OCR2 / MonkeyOCR | 内置 7 套解析模板与长图重叠切块，支持提取 HTML/Markdown 表格与 LaTeX 公式并自动评测解析质量 |
| **GUI Agent 操控与定位** | UI-TARS-1.5 / Holo1.5 / GUI-R1 / OS-Atlas | 统一 12 类鼠标键盘动作、多套坐标与协议解析、JSON 动作约束以及环境无关的多步闭环执行 |
| **多模态视觉检索与重排** | ColQwen2.5 / Qwen3-VL-Embedding / Qwen3-VL-Reranker | 支持稠密单向量检索、Matryoshka 多维截断、ColBERT 多向量对比训练、纯 PyTorch 本地向量索引与单步重排（无需 `faiss`） |

```python
# 1. Next-Point 统一视觉感知（目标检测 / 指点等）
out = model.perceive("sample.png", task="detection", categories=["circle", "triangle", "square"], constrain_coords=True)

# 2. 长图文档解析与结构化 OCR
doc = model.parse_document("invoice_long.png", profile="olmocr", tile_height=1600, tile_overlap=128)

# 3. GUI Agent 界面定位与动作解析
step = model.act("screen.png", "点击右上角设置按钮", style="uitars")

# 4. 视觉 RAG 稠密向量检索与单步重排
embs = model.embed(["page1.png", "page2.png"], mode="dense", truncate_dim=256)["embeddings"]
ranked = model.rerank("第四季度营收是多少？", ["page1.png", "page2.png"])
```

</details>

### RTX 5070（12GB）真机实测参考

| 实测场景（RTX 5070 12GB） | 实测表现 | 说明 |
| :--- | :--- | :--- |
| Qwen3.5-0.8B 全参微调 | 峰值显存 `10.34 GiB`，60 步 loss 从 `0.6679` 降至 `0.0022` | 12GB 单卡直接跑通全参微调，训练完权重可直接推理 |
| Qwen3.5-2B LoRA 微调 | 峰值显存 `8.62 GiB`，20 步 loss 从 `0.8146` 降至 `0.0042` | 仅训练 `1.67%` 参数，增量权重 `98.3 MB`，重载即可推理 |
| 单路图文生成（含 `CUDAGraph` 加速） | Qwen3.5-2B 达 `137.3 tok/s`（编译模式 `151.1 tok/s`）<br>Qwen2.5-VL-3B 达 `86.8 tok/s`（编译模式 `95.6 tok/s`） | 交互响应流畅，多轮对话自动复用缓存 |
| 8 路图文并发推理（含视觉编码与 Prefill） | Qwen3.5-2B 达 `224.1 tok/s`（`0.58s`，提速 2.24×）<br>Qwen2.5-VL-3B 达 `156.5 tok/s`（`0.44s`，提速 2.56×） | 验证集批量评测和离线打标耗时砍半以上 |
| Next-Point 统一感知（本地加载 Rex-Omni 3B） | 峰值显存 `7.17 GiB`，检测 `78.1 tok/s` / 指点 `77.2 tok/s` | 12GB 单卡流畅运行 3B 坐标感知模型，支持检测与指点 |
| 官方权重精度核对 | Qwen3-VL-2B 误差 `0.0`，Qwen3.5-0.8B `1.8e-4`，Qwen3.5-2B `1.57e-4`，Qwen2.5-VL-3B 输出一致 | 底层重写不漂移，保证与官方 baseline 同口径对比 |

<details>
<summary><strong>展开查看完整交付清单与项目开展形式</strong></summary>

1. **纯 PyTorch 白盒源码**：覆盖 ViT、PatchMerger、DeepStack、M-RoPE、GQA、Gated DeltaNet、QSA 稀疏注意力、SparseMoE、混合缓存、原生 LoRA 以及训练、推理、评测、以图思考（Zoom-In）与四大垂直能力全套代码。
2. **数据迁移与离线权重工具**：内置 YOLO / COCO 到 `muVLM` SFT 数据集一键转换器（免拷贝原图，支持多任务混合）、一键环境体检 `doctor`、自动识别模型家族的离线权重转换工具与精度对齐脚本。
3. **可视化、示例与文档资产**：内置纯 PIL 多任务绘图工具、12GB / 24GB 实测训练配方、三类解耦 YAML、自定义层魔改示例、6 个开箱示例、可选 6-Tab Gradio 交互演示面板，以及 `新手指南.txt`、`Agent操作指南.txt` 与扩展/垂直能力手册。
4. **持续迭代与答疑群**：后续会结合研究趋势与群内反馈，按阶段推进自定义科研模块库、新代际 Qwen 权重适配与多模态后训练进阶能力（如偏好对齐与强化学习方向）。群内交流实验思路、代码使用与报错排查；个人空闲时间有限，不一定每条消息都能秒回，高频共性问题会整理为文档或补充录制讲解视频。

</details>

---

## 产线选型

`muVLM` 与 `YOLOMM / RTDETRMM`、`YOLOVO` 为三条独立并行产线，并非升级替代关系，按任务场景直接选型：

| 你的任务场景 | 输入形态 | 推荐项目 | 仓库主页 |
| :--- | :--- | :--- | :--- |
| 图图融合目标检测、分割、OBB、姿态、分类、深度估计与追踪 | 可见光 + 红外 / 深度图 / DEM / 边缘 / 法向 / 事件相机（无文本） | **`YOLOMM / RTDETRMM`** | [YOLO｜RT-DETR 多模态项目](https://github.com/auroralab-art/YOLOMM-RTDETRMM) |
| 图文增强与开放检测（检测、分割、OBB、姿态、二级关系分析） | 可见光 + 类别文本语义先验（无需额外手标文本） | **`YOLOVO`** | [YOLOVO 图文多模态项目](https://github.com/auroralab-art/YOLOVO) |
| 视觉语言大模型结构魔改、VQA、文档 OCR、统一感知、GUI Agent 与视觉检索 | 单图 / 多图 + 自然语言指令与多轮对话 | **`muVLM` 项目** | 当前页面 |

---

## 入手须知

1. 本项目是面向二次开发的纯 PyTorch 白盒 VLM 框架，建议**具备 PyTorch 模型训练与调试经验**后再入手。

> [!WARNING]
> **以下人群非常不建议入手本项目：**
> - 零基础、完全未入门深度学习或 Python，且不愿花时间看文档、查资料的同学，建议先补齐基础。
> - 不习惯阅读说明文档、更新日志与错误堆栈的同学。
> - 从未独立跑通过 PyTorch 训练流程，或期望保姆级手把手视频教学的同学。

2. **任务与模态定位**：聚焦**图像 + 文本**视觉语言大模型（支持单图 / 多图与文本交互，不含视频输入）。
3. **硬件与环境建议**：
   - **显卡**：推荐支持 `bf16` 的 NVIDIA 显卡（RTX 30 / 40 / 50 系列、A10、A100 等），显存建议 **12GB 及以上**；实测 12GB 单卡可完成 0.8B 全参微调与 2B / 3B LoRA 微调，24GB 及以上显卡可进一步放大序列长度与批大小。
   - **软件环境**：Python 3.10 及以上（推荐 3.12）、PyTorch 2.4 及以上（RTX 50 系列需配 CUDA 12.8）；线性注意力 Triton 加速为可选项，不安装也能直接以纯 PyTorch 运行。
4. **权重与 Qwen4 说明**：仓库交付完整源码、配置、工具与合成示例数据，不含第三方模型权重；官方权重由答疑群精华网盘提供，本地离线转换即可使用。Qwen4 当前提供架构模板供提前做结构实验，待官方权重发布后同步补齐适配。

---

## 价格与获取方式

### 1.0 首发价格方案

| 适用人群 | 首发价 | 优惠说明 | 核验方式 |
| :--- | :---: | :--- | :--- |
| **新用户（标准价）** | **¥398** | 1.0 首发定价，后续随大版本扩充按阶段上调 | 添加下方 QQ 验证购买 |
| **单持老用户**（买过 `YOLOMM` 或 `YOLOVO` 其一） | **¥358** | 立减 **¥40** | 凭原购买 QQ 记录核验，限本人 |
| **双持老用户**（`YOLOMM` 与 `YOLOVO` 都买过） | **¥328** | 立减 **¥70** | 凭原购买 QQ 记录核验，限本人 |

> [!TIP]
> 已经加过好友的老用户无需重新验证，直接私聊原 QQ 报已购项目即可核验优惠。后续随着科研模块库、新代际模型与后训练等大版本陆续扩充，标准价将按阶段上调，已购用户同步享受后续常规更新。

- **售后说明**：虚拟代码资料一经售出**不退不换**，请务必先完整阅读本页介绍、入手须知与更新日志，确认符合自己的课题方向、显卡条件与基础后再决定。
- **获取步骤**：添加汤圆 QQ：**`379116151`**，申请好友时将下方口令**原封不动**复制作为验证消息（点击右上角按钮可一键复制）：

```text
确定购买muVLM项目
```

---

## 常见问题与使用说明

<details>
<summary><strong>1. 12GB 显卡（RTX 4060 Ti / 4070 / 5070）到底能跑多大的模型？</strong></summary>

实测在单张 RTX 5070（12GB）上，Qwen3.5-0.8B 可以直接跑全参微调（峰值 `10.34 GiB`），Qwen3.5-2B 可以稳定跑 LoRA 微调（峰值 `8.62 GiB`），Qwen2.5-VL-3B 可以稳定跑 LoRA 微调与推理，Rex-Omni 3B 推理峰值 `7.17 GiB`。如果你的卡是 24GB（RTX 3090 / 4090 / A10），可以进一步放宽分辨率、序列长度和批大小。

</details>

<details>
<summary><strong>2. 和 LLaMA-Factory / ms-swift 相比，什么情况更适合入手 muVLM？</strong></summary>

如果你只是想换个私有数据集跑标准 LoRA，且不打算改动模型内部结构，通用微调平台已经够用。如果你需要在论文里做结构创新（替换注意力、改视觉注入、做混合层消融）、需要纯 PyTorch 白盒源码打断点调试、想用 12GB 单卡跑出更高的训练与推理吞吐，或者希望一套工程同时覆盖视觉 CoT、严格 JSON 输出以及统一感知 / OCR / GUI Agent / 视觉检索，`muVLM` 会顺手得多。

</details>

<details>
<summary><strong>3. 买过 YOLOMM 或 YOLOVO，怎么享受老客优惠？</strong></summary>

买过任一项目立减 ¥40（¥358），两个项目都买过立减 ¥70（¥328）。直接用之前购买项目的 QQ 私聊即可核验，优惠仅限本人使用。

</details>

<details>
<summary><strong>4. 官方权重从哪获取？国内无法直连 Hugging Face 怎么办？</strong></summary>

体积较大的官方预训练权重不随代码压缩包直接分发，答疑群精华消息里提供网盘链接。下载到本地后运行一次内置离线转换脚本，即可全程离线加载、训练与推理，无需访问 Hugging Face。

</details>

<details>
<summary><strong>5. 代码怎么分发？有没有配套视频讲解？</strong></summary>

每位购买者会获得一个独一无二的 `7z` 压缩包解压密码，请妥善保管，勿外传或泄露给他人。本项目以源码工程、内置文档与答疑群为主，非手把手录播课；公开介绍与更新演示视频发布于 B 站账号：**汤圆圆圆圆圆圆圆不圆**（[space.bilibili.com/3546905915165116](https://space.bilibili.com/3546905915165116)）。

</details>

---

## 更新日志

> 后续版本更新均在此处按**时间倒序**持续记录。

### 2026 年 12 月 · `v26.12.8`

- **YOLO / COCO 数据一键转换**：新增检测数据集转换工具（直接引用原图目录、不重复拷贝），兼容 Ultralytics `data.yaml`（常规框与多边形/OBB）及 COCO 标注，一键生成 `next_point`、`json_bbox`、`pointing`、`vqa_count` 等可直接微调的数据集与 YAML 配置。
- **一行环境体检、自动权重转换与轻量 CLI**：新增 `muvlm.doctor()` 体检显卡、显存、加速后端与本地权重包并推荐训练配方；支持自动识别官方模型家族一键转换权重（可选按需拉取 Hugging Face / ModelScope）；新增轻量 `muvlm` 命令行（`doctor / convert / prepare-data / predict / train`）。
- **纯 PIL 可视化与以图思考（Zoom-In）**：新增零 OpenCV 依赖的多任务可视化工具（检测与指点画框、GUI 动作轨迹、放大对比拼图、检索 Top-K 网格图）；上线零改模型权重的以图思考主动裁切放大推理循环，并配套 6 个开箱示例脚本。
- **可选 Gradio 交互式演示面板与上手文档**：新增单文件 6-Tab Web Demo（按需安装可选依赖，支持顶部切换本地权重包自动清显存，覆盖对话思考、检测指点、文档 OCR、GUI 定位、以图思考与视觉检索 RAG）；随包补齐 `新手指南.txt` 与面向编程助手的 `Agent操作指南.txt`。

### 2026 年 12 月 · `v26.12.7`（1.0 首发版）

- **纯 PyTorch 白盒底座**：完成 Qwen2.5-VL、Qwen3-VL、Qwen3.5 与 Qwen4 架构模板的纯 PyTorch 白盒实现，运行期不依赖 `transformers` 与 `peft`；配套官方权重离线转换工具，并在 RTX 5070 上完成四族官方权重的精度对齐验证。
- **单卡训练与高速推理**：上线三类解耦 YAML 配置与根目录直跑脚本，支持全参微调、原生 LoRA、分层冻结、分组学习率与断点续训；上线低精度直载、可选 Triton 线性注意力加速、静态 KV 缓存、`CUDAGraph` 加速与 8 路并发批量图文推理。
- **结构魔改、视觉 CoT 与评测**：支持自定义模块放入指定目录后按层替换，不改框架主干；打通视觉思维链与严格 JSON / 选项格式约束输出，内置 VQA、OCR、视觉定位等多项生成评测指标。
- **四大垂直方向能力**：新增 Next-Point 统一坐标视觉感知、复杂文档解析与结构化 OCR、GUI Agent 定位与多步操控、多模态视觉检索与重排（含稠密检索、ColBERT 多向量对比训练与本地向量索引）。
