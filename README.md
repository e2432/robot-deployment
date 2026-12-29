# robot-deployment

用 Grounding DINO Base 和 SAM ViT-B 在真机 RGB 画面中检测并分割任务物体。支持本地图片、USB 相机、Intel RealSense 彩色流和已有程序中的 RGB 数组。只读取图像，不连接机械臂控制器。推理在本机离线完成，图像不会上传。

## 准备环境

建议在真机工作站使用 Python 3.11 独立环境。从仓库根目录执行。先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)选择与设备匹配的版本。以下以 CUDA 12.6 对应的 PyTorch 2.7.1 为例，CPU 环境可将 `cu126` 改为 `cpu`。

```bash
python -m venv .venv
# Linux
source .venv/bin/activate
# Windows PowerShell 下改用 .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

仅 RealSense 原生接口需要另装 `python -m pip install pyrealsense2`。已有相机采集程序时可直接使用下方 Python 接口。

### 准备模型

仅下载时需要联网。可先在联网机器下载，再将整个 `models/` 复制到真机工作站。下载中断后保留缓存，重新运行同一命令。已有 D81 模型目录可用 `--models /path/to/instance_d75` 指定，或设置 `INSTANCE_MODEL_HOME`。

```bash
python prepare_models.py
python prepare_models.py --check
```

[准备脚本](prepare_models.py)按官方仓库的固定版本下载配置、分词器和约 1.31 GB 权重，校验每个文件的 SHA-256。遇到同名文件校验失败会停止。仓库不包含权重，`--check` 仅检查本脚本指定的文件版本。

| 模型 | 默认权重路径 |
|---|---|
| [Grounding DINO Base](https://huggingface.co/IDEA-Research/grounding-dino-base/tree/12bdfa3120f3e7ec7b434d90674b3396eccf88eb) | `models/grounding_dino/pytorch_model.bin` |
| [SAM ViT-B](https://huggingface.co/facebook/sam-vit-base/tree/70c1a07f894ebb5b307fd9eaaee97b9dfc16068f) | `models/sam/model.safetensors` |

## 真机识别

建议先用相机拍一张照片测试，再连续采集。提示词使用英文短语，多个单词用引号包住。目标与放置区分别查询，`--destination` 可省略。

```bash
# 单张图片
python detect.py --image scene.jpg --target "black bowl" --destination plate --output runs/bowl

# USB 相机连续预览，按 q 或 Esc 退出，不保存画面
python detect.py --camera 0 --target butter --destination basket --frames 0 --show

# RealSense 彩色流，连续保存 30 个推理帧
python detect.py --realsense --target "ketchup bottle" --destination basket --frames 30 --output runs/ketchup

# 一张图查询多类物体
python detect.py --image scene.jpg --labels "cola can" "tea tin" "black bowl" plate --output runs/multi

# 解析实验中的英文指令
python detect.py --camera 0 --instruction "pick up the butter and place it in the basket" --output runs/butter
```

- 默认处理 1 帧，相机启动后跳过前 5 帧。RealSense 请求 640 × 480、30 Hz 彩色流，可用 `--serial` 指定设备。采集帧率与模型推理速度分开计算。
- `--device auto` 优先使用 CUDA。无显示器时省略 `--show`，用有限的 `--frames` 和 `--output` 保存。每次指定新目录，避免覆盖既有结果。
- `--box-threshold 0.25` 和 `--text-threshold 0.20` 沿用实验 81 第三版。每个短语默认取分数最高的 3 个框交给 SAM，可用 `--max-per-prompt` 调整。不同提示词可以命中同一个实物。
- 若初次测试没有框，先检查保存的原图和提示词，再固定图片调整框阈值。框内物体正确但掩码缺失时，检查分割结果。检测分数、掩码评分和真实识别准确率含义不同。

## 如何判断识别是否正确

打开 `*_overlay.png`，核对每个框、提示词和掩码是否落在对应的实物上。`box only` 表示有检测框但无有效掩码。再移走目标，用相同提示词和阈值观察是否仍然误检。建议分别记录正常光照、遮挡和无目标画面。

| 保存文件 | 内容 |
|---|---|
| `*_input.png`、`*_overlay.png` | 原始彩色帧、带框和掩码的预览 |
| `*_mask_*.png` | 各实例的原尺寸二值掩码，物体像素为 255，可用于索引已对齐的深度图 |
| `frames.jsonl` | 每帧的提示词、DINO 分数、像素坐标框、SAM 质量、掩码路径和推理耗时。漏检帧保留空列表 |
| `config.json`、`summary.json` | 参数、设备和每个提示词的有框帧数及有掩码帧数。同一帧多个框只计一次 |

默认只向终端打印记录。使用 `--output` 才写入本地文件。帧命中率可用于观察连续识别的稳定性，准确率需人工核对或标注真值。

## 接入已有采集程序

```python
from grounded_sam import GroundedSAM

detector = GroundedSAM("models", device="auto")  # 在循环外加载一次
# rgb 是 H × W × 3 的 uint8 RGB 数组。OpenCV 的 BGR 帧需先转换通道。
items = detector.predict(rgb, {"target": "black bowl", "destination": "plate"})
for item in items:
    print(item.role, item.prompt, item.score, item.box)
    if item.mask is not None:
        print(item.mask.shape, item.mask.sum())
```

[检测与分割实现](grounded_sam.py)提取自 [GeoVerify 实验 81 第三版](https://github.com/e2432/geometry-interaction/blob/033af059b020ce375908216be1089451bdeb9712/methods/nc_visual_d81_v3/instance_backend.py)。保留指令解析、旧版 DINO 权重键转换与严格加载、按短语独立检测，以及 SAM 的掩码评分 `0.65 × SAM 预测 IoU + 0.35 × 掩码与框的 IoU`。真机入口增加画面边界裁剪和每类框数上限。只做逐帧二维识别，不依赖 MuJoCo、π0.5、三视角标定或机器人位姿。

运行 `python -B -m unittest -v test_detection` 可检查预处理、坐标还原、掩码选择、相机释放和输出记录。测试使用模拟相机与模型输出，无本地配置时跳过官方处理器测试。实际识别效果需要在真机画面上验证。
