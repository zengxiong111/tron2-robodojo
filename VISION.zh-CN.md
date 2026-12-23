# TRON2 固定相机与剪刀定位

[仿真与控制框架图](docs/tron2/architecture.svg) · [接入说明与源码入口](TRON2.zh-CN.md)

2026 年 12 月 23 日，在 Ubuntu RTX 5080 上用 Isaac Lab 2.3.0、Isaac Sim 5.1 和 CPU PhysX 运行 General Pickup 布局 0。采集一次带时间戳的脚本抓取，另用一次较早的独立抓取评估 SAM3 遮挡影响。Fast-RUA 从同一回合的首帧发出动作的实验，见[模型端记录](https://github.com/zengxiong111/tron2-fast-rua/blob/tron2/VISION.zh-CN.md)。

| 张开夹爪，0.00 s | 夹持抬升，2.32 s |
| --- | --- |
| ![开始](validation/rgbd-5080/frame-0000.png) | ![抬起](validation/rgbd-5080/frame-2320.png) |

## 图像如何与物理状态配对

[采集器](tron2_robodojo/rgbd.py)使用一台 960 × 640 的外部虚拟相机。相机固定在世界系，内参焦距为 735 像素。启动时启用 Kit 渲染和 Fabric 变换更新。为避免支架引用外部材质时阻塞，只为相机支架生成移除联网材质和缺失绝对路径贴图的临时 USD。支架几何、碰撞和原始文件保留，外观与联网渲染可能不同。

- 物理步长 1 ms，策略每 40 ms 回调，图像按 400 步抽样，另采第 2320 步。每次采集前后检查物理步不变，等待渲染器交付新帧。渲染派发时间只用于检查前进，不与物理时间相减。
- NPZ 中 `rgb` 是 RGB uint8，`depth` 是米制光轴深度。`K` 使用像素边界原点，列和行索引分别加 0.5 取像素中心。`world_from_camera` 将右、下、前的相机坐标变换到世界坐标。另存 `q`、`dq`、`pad_midpoint_m`、`episode_id`、`step`、`physics_step` 及仿真时间 `capture_time_s`。
- 调试时曾出现时钟在走而深度图冻结、机械臂不显示的情况。该轮已排除。现通过[几何复核](tron2_robodojo/check_rgbd.py)把实测关节和手指行程输入 MuJoCo 正运动学，投影掌部和手指包围盒，对照 Kit 深度。MuJoCo 只算几何，物理运动由 Isaac Lab 产生。

[7 帧原始记录](validation/rgbd-5080/)的剪刀终局升高 100.145 mm，奖励 1。[复核结果](validation/rgbd-5080/audit.json)中，4,908 条预测指面射线有 4,502 条误差小于 1 mm。其余 406 条均先碰到更近的表面，符合遮挡特征。全体指面绝对误差 P95 为 22.76 mm。桌面平面采样 102,788 点，高度误差 P95 低于 0.001 mm。将上一次保存的深度图与第 1600、2000、2320 步当前手势错配，误差中位数为 22.85、24.62、23.69 mm。检查可发现明显旧帧，不能证明硬件曝光时间或亚帧同步。

复核要求相邻采样间两指中点移动至少 15 mm 的每一步，其旧图错配误差中位数都要超过 5 mm，且至少要有两步可供对照。模型端空手抬升实验的 4 步未通过该项。工具保留非零退出码，并在报告的 `failed_control_steps` 列出所有失败步骤。`previous_hits_1mm` 另列旧图与当前手指几何吻合的射线数，便于定位原因。详见[开爪对照](https://github.com/zengxiong111/tron2-fast-rua/blob/tron2/VISION.zh-CN.md)。

## 遮挡对定位的影响

[独立的首末两帧](validation/sam3-5080/)来自同一相机的早期记录，包含步号与关节角，缺少后来增加的完整时钟字段。[定位代码](tron2_robodojo/localize.py)仅使用 RGB-D、内外参与提示词 `scissors`。对 SAM3 掩码中的有效深度点去掉高度离群值，沿物体主轴估计中段，再选一个邻近的真实可见表面点。适用假设是横放的薄长物体。该点和刚体原点定义不同。

| 采样 | 候选数 | 最高分 | 世界坐标中的可见点高度 |
| --- | ---: | ---: | ---: |
| [0.00 s](validation/sam3-5080/sam3-0000.json) | 1 | 0.849 | 773.360 mm |
| [2.32 s](validation/sam3-5080/sam3-2320.json) | 2 | 0.411 | 869.705 mm |

可见点高度变化 96.345 mm，同期刚体原点变化 96.415 mm。末帧的两个候选和手腕遮挡使目标身份存在不确定性。此对照不能推算定位精度或多场景成功率。[颜色基线](validation/sam3-5080/color-0000.json)只找到了部分手柄，没有用它指挥抓取。模型联测只在首帧有唯一合格检测时放行动作。

## 用实测手指位置判断剪刀是否在指间

[空间判断器](tron2_robodojo/spatial.py)只读取 SAM3 的三维可见点、候选质量、同一步的左臂角度、指行程和两指中点。它用独立的正运动学模型计算两指的实际内侧面，再把点投影到手指坐标系。判断随手指姿态变化，不依赖仿真器给出的剪刀位姿。适用范围是本布局下的张开夹爪与单个薄物体。

| 返回值 | 判断 | 两轮抓取如何处理 |
| --- | --- | --- |
| `inside` | 三轴余量都超过缓冲距离 | 允许模型决定是否闭爪 |
| `above` | 点在指尖下方，夹爪高于目标 | 只允许保持张开 |
| `ambiguous` | 临界、横向偏离、手指姿态异常或检测不可靠 | 保持张开，不请求第一轮模型决策 |

要求只有一个候选、得分至少 0.35、实测中点与正运动学偏差小于 1 mm。每个方向的缓冲距离为 2 mm 加中点偏差，再加可见点与估计中心之间的距离。2 mm 是为当前场景选取的保守值，未通过真实相机标定。单个可见点只能判定局部几何关系，不能证明接触或持物稳定。

在已记录的空手抬升中，第 0 步的点位于指尖内侧 4.36 mm，第 4,400 步距边界约 0.35 mm，被判为不确定。第 7,600 步的点低于指尖 130.67 mm。模型原始判断、几何拦截和两次执行反馈见 [Fast-RUA 两轮实测](https://github.com/zengxiong111/tron2-fast-rua/blob/tron2/TURNS.zh-CN.md)。旧版单次动作基线仍可独立运行。

从下节已配置的环境复核一帧，运行前确保定位文件和相机记录来自同一次采集。正式执行还会在 Fast-RUA 端验证图像摘要和回合编号。

```python
import json
import os
from pathlib import Path
from tron2_robodojo.check_rgbd import make_fk
from tron2_robodojo.spatial import classify
from tron2_sim.backends import MODEL_XML

folder = Path("validation/sam3-5080")
sample = json.loads((folder / "result.json").read_text())["samples"][0]
location = json.loads((folder / "sam3-0000.json").read_text())
fk = make_fk(Path(os.environ["TRON2_RUNTIME"]) / MODEL_XML["dach"].relative_to("runtime"))
print(classify(location, sample, fk))
```

## 复现

先按[准备步骤](TRON2.zh-CN.md)设置 `TRON2_RUNTIME` 和 `PYTHONPATH`。从本仓库的 `tron2` 分支运行。采集需要 Pillow 和 Kit，几何检查另需 MuJoCo 及准备好的模型。可将下列几何检查的输入替换成新生成的目录。

```bash
python -m tron2_robodojo.verify_robodojo --pickup --rgbd --out results/capture
python -m tron2_robodojo.check_rgbd validation/rgbd-5080 --out results/recheck.json
python -m unittest discover -s tests/tron2 -v
```

SAM3 另用 Mac CPU、PyTorch 2.15.0、torchvision 0.29.0 和 Transformers 5.27.0 运行。令 `SAM3` 指向本地已获授权的 Transformers 检查点，权重 SHA-256 为 `6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a`。输出目录须为新目录。省略 `--sam3` 只运行颜色基线。

```bash
for step in 0000 2320; do
  python -m tron2_robodojo.localize "validation/sam3-5080/frame-$step.npz" \
    --sam3 "$SAM3" --out "results/locate-$step"
done
```

此处只覆盖固定外部相机和预对准的静止布局。未验证真实 D455/D405 外参、移动腕部相机、自由接近或多视角定位。
