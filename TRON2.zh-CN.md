# TRON2 在 RoboDojo 中抓取剪刀

本分支基于 Fast-RUA 指定的 [RoboDojo 09bd5f5](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/09bd5f5e762b949f5858ece31347ce62057b3a5e)。上游原来的 X5 任务入口保持原样。[TRON2 启动器](tron2_robodojo/verify_robodojo.py)在自己的进程中注册 DACH_TRON2A 的左右臂，两侧共用一个固定基座的 Articulation，使用原生 General Pickup 的复位、场景稳定性检查与奖励。

## 仿真与控制框架

[![TRON2 仿真与控制框架图。夹爪位置目标直接写入 Isaac Lab，抬升轨迹经预检后送入原厂控制器，仿真适配层写入力矩并回传关节状态。](docs/tron2/architecture.svg)](docs/tron2/architecture.svg)

[场景启动器](tron2_robodojo/verify_robodojo.py)在布局 0 中加载双臂和剪刀。[动作分发](tron2_robodojo/robodojo_scissors.py)把夹爪位置目标与手臂轨迹分开处理。只有发起抬升时才调用[轨迹预检](tron2_robodojo/scissor_guard.py)。

[宿主循环](tron2_robodojo/robodojo_control.py)每步写入力矩和夹爪目标，调用一次 `env.sim_step()`，再读回关节状态。每 40 步调用一次策略并判分。[固定相机](tron2_robodojo/rgbd.py)按独立的采样计划保存 RGB-D，采图时物理步号保持不变。

[相机与 SAM3 实测](VISION.zh-CN.md)记录了深度复核和遮挡对照。[Fast-RUA 两轮框架图](https://github.com/zengxiong111/tron2-fast-rua/blob/tron2/docs/tron2/turns.svg)和[执行记录](https://github.com/zengxiong111/tron2-fast-rua/blob/tron2/TURNS.zh-CN.md)展示如何在闭爪后重新观测，再决定是否抬升。下文的脚本基线未启用相机。

## 复测结果

2026 年 12 月 23 日，在 Ubuntu RTX 5080 主机上从本分支目录加载任务，使用 Isaac Lab 2.3.0、Isaac Sim 5.1.0、CPU PhysX、QEMU TCG 和原厂 V2.8.7 Arm 控制器。[单次实测](validation/pickup-5080.json)共 2,360 个物理步，剪刀抬高 100.082 mm，第 59 次判分得到奖励 1。8 个干扰物在 25 Hz 检查点的最大升高量约为 0.00012 mm。进程正常退出。Ubuntu 主机的 18 项适配测试也全部通过。

原场景采用布局 0，夹爪从已对准剪刀的位置开始。只验证夹闭和抬升。原生判分在目标升高严格超过 10 cm 时立即结束，清理会话时未执行完的指令会标记为 `reset/episode_ended`。判断任务成功看 `episode.done`、`episode.success` 和 `episode.reward`。附加指标 `pickup_passed` 还要求其他物体的采样升高量不超过 5 cm。传感器、任意目标定位、双臂自碰撞与共享世界多环境复位没有在此处验收。

## 上抬前的检查

新版本的 `--pickup` 需要 MuJoCo Python 包，Ubuntu 实测用 3.14.0。[检查器](tron2_robodojo/scissor_guard.py)单独读取已经放置好的 DACH 模型、布局 0 的固定桌面和发令时实测的两指行程。检查器只计算几何，Isaac Lab 负责物理。提交上抬动作前，原有 PathValidator 检查两腕联合限位、双臂之间及手臂与桌面的间距，要求留出 1 mm。碰撞采样的最大时间间隔为 10 ms，单轴最大步幅为 0.01 rad。检查不覆盖两采样点之间的连续碰撞、同一手臂内部、持物和桌面杂物，也未计入执行时跟踪误差。

[带相机和模型的复测](validation/guarded-pickup-5080.json)在第 4,240 步执行预检，记录 `lift_preflight.status=passed`，控制器不再把联合腕限位与碰撞列为未检查项。5,800 步时剪刀升高 100.032 mm，官方奖励为 1。之前无相机的基线和第一批视觉试验早于此次接入。运行[模型回归](tests/tron2/test_scissor_guard.py)需设置 `TRON2_RUNTIME` 并准备 DACH。开口、中间及接近闭合三种手指行程的轨迹通过，穿桌、双臂交叉碰撞及右腕越界的反例均被拒绝。

## 在 Ubuntu 主机复现

准备好 Isaac Lab 2.3.0、Isaac Sim 5.1、`isaaclab_tasks` 和 QEMU。下面在同一个 Bash 会话中操作。已有相应目录时跳过克隆。使用 [TRON2-Mani-Sim 4314769](https://github.com/zengxiong111/tron2-mani-sim/tree/4314769dd67dfd06c1c87b743c828fc47d598400) 提供的模型导入接口。

```bash
git clone -b codex/embedded-control-runtime https://github.com/zengxiong111/tron2-mani-sim.git tron2-sim
git clone -b tron2 https://github.com/zengxiong111/tron2-robodojo.git
export SIM="$PWD/tron2-sim" DOJO="$PWD/tron2-robodojo"
git -C "$DOJO" submodule update --init XPolicyLab
export TRON2_RUNTIME="$SIM/runtime"
export PYTHONPATH="$DOJO:$SIM:$DOJO/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

先按[控制器准备说明](https://github.com/zengxiong111/tron2-mani-sim/blob/4314769dd67dfd06c1c87b743c828fc47d598400/README.zh-CN.md)在 `$SIM` 下准备好 `runtime/build`。依赖版本与警告见[原始验证报告](https://github.com/zengxiong111/tron2-mani-sim/blob/4314769dd67dfd06c1c87b743c828fc47d598400/validation/isaac-robodojo.zh-CN.md)。本次只用 XPolicyLab 的客户端模块，未启动策略网络服务、相机或 cuRobo。安装了 `huggingface_hub` 后，用下面的命令下载布局及其依赖并核对全部 113 个文件。固件与资产均需另行获取。

```bash
export MANIFEST="$SIM/validation/artifacts/isaac-pickup-20261223/SHA256SUMS"
python - <<'PY'
from huggingface_hub import hf_hub_download
import os
from pathlib import Path
for line in Path(os.environ["MANIFEST"]).read_text().splitlines():
    _, name = line.split("  ", 1)
    hf_hub_download("RoboDojo-Benchmark/RoboDojo", name, repo_type="dataset",
                    revision="7289160159f99f9a65d3dc56921b053e14676326", local_dir=os.environ["DOJO"])
PY
(cd "$DOJO" && sha256sum -c -) < "$MANIFEST"
cd "$DOJO"
python -m unittest discover -s tests/tron2 -v
python -m tron2_robodojo.verify_robodojo --out results/elbows
python -m tron2_robodojo.verify_robodojo --pickup --out results/pickup
```

每次使用新的输出目录。第一条仿真命令只做双肘往返，预期奖励为 0。第二条命令执行[夹爪动作和抬升轨迹](tron2_robodojo/robodojo_scissors.py)。每次检查退出码和输出的 `result.json`。集成成功和任务得分分别记录。

## 传入外部动作

[Fast-RUA 示例](https://github.com/zengxiong111/tron2-fast-rua/tree/tron2/src/fast_rua/envs/tron2)使用的同一个入口也可从 Python 调用。每次在独立进程执行，Kit 退出后读取结果文件。

```python
from tron2_robodojo.verify_robodojo import run_pickup

def policy(obs):
    if obs["step"] == 160:
        return {"gripper": "close"}
    if obs["step"] == 800:
        return {"arm": "lift"}
    return {}

run_pickup(policy, out="results/callback")
```

[宿主循环](tron2_robodojo/robodojo_control.py)每 1 ms 推进一次物理，每 40 步调用一次策略。回调只收到步号、左右各 7 个关节角（弧度）和两指行程（米）。`gripper` 支持 `open`、`close`、`hold`，`arm` 支持一次预设 `lift` 或 `hold`。省略的字段沿用当前命令。回调同步执行，长时间推理会暂停物理反馈。物体位姿保留给宿主判分与诊断。此接口只对可信 Python 代码开放。

上游使用 MIT 许可。TRON2 适配目录及其测试的许可和来源见 [LICENSE](tron2_robodojo/LICENSE) 与 [NOTICE](tron2_robodojo/NOTICE)。
