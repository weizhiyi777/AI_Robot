# 云端环境归档与恢复（2026-12-21 实例释放前归档）

> 2026-12-22 更新：P5-2 分层混合执行（完整 hybrid spatial **8/10**）的进展、消融结果与关键日志已记录在 [`../hybrid-p5-2.md`](../hybrid-p5-2.md) 及本目录 `hybrid_spatial_results/`。

## 已归档资产

### 1. 代码（三端同步）
本地 = GitHub = 云端，见 git log。核心：`src/ai_robot/vla/`、`src/ai_robot/skills/vla_skill.py`、
`eval/libero_eval.py --exec-mode {hand,vla}`。

### 2. 评测报告 + 日志
本地 `artifacts/cloud_rescue/`（17 份 eval JSON + 12 份 eval 日志）。
含：gt 档 60%、image v2 档 55%、**vla object 档 8/10**、vla spatial 0/10（诊断中）。

### 3. 环境配方（本目录，已 push）
- `req-libero.txt` / `req-openvla.txt`：两个 venv 的 pip freeze（锁版本铁律见 git log）
- `diag_vla.py` / `diag_vla2.py`：VLA 行为诊断（EEF/物体/gripper 轨迹 + 存帧）
- `smoke_openvla2.py`：P5-0 int8/int4 冒烟
- `run_official_eval.py`：官方 run_libero_eval 对照实验 wrapper（含 tf/tfds/tfg/dlimp
  万能 meta_path stub + weights_only wrap + 视频禁用）
- `vla_vision_check.py`：DeepSeek 视觉分析失败帧
- `dl_spatial.sh`：hf-mirror 直下 moojink spatial 全套（绕过 hf CLI 502）

### 4. 模型权重 33G（阿里云盘 /Private_Cloud/AI_Robot/）
| 包 | 大小 | 内容 |
|---|---|---|
| `oft-object.tar` | 15.94G | OpenVLA-OFT object 官方全套（4 safetensors + action_head/proprio_projector .pt + 统计）|
| `oft-spatial.tar` | 15.45G | OpenVLA-OFT spatial 官方全套（moojink 源，勿用 VesperLee 搬运——head 不同源）|
| `openvla_extras.tar` | 2.29G | openvla-7b 原始版 + lora-spatial（调研用，非正式评测）|

## 新实例恢复步骤

```bash
# 1. 装网盘工具并登录（恒源云控制台账号）
curl -L https://download.gpushare.com/download/gpushare-cli-linux -o /usr/local/bin/gpushare-cli
chmod u+x /usr/local/bin/gpushare-cli
gpushare-cli login -u=<恒源云账号> -p=<密码>

# 2. 拉回模型（~20 分钟/15G，阿里云盘不限速）
mkdir -p /hy-tmp/models
gpushare-cli ali down /Private_Cloud/AI_Robot/oft-object.tar  /hy-tmp/models/
gpushare-cli ali down /Private_Cloud/AI_Robot/oft-spatial.tar /hy-tmp/models/
gpushare-cli ali down /Private_Cloud/AI_Robot/openvla_extras.tar /hy-tmp/models/
tar xf /hy-tmp/models/oft-object.tar  -C /hy-tmp/models/
tar xf /hy-tmp/models/oft-spatial.tar -C /hy-tmp/models/
tar xf /hy-tmp/models/openvla_extras.tar -C /hy-tmp/models/

# 3. 代码（三端同步）
git clone https://github.com/weizhiyi777/AI_Robot.git && cd AI_Robot
# 重装环境按 scripts/setup_libero_env.sh + docs/env_freeze/req-*.txt 锁版本

# 4. 评测（模型默认读 /hy-tmp/models/oft-object，环境变量 OPENVLA_MODEL_DIR 可切换）
.venv-libero/bin/python -m ai_robot.eval.libero_eval \
  --suite libero_object --tasks all --exec-mode vla
```

## 关键坑（详见 git log）
- LIBERO init states：torch 2.6 默认 `weights_only=True` 崩 → `compat.ensure_torch` 已 wrap
- VesperLee spatial 搬运与 moojink .pt 不同源 → 行为异常，必须用 moojink 全套
- hf-mirror API 间歇 502 → 用 curl 直下 resolve 端点（见 dl_spatial.sh）
- py3.10：accelerate==1.15.0、peft==0.21.3（高版本要 py≥3.11）

## 2026-12-22/23 P5-2 环境补充备份（阿里云盘 `/Private_Cloud/AI_Robot/`）

本次除模型 tar / CUDA wheels 外，新增两份环境备份：

| 文件 | 大小 | 内容 |
|---|---:|---|
| `AI_Robot_venv_libero_20261222.tar.gz` | 4.0 GB | 完整 `.venv-libero/`（含 `openvla_stubs.py` 与 `.pth`）+ `third_party/LIBERO/`（commit `8f1084e`） |
| `AI_Robot_env_extras_20261222.tar.gz` | 0.8 MB | `openvla-oft` 源码 checkout（commit `e4287e9`）、`openvla_stubs.py`、`.pth`、当前 `pip freeze`、`~/.libero/config.yaml`、pipy/conda 配置、脱敏 `~/.bashrc`、恢复说明 |
| `AI_Robot_bbafb15.bundle` | 27 MB | 云端提交 `bbafb15` 的 git bundle 备份 |

### 推荐恢复方式（免重建 venv）

```bash
# 1) 代码
git clone https://github.com/weizhiyi777/AI_Robot.git && cd AI_Robot

# 2) 模型（如需重新下载）
gpushare-cli ali down /Private_Cloud/AI_Robot/oft-spatial.tar /hy-tmp/models/
gpushare-cli ali down /Private_Cloud/AI_Robot/oft-object.tar  /hy-tmp/models/
gpushare-cli ali down /Private_Cloud/AI_Robot/openvla_extras.tar /hy-tmp/models/
tar xf /hy-tmp/models/oft-spatial.tar -C /hy-tmp/models/
tar xf /hy-tmp/models/oft-object.tar  -C /hy-tmp/models/
tar xf /hy-tmp/models/openvla_extras.tar -C /hy-tmp/models/

# 3) 完整 venv + LIBERO 资产（必须解压到 /root/Code/AI_Robot）
gpushare-cli ali down /Private_Cloud/AI_Robot/AI_Robot_venv_libero_20261222.tar.gz /hy-tmp/
tar xzf /hy-tmp/AI_Robot_venv_libero_20261222.tar.gz

# 4) openvla-oft 源码（固定路径 /hy-tmp/openvla-oft，供 openvla_oft.pth 使用）
gpushare-cli ali down /Private_Cloud/AI_Robot/AI_Robot_env_extras_20261222.tar.gz /hy-tmp/
mkdir -p /hy-tmp/env_extras && tar xzf /hy-tmp/AI_Robot_env_extras_20261222.tar.gz -C /hy-tmp/env_extras
cp -a /hy-tmp/env_extras/AI_Robot_env_extras_20261222/openvla-oft /hy-tmp/openvla-oft

# 5) 配置与密钥（密钥不在备份包中，需手工填写）
cp /hy-tmp/env_extras/AI_Robot_env_extras_20261222/configs/libero-config.yaml ~/.libero/config.yaml
echo 'export DEEPSEEK_API_KEY="<YOUR_DEEPSEEK_API_KEY>"' >> ~/.bashrc
source ~/.bashrc
```

### 版本与口径记录

- Python 3.10.12；`mujoco==3.2.3`、`robosuite==1.4.1`、`numpy==1.26.4`
- 当前实际 `.venv-libero` 依赖冻结：`docs/env_freeze/req-libero-vla.txt`（与旧 `req-libero.txt`/`req-openvla.txt` 有差异，以新文件为准；`openvla_stubs.py` 已同步入库）
- openvla-oft：`e4287e9`；LIBERO：`8f1084e`；模型：`moojink` OpenVLA-OFT spatial 全套
- DeepSeek Key 只在云端 `~/.bashrc`，**不要提交到仓库**；P5-2 进展与评测见 `docs/hybrid-p5-2.md`

