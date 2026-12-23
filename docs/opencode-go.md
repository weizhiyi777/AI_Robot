# 用 OpenCode Go 套餐访问 DeepSeek

## 结论

可以。OpenCode Go 提供 OpenAI Chat Completions 兼容网关，模型目录里有
`deepseek-v4.1-flash`（支持图像输入、结构化输出、reasoning）。项目里的
`DeepSeekClient`（`src/ai_robot/planner/deepseek.py`）已兼容该网关：

- 识别 `OPENCODE_API_KEY`（优先于 `~/.bashrc` 里的旧 `DEEPSEEK_API_KEY`）；
- 使用 Go 网关 `https://opencode.ai/inference/go/openai/v1`；
- 默认模型 `deepseek-v4.1-flash`；
- 自动附带：
  - `Authorization: Bearer <key>`
  - `x-opencode-session: ses_...`（每个客户端稳定 session，满足 Go 路由/缓存要求）
  - 非通用 HTTP 库的 `User-Agent: AI_Robot/0.1 ...`

## 配置步骤

### 方式 A（推荐，零 API key）：直接复用本机 OpenCode CLI 登录

本机 OpenCode CLI 已登录账号（`opencode auth list` 显示 `OpenCode ... stored`），
其存储的 OAuth access token 实测可直接访问 Go 网关（`billing_source=go`）。
在 `~/.bashrc` 加：

```bash
export OPENCODE_USE_CLI=1
```

`load_deepseek_config()` 会只读 `~/.local/share/opencode/opencode.db` 的
`credential` 表，取 `integration_id=opencode` 的 OAuth access token，并自动用
Go 网关和 `deepseek-v4.1-flash`。该方式**优先于旧的 `DEEPSEEK_API_KEY`**；
token 过期时会自动回退到其他已配置的 key（或需要重新登录 OpenCode CLI）。
本机已启用此方式。

### 方式 B：使用 OpenCode Console API key

1. 登录 OpenCode Console（https://opencode.ai/console ），确认工作区已有
   Go / Go Plus / Go Teams 订阅。
2. 在 Console 账号菜单的 **API keys** 里创建 personal API key（形如
   `oc_sk_...`，只显示一次，复制保存）。
3. 检查隐私设置：`DeepSeek V4.1 Flash 1214` 需要在 **Settings › Privacy ›
   Regions** 中允许 **Global**（从中国发请求时未保存过隐私设置的 workspace
   通常默认允许 Global；如果被限制在 Europe & US 会返回 403）。
4. 在本机 `~/.bashrc` 里加：

```bash
export OPENCODE_API_KEY=oc_sk_你的key
```

一般不需要再写 `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL`，代码会自动使用：

```text
base_url = https://opencode.ai/inference/go/openai/v1
model    = deepseek-v4.1-flash
```

如需显式指定或切换模型：

```bash
export OPENCODE_API_KEY=oc_sk_你的key
export OPENCODE_BASE_URL=https://opencode.ai/inference/go/openai/v1
export OPENCODE_MODEL=deepseek-v4.1-flash
# 可选：若没配置过这些，默认已由 Go 网关自动填充
```

如果临时想回到 DeepSeek 官方 API，保留原来的 `DEEPSEEK_API_KEY` 并临时
`unset OPENCODE_API_KEY` 即可；显式设置的 `OPENCODE_API_KEY` 优先。

## 验证

```bash
source ~/.bashrc
cd /root/Code/AI_Robot
.venv-libero/bin/python -u - <<'PY'
from ai_robot.planner.deepseek import load_deepseek_config, DeepSeekClient
k, b, m = load_deepseek_config()
print("base_url =", b)
print("model    =", m)
print("key_prefix =", (k or "")[:6] + "...")
c = DeepSeekClient()
print("headers keys =", sorted(c._headers().keys()))
PY
```

当前配置已实测：

```text
base_url = https://opencode.ai/inference/go/openai/v1
model    = deepseek-v4.1-flash
key_type = oauth_st (OpenCode CLI stored login)
HTTP 200, billing_source=go
文本 chat_json 与 256x256 腕相机图像输入均可正常返回 JSON
```

再用一条最小请求验证（会消耗少量 Go 配额）：

```bash
.venv-libero/bin/python -u - <<'PY'
from ai_robot.planner.deepseek import DeepSeekClient
c = DeepSeekClient()
r = c.chat_json([{"role":"user","content":"只输出 JSON: {\"ok\":true}"}], max_tokens=32)
print(r.content)
PY
```

## 注意

- 默认 `DEEPSEEK_REASONING_EFFORT=none` 会发送 `reasoning_effort="none"`；
  如果 Go 网关/模型拒绝该字段，可设置 `DEEPSEEK_REASONING_EFFORT=default`
  让客户端省略该字段（使用模型默认行为），或设为 `low`/`high`。
- Go 的配额是 5 小时窗口 20%、每周 50%、每月 100%；如果触发限流，可临时
  切回官方 `DEEPSEEK_API_KEY`，或按 OpenCode 文档在 Console 开启 Use balance。
- 不要把 key 写进代码或提交到 git；只放 `~/.bashrc` 或环境变量。
