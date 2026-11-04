# UI-Venus 系统提示词注入（引擎侧设计）

## 1. 背景

发布域每步把 `buildInstruction` 的结果作为 `instruction` 传给引擎。UI-Venus 的
`system_prompt(instruction)` 把它塞进 system 末尾的 `### User Task`，导致两个问题：

- **重复**：同一段文字同时出现在 system 的 `### User Task` 和 user 轮次的 `Task:`；
- **缓存失效**：system 每步都变，渲染序列第 0 个 token 就变，前缀缓存永不命中。

Fara 的 system 是固定协议、任务只放 user，缓存能命中；本次只改 UI-Venus，Fara 不动。

## 2. 目标

- **引擎独占固定协议**：角色、可用动作、输出格式、guidelines 由引擎写死，调用方不可改。
- **调用方注入系统文本**：调用方设置"本次任务是什么"（会话级稳定），引擎把它放进 `### User Task`。
- **每步进展只进 user 轮次**：feedback、当前子目标、已完成/跳过不再进 system。

## 3. 契约（只增不删）

### load

```json
{"op": "load", "call_id": "...", "system": "稳定任务文本（可选，≤ 8192 字符）"}
```

- `system` 可选、字符串、会话级稳定；未传时沿用旧行为（首轮 `instruction` 当任务）。
- 非法形状 → `TypeError`；超长 → `SYSTEM_TOO_LARGE`。

### infer

```json
{"op": "infer", "call_id": "...", "kwargs": {"instruction": "...", "screenshot_base64": "...", "system": "（可选）"}}
```

- 会话已有 `system` 时，`infer` 可省略；引擎自动用会话里的。
- 会话内传入**不同**的 `system` → `SYSTEM_CHANGED`（改系统文本必然打断前缀缓存，直接拒绝）。
- 无会话（一次性 `infer`）时 `system` 随调用生效。

### 组合

```
system = PROTOCOL + "\n\n### User Task\n" + (system ?? instruction)
```

`PROTOCOL` 是原 `PROMPT` 去掉末尾 `### User Task\n{task}` 的固定部分。拼接结果与旧
`PROMPT.format(current_date=..., task=...)` **逐字节一致**：任务仍在末尾（模型训练时的位置），
没有结构变化，只有"谁来填这段文本"变了。

## 4. 缓存

system 在会话内稳定 + user 轮次严格追加 → 首轮载入后每一步都能命中前缀。
发布域后续把稳定任务放 `load.system`、每步进展放 `instruction`，即可拿到这个收益。

## 5. 迁移顺序

1. **先改引擎（本文）**：新增 `system` 入参；无 `system` 时行为与现在逐字节一致，旧调用不受影响。
2. 引擎验证通过后，发布域在 `load` 传稳定任务、`infer` 继续传每步 `instruction`。
3. 发布域验证通过后，再决定是否移除"无 system 时用 instruction"的旧兼容。

## 6. 验证

- 单测：`compose_system(task)` 与旧 `PROMPT.format(...)` 逐字节一致；`system_prompt(system)` 的文本在末尾；长度上限；`messages_for(..., system=...)` 用注入文本。
- 会话：`load(system)` → `infer` 不带 → system 不变；`infer` 带不同 `system` → `SYSTEM_CHANGED`。
- 真实探针：UIVenus 载入后两轮不同 `instruction`，日志出现"前缀缓存命中"，且两轮 system 前缀相同。

## 7. 风险

- **位置**：任务仍在 system 末尾，无新增风险。
- **稳定性**：会话内换 system 会打断缓存，故直接拒绝而不是静默接受。
- **Fara**：不在本次范围，保持原样。

## 8. 引擎侧验收结果（2026-11-04）

滚动更新 engines（229→243）后执行真实探针：

- `load {system:"本次任务：…抖音…"}` → 执行日志 `instruction=第 1 步：填写标题。 … system=本次任务：…`，调用方文本已进入 system。
- 第二轮 `infer`（不带 `system`，带 history）→ `前缀缓存命中：复用 2809 tokens，新增 1262 tokens（跳过 1 张历史截图，仅编码 1 张）`。
- 会话内用不同 `system` 再 `load` → `execution_failed`：`SYSTEM_CHANGED 会话已建立，不能更换系统提示词`。
- `unload` → `released:true`；`ping` 回到 `slot_held=false / sessions=0`，显存释放。
- 单测 15 项全过（`test_ui_venus_actions` / `test_fara_actions` / `test_system_injection` / `test_session_owner_instance`）；
  `compose_system` 与旧 `PROMPT.format(...)` 逐字节一致（新增用例覆盖）。

注意：探针用的是合成任务 + 随机截图，第二轮 313s 是模型长 CoT（生成预算内）导致的，不是缓存路径变慢。
真实提示词下的输出长度与耗时，要在发布域接入后的 A/B 里测。

## 9. 发布域接入（2026-11-04）

- `node/instruction.mjs` 拆成两层：
  - `buildTaskSystem()`：会话级稳定约定（角色、分组范围、数据词、编辑器复用、可选跳过、不重复），进 `load.system`；
  - `buildInstruction()`：每步的阶段、子目标、已完成/跳过、全部已执行操作、上一步回执、文件与修复提示，进 user 轮次。
- `vision.ensureSession()` 的 `load` 带上 `system: buildTaskSystem()`。
- 单测 85 项全过（新增 `instruction-split`；`resilience` 增加 "载入会话必须带稳定系统提示词" 断言）。
- 滚动更新 publishers 242→244：16 路由、`ping` ready、冒烟通过。
- **待做**：真实私密草稿 A/B（缓存命中率、输出长度、动作质量）。
