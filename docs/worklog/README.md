# G2 Policy Protocol 工作记录

## 当前状态

2026-12-06 · Antigravity · `g2-dc` · `main`（基于 `2dd9c2e`）。`g2.policy.v3` 握手 `action_spec` 新增必填 `source`（`action` / `state`），由 `policy_capabilities()` 从 checkpoint 配置自动推导，供客户端按动作来源显式选择位姿前瞻补偿（配对 `wholebody`）。`g2-policy-protocol` 391 项单测与 `ruff`、`wholebody` 离线回归全部通过；GPU 侧需同步拉取并重启推理服务。
[握手 action_spec.source](records/2026-12-06-action-spec-source.md) · [合并验证](records/2026-11-25-consolidate-protocol-branches.md)

[待办](todo.md)
