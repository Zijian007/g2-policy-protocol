# 握手 `action_spec.source` 声明（`action` / `state`）

- 日期：2026-12-06
- 作者：Antigravity
- 机器：`g2-dc`
- 分支：`main`（基于 `2dd9c2e`）
- 环境：`/home/agi/.venv`（Python 3.10）
- 类型：协议扩展

## 改动摘要

- [types.py](../../../src/g2_policy_protocol/types.py)：新增 `ACTION_SOURCES = ("action", "state")`，`ActionSpec` 增加必填字段 `source`。
- [contracts/policy.py](../../../src/g2_policy_protocol/contracts/policy.py)：新增 `action_source(policy)`，返回当前激活动作分支的 `source`。
- [protocol.py](../../../src/g2_policy_protocol/protocol.py)：`build_action_spec(..., source="action")` 与 `validate_metadata()` 强校验 `action_spec.source`。
- [capabilities.py](../../../src/g2_policy_protocol/capabilities.py)：`policy_capabilities()` 自动从 checkpoint 的 `policy_contract` 推导 `action_spec.source`（OpenPI 与 LeRobot 服务端自动复用，无需改业务代码）。
- [protocol.md](../../protocol.md)：补充 `action_spec.source` 语义说明。
- 单测：[test_protocol.py](../../../tests/test_protocol.py)、[test_policy_config.py](../../../tests/test_policy_config.py)。

## 验证结果（`g2-dc`）

- `bash g2_wzj_docs/ops/setup/test-workspace.sh g2-policy-protocol wholebody`：**通过**（`g2-policy-protocol` 391 passed；`wholebody` 7/7 组通过；0 失败，0 跳过）。
- `ruff check g2-policy-protocol`：**All checks passed!**
- 联调注意：GPU 侧需 `git pull` `g2-policy-protocol` 并重启推理服务，确保握手字段一致。
