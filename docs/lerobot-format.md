# G2 LeRobot 数据格式规范

本文规范 **G2 导出后的 LeRobot logical schema**：列名、维度、向量布局、相机 key、坐标系和 state/action 语义。

先看下面的完整 schema，再看后面的逐项解释。

## 1. 完整 schema

下面是 G2 LeRobot 格式的字段总览。`feature_catalog` 是完整字段集合；某个数据集实际需要哪些字段，由 policy 配置决定，见[必需字段](#7-必需字段)。

```yaml
g2_lerobot:
  # G2 logical schema id，不是 LeRobot 的物理存储版本
  schema_id: g2_lerobot_keys_v3
  storage: v2.1 | v3.0

  feature_catalog:
    state:
      joint:
        key: state.joint
        shape: [16]
        layout: [left_joint_1..7, left_gripper, right_joint_1..7, right_gripper]
      pose:
        key: state.pose
        shape: [20]
        layout: [left_xyz, left_rot6d, left_gripper,
                 right_xyz, right_rot6d, right_gripper]
      torso:
        key: state.torso
        shape: [5]
      head:
        key: state.head
        shape: [3]
      arm_base:
        key: state.arm_base
        shape: [9]
        layout: [arm_base_xyz, arm_base_rot6d]
      body_effort:
        key: state.body_effort
        shape: [22]
        layout: [idx01..05, idx21..27, idx61..67, idx11..13]
      body_motor_velocity:
        key: state.body_motor_velocity
        shape: [22]
        layout: [idx01..05, idx21..27, idx61..67, idx11..13]
      body_motor_current:
        key: state.body_motor_current
        shape: [22]
        layout: [idx01..05, idx21..27, idx61..67, idx11..13]
      ee_wrench:
        key: state.ee_wrench
        shape: [12]
        layout: [left_fx..left_tz, right_fx..right_tz]
      ee_twist:
        key: state.ee_twist
        shape: [12]
        layout: [left_vx..left_wz, right_vx..right_wz]
      arm_disturbance_force:
        key: state.arm_disturbance_force
        shape: [14]
        layout: [left_joint_1..7, right_joint_1..7]

    action:
      joint:
        key: action.joint
        shape: [16]
        layout: [left_joint_1..7, left_gripper, right_joint_1..7, right_gripper]
      pose:
        key: action.pose
        shape: [20]
        layout: [left_xyz, left_rot6d, left_gripper,
                 right_xyz, right_rot6d, right_gripper]
      torso:
        key: action.torso
        shape: [5]
      head:
        key: action.head
        shape: [3]

    images:
      head_color: observation.images.head_color
      hand_left_color: observation.images.hand_left_color
      hand_right_color: observation.images.hand_right_color

  vector_layout:
    joint_16:
      0..6: left_joint_1..7
      7: left_gripper
      8..14: right_joint_1..7
      15: right_gripper

    pose_20:
      0..2: left_xyz
      3..8: left_rot6d_0..5
      9: left_gripper
      10..12: right_xyz
      13..18: right_rot6d_0..5
      19: right_gripper

    arm_base_9:
      0..2: arm_base_xyz
      3..8: arm_base_rot6d_0..5

  conventions:
    pose_frame: base_link
    action_parent_frame: base_link
    ee_frame: flange / arm_*_end_link
    rotation: rot6d
    gripper:
      field: close_01
      range: [0, 1]
      0: open
      1: closed

  metadata:
    wholebody_export:
      ee_frame: flange
      rotation: rot6d
      pose_frame: base_link
      action_parent_frame: base_link
      action_supervision: command
```

这个 schema 中最关键的事实是：

```text
state.pose / action.pose
= base_link 坐标系下的 flange / arm_*_end_link 位姿
= xyz + rot6d + gripper
```

它们不是夹爪 TCP 位姿，也不是左右臂局部坐标系下的位姿。

## 2. 格式边界

```text
Wholebody 采集 G2 快照与相机 JPEG
        │  G2 插件投影并组装数据行
        ▼
G2 LeRobot 业务列               ← g2-policy-protocol 定义
  state.* / action.* / observation.images.*
        │  episode_recorder 整理并写入
        ▼
LeRobot v2.1 / v3.0 物理目录
  meta/ + data/ + videos/
```

G2 业务列由训练、回放和部署共用。当前录制过程由 `g2_data_collect` 的 G2 插件与通用录制服务 `episode_recorder` 协作完成，直接写入 v2.1 / v3.0。数采入口与离线工具见 [g2_data_collect](../../g2_data_collect/README.md)，追加契约与提交恢复见 [episode_recorder 配置与恢复](../../episode_recorder/README.md#配置与恢复)。

## 3. Feature 解释

### 3.1 双臂 joint

`state.joint` 和 `action.joint` 都是 16 维：

```text
0..6    left_joint_1 ... left_joint_7
7       left_gripper
8..14   right_joint_1 ... right_joint_7
15      right_gripper
```

关节单位是 rad。夹爪使用 `close_01`：

```text
0 = open
1 = closed
```

### 3.2 双臂 pose

`state.pose` 和 `action.pose` 都是 20 维：

```text
0..2    left_x, left_y, left_z
3..8    left_rot6d_0 ... left_rot6d_5
9       left_gripper

10..12  right_x, right_y, right_z
13..18  right_rot6d_0 ... right_rot6d_5
19      right_gripper
```

坐标和末端约定在 schema 中已经固定：

```text
position / rotation frame: base_link
EE frame:                  flange / arm_*_end_link
rotation representation:   rot6d
```

Wholebody 快照使用四元数 `orientation_wxyz`，LeRobot 的位姿列使用 `rot6d`。

对每侧法兰，令 `R = R_base_flange`，则旋转编码为：

```text
R = [x_axis_in_base, y_axis_in_base, z_axis_in_base]
rot6d = [R00, R10, R20, R01, R11, R21]
```

前三个旋转分量是法兰局部 X 轴在 `base_link` 中的方向，后三个是局部 Y 轴；解码时正交化并用 `Z = X × Y` 恢复右手系。它们是轴方向，不是欧拉角，也不是额外的位置坐标。 [旋转实现](../src/g2_policy_protocol/processing/geometry.py)

### 3.3 身体其他部件

```text
state.torso    [5]   腰部实测关节
action.torso   [5]   腰部目标
state.head     [3]   头部实测关节
action.head    [3]   头部目标
state.arm_base [9]   arm_base_link 在 base_link 下的 xyz + rot6d
```

`state.arm_base` 只在 policy 内部使用 `arm_base_link` 参考系时必需。

### 3.4 上身动力学与末端接触状态（可选遥测列）

```text
state.body_effort           [22]  全上身 22 轴实测关节力矩 (N·m)
state.body_motor_velocity   [22]  全上身 22 轴实测电机速度 (rad/s)
state.body_motor_current    [22]  全上身 22 轴实测电机电流 (A)
state.ee_wrench             [12]  左右法兰 6D 力/力矩 [left fx..tz, right fx..tz] (N / N·m)
state.ee_twist              [12]  左右法兰 6D 速度 [left vx..wz, right vx..wz] (m/s / rad/s)
state.arm_disturbance_force [14]  左右臂 14 轴外扰力矩 [left 1..7, right 1..7] (N·m)
```

全上身 22 轴固定按 `torso(idx01..05) + left_arm(idx21..27) + right_arm(idx61..67) + head(idx11..13)` 顺序排列。`state.ee_wrench` 与 `state.ee_twist` 与 `state.pose` 同源，均对应左右末端法兰 `arm_l_end_link` / `arm_r_end_link`。

### 3.5 图像

相机短名映射为：

```text
head_color       -> observation.images.head_color
hand_left_color  -> observation.images.hand_left_color
hand_right_color -> observation.images.hand_right_color
```

具体 policy 需要哪些相机，由 policy 配置决定；名称必须使用上述逻辑 key。

## 4. 坐标系和动作语义

### 4.1 磁盘上的 canonical 坐标系

包含 pose 的数据集必须按以下语义解释：

```text
pose_frame:          base_link
action_parent_frame: base_link
EE frame:            flange / arm_*_end_link
```

因此：

- `state.pose` 是 `base_link` 下的实测末端法兰位姿。
- `action.pose` 是 `base_link` 下的末端法兰目标。
- 位姿不是在左臂或右臂局部坐标系下表达的。
- 位姿不是夹爪 TCP 位姿。

wholebody 新录制也统一到 `base_link`：

- VR 跟随、滤波和限幅后的法兰目标写入前转换到 `base_link`，不是头显手柄原始位姿。
- Gello 激活侧的腰与臂 joint command 先做 FK，再得到 `base_link` 下的法兰目标。
- 实测 pose 是 `arm_*_end_link` 在 `base_link` 下的位姿。

父系转换不改变法兰参考点；时间对齐和四元数到 rot6d 的编码也不应用夹爪外参。v2.1 与 v3.0 使用同一几何语义。`ee_frame: flange` 描述被记录的末端坐标系，`pose_frame: base_link` 描述表达该位姿的父系，两者不能互相替代。

#### 左右法兰的局部轴

设 `T_base_flange = [R, p; 0, 1]`，其含义为：

```text
p_base = R_base_flange @ p_flange + p
```

左右分别使用 `R_left` 和 `R_right`。共同父系不要求两侧旋转相同；机械结构或法兰位置镜像，也不要求三个同名局部轴都直接镜像。每侧旋转均应满足 `R.T @ R = I`、`det(R) = +1`；纯反射的行列式为 −1，不能直接当作合法旋转使用。

轴方向由机器人各侧法兰定义和当前姿态决定。本协议不增加右臂轴交换、取反或镜像来使两侧看起来一致。模型内部 `se3` 相对位姿也分别在各侧参考法兰系中表达；同一个局部平移数值不保证对应相同的基座方向。具体机器人安装关系与运动学计算见 [g2_data_collect 遥操宿主与租约](../../g2_data_collect/README.md#遥操宿主与租约)。

### 4.2 模型内部的 `arm_base_link`

模型内部可以选择 `arm_base_link` 作为计算参考系，但不会改变磁盘上的 canonical schema：

```text
磁盘 pose frame:       base_link
模型内部参考系:        base_link 或 arm_base_link
```

使用 `arm_base_link` 时：

```text
dataset 需要 state.arm_base
deployment observation 需要 context.base_to_parent
server 负责模型空间与 base_link 之间的转换
wholebody 最终仍执行 base_link 下的动作
```

### 4.3 state 和 action

```text
state.*  = 实测状态，或由实测关节计算的状态（如 state.arm_base）
action.* = 录制的目标 / command，缺少目标时按采集端规则回退
```

Wholebody 录制按侧使用以下规则：

- `action.pose` 优先使用已有法兰目标；无目标时回退到实测位姿与实测夹爪值。有目标时夹爪优先取指令，缺夹爪指令才取实测。
- VR 默认保留集内松 grip 后的最后目标，因此未激活侧仍可能记录该目标；不能仅凭未激活就认定 `action.pose == state.pose`。
- Gello 激活侧以指令关节 FK 生成法兰目标，未激活且无目标侧回退实测。
- `action.joint` 优先使用关节指令与夹爪指令，缺关节指令时回退到实测关节与夹爪。

目标存在不代表机器人已执行到位。这里的录制规则与 [wire 单臂模型返回完整双臂目标](protocol.md#数据约定) 时未执行侧填当前实测值的规则属于不同边界。实际采样与回退实现见 [g2_data_collect 列定义与采样实现](../../g2_data_collect/src/g2_data_collect/g2_plugin/plugin.py)。

导出默认使用：

```text
action_supervision = command
```

如果训练要使用 measured state 作为 label，应在 policy 配置中选择 `source: state`，不要修改磁盘列的原始语义：

```yaml
policy:
  action:
    pose:
      source: state
```

## 5. Metadata 约定

包含 pose 的数据集应在 `meta/info.json` 的 `wholebody_export` 中保留：

```json
{
  "wholebody_export": {
    "ee_frame": "flange",
    "rotation": "rot6d",
    "pose_frame": "base_link",
    "action_parent_frame": "base_link",
    "action_supervision": "command"
  }
}
```

`validate_dataset_contract()` 会根据 policy 检查相关字段、维度、fps 和这些 metadata 约定。

这些检查不能仅凭元数据证明实际数值来自正确的法兰坐标系。采集端必须保证数值与声明一致；只改 `ee_frame` 或 `pose_frame` 字符串不会转换位姿。

## 6. 快照到业务列

`g2_data_collect` 的 G2 插件按 G2 契约组装关节、位姿和夹爪数值列，声明相机与插值通道并提供帧投影入口。 [G2 采样器](../../g2_data_collect/src/g2_data_collect/g2_plugin/sampler.py) · [G2 录制插件](../../g2_data_collect/src/g2_data_collect/g2_plugin/plugin.py)

## 7. 必需字段

上面的 `feature_catalog` 是完整字段集合，不代表每个数据集都必须包含所有字段。`validate_dataset_contract()` 会根据 policy 计算必需字段。

### Pose policy

通常需要：

```text
state.pose
action.pose
所需的 observation.images.*
```

即使训练 label 选择 `action.pose.source: state`，`action.pose` command 列仍可能作为 command/reference 使用。

### Joint policy

通常需要：

```text
state.joint
action.joint
所需的 observation.images.*
```

### `arm_base_link` policy

在 pose/joint 和相机之外，还需要：

```text
state.arm_base
```

最终以以下共享校验为准：

```python
from g2_policy_protocol.contracts.dataset import validate_dataset_contract
```

## 8. Episode 和物理存储

wholebody 导出的训练数据遵循：

- 一次开录到停录对应一个 episode。
- 连续 segment 可以按顺序写入同一个 episode。
- 暂停区间不补帧。
- 历史帧和 action chunk 不跨 episode。
- `fps` 必须是正的有限值。

物理数据树通常包含：

```text
dataset/
├── meta/
├── data/
└── videos/
```

v2.1 和 v3.0 可以共享本文规定的 logical feature，但 Parquet、视频和 metadata 组织由对应版本的 writer 处理。

当前使用关系：

```text
OpenPI G2：主要读取 LeRobot v2.1
lerobot-finetune G2：以 v3 为目标，v2.1 可先转换到独立 v3 缓存
wholebody：可以导出 v2.1、v3.0 或 both
```

## 9. Source of Truth

如果实现和本文不一致，按以下顺序检查：

1. 固定字段名、field name、维度和相机 ID：
   `src/g2_policy_protocol/types.py`
2. LeRobot 列名、布局和 contract 校验：
   `src/g2_policy_protocol/contracts/dataset.py`
3. policy 如何选择 state/action/reference：
   `src/g2_policy_protocol/contracts/policy.py`
4. 从快照到业务列及数采入口见 [g2_data_collect](../../g2_data_collect/README.md)。v2.1/v3.0 写入和提交恢复见 [episode_recorder](../../episode_recorder/docs/integration.md)。

## 相关文档

- G2 policy 字段、坐标和采样语义：[`policy-config.md`](policy-config.md)
- [g2_data_collect 数采与离线质检](../../g2_data_collect/README.md)
- [episode_recorder 配置与恢复](../../episode_recorder/README.md#配置与恢复)
- OpenPI G2 dataset adapter：`../openpi/src/openpi/adapters/g2/`
- LeRobot G2 dataset adapter：`../lerobot-finetune/src/lerobot_finetune/adapters/g2/`
