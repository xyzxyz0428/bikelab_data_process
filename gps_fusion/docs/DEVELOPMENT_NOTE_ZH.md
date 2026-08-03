# BikeLab GNSS/IMU 融合开发说明

更新日期：2026-08-03

本文档解释当前离线 GNSS/IMU 数据处理系统到底做了什么、使用了哪些
原始数据、各节点和配置为什么存在、四组实验实际比较了什么，以及现有
结果能够和不能够支持哪些结论。

本文档描述的是当前源码快照。`gps_fusion` 已在父仓库中建立第一个
可审计基线 commit `fa3237c`。这个 commit 固定了整理后的初始仓库状态，
但不能反向证明历史 result bag 是由哪个可变 working tree 生成的。因此
“当前源码能够重新运行”与“能够逐字节重建历史结果包”仍是两件
不同的事。后续已从 clean 固定 commit
`3268094bc1dab400ecfaabb0886cd2960f00637a` 完成 1× 论文四路实验，并保存
完整 provenance、评估、RTK 分层、论文图和 checksum。

## 1. 一句话概括

当前系统以 GNSS 提供低频绝对位置、运动方向和地速，以 IMU 提供约 20 Hz
的转动角速度，通过 `robot_localization` 的二维 EKF 生成连续的局部和全局
里程计：

```text
GNSS /fix                         → 绝对位置 x、y
GNSS NAV-VELNED heading           → 运动时的绝对 yaw
GNSS NAV-VELNED ground speed      → 自行车前向速度
IMU raw gyro_z 或 AHRS headingspeed → 高频 yaw-rate
```

核心思想是：

```text
GNSS course：低频、全球参考、不随积分持续漂移
IMU yaw-rate：高频、短时间连续，但单独积分会漂移
GPS position：约束全局位置
```

当前不融合 AHRS absolute heading。该 heading 保留在输出消息中用于诊断，
但在这组数据上与两个 GNSS 运动方向参考均存在约 48° 的中位绝对分歧，而且
偏差随时间变化，无法用一个固定安装角消除。

## 2. 当前代码中有两套不同用途的流程

### 2.1 推荐的单路生产流程

入口：

- [offline_gps_imu_fusion.launch.py](../scripts/ros2_ws/src/bikelab_process/launch/offline_gps_imu_fusion.launch.py)
- [offline_gps_imu_fusion.yaml](../scripts/ros2_ws/src/bikelab_process/config/offline_gps_imu_fusion.yaml)

它使用 local EKF、`navsat_transform_node` 和 global EKF，生成：

```text
/odometry/local
/odometry/gps
/odometry/filtered_global
/gps/filtered
odom -> base_link TF
map -> odom TF
```

这是最终用于处理一个数据集 run 的完整双 EKF 流程。

### 2.2 四路消融比较流程

入口：

- [offline_four_way_compare.launch.py](../scripts/ros2_ws/src/bikelab_process/launch/offline_four_way_compare.launch.py)
- [offline_four_way_compare.yaml](../scripts/ros2_ws/src/bikelab_process/config/offline_four_way_compare.yaml)

它在同一次 rosbag 回放中比较：

1. 公共 GPS position baseline；
2. GPS position + GNSS course；
3. GPS position + GNSS course + raw `gyro_z`；
4. GPS position + GNSS course + AHRS `headingspeed`。

这套流程用于回答“加入 course 和不同 yaw-rate 后会发生什么”，不是最终
生产拓扑的四个完整副本。特别是比较 EKF 没有融合生产流程中的
`/gnss/vel_twist`。

## 3. 原始数据源

### 3.1 GNSS rosbag

仓库本地路径：

```text
data/raw/gnss/rosbag2_2026_05_26-17_05_37/
```

关键统计：

| Topic | 类型 | 数量 | 有效频率 | 本流程用途 |
|---|---|---:|---:|---|
| `/fix` | `sensor_msgs/msg/NavSatFix` | 8,796 | 5.704 Hz | WGS84 位置 |
| `/ubx_nav_vel_ned` | `ublox_ubx_msgs/msg/UBXNavVelNED` | 8,702 | 5.644 Hz | course、地速和速度精度 |
| `/ubx_nav_pvt` | `ublox_ubx_msgs/msg/UBXNavPVT` | 9,074 | 约 5.9 Hz | fixed/float 质量分层，不融合 |
| `/ubx_nav_hp_pos_llh` | `ublox_ubx_msgs/msg/UBXNavHPPosLLH` | 8,796 | 约 5.7 Hz | `hAcc` 质量分层，不融合 |

当前 production 和四路 launch 回放并记录上表四个 GNSS topic。其中只有
`/fix` 与 `/ubx_nav_vel_ned` 进入位置、course 和速度处理；PVT 与
HPPOSLLH 仅为后续质量审计保留，不会更改 EKF 状态。历史结果 bag 生成时
尚未显式保留这两个质量 topic；当前固定 commit 论文 run 已经完整记录
PVT 6,212 条和 HPPOSLLH 5,988 条。

原 bag 还包含 RAWX、SFRBX、RTCM/NTRIP、其他接收机状态和日志等 topic。
这些 topic 没有直接进入当前 EKF：

- RTCM/NTRIP 可能已经影响接收机内部 GNSS 解，但融合节点不再次读取它们；
- RAWX/SFRBX 可用于未来 PPK，但当前没有使用；
- `/rosout` 和参数事件不属于传感器输入。

RTK 分层评估器使用：

```text
/ubx_nav_pvt.carr_soln.status       -> no carrier / float / fixed
/ubx_nav_hp_pos_llh.h_acc × 1e-4  -> horizontal accuracy estimate [m]
PVT/HPPOSLLH iTOW                  -> 同一 GNSS epoch 精确配对
```

`hAcc` 是接收机估计不确定度，不是实测误差。这个 bag 的
`/ubx_nav_rel_pos_ned` 数量为 0，因此没有双天线 GNSS baseline heading。

### 3.2 `/fix` 使用什么

`/fix` 提供：

```text
header.stamp
latitude
longitude
altitude
position_covariance
status/service
```

当前 `navsat_transform_node` 将 WGS84 经纬度投影到局部 map 坐标，global
EKF 只选择 `/odometry/gps` 的 `x、y`。系统运行在二维模式，且设置
`zero_altitude: true`，所以高度没有参与当前二维融合。

### 3.3 `/ubx_nav_vel_ned` 使用什么

消息定义见
[UBXNavVelNED.msg](../scripts/ros2_ws/src/ublox_ubx_msgs/msg/UBXNavVelNED.msg)。

| 字段 | 单位 | 用途 |
|---|---|---|
| `header.stamp` | ROS 时间 | course 和 velocity 的采集时间 |
| `vel_n/e/d` | cm/s | 可用于 NED/ENU 方向验证 |
| `g_speed` | cm/s | 二维地速、course 速度门限、前向速度 |
| `heading` | degree × 1e-5 | 二维运动方向 |
| `s_acc` | cm/s | 速度协方差 |
| `c_acc` | degree × 1e-5 | course 质量门限和 yaw 协方差 |

正式 course 转换直接使用接收机的 `heading`，并不从 `vel_n/vel_e` 重新
计算。`atan2(vel_n, vel_e)` 仅作为等价方向检查。

### 3.4 原始 IMU/AHRS CSV

仓库本地路径：

```text
data/raw/imu/imu_20260526_170222.csv
```

CSV 中交错记录两种数据：

| dtype | 数量 | 频率 | 主要字段 |
|---|---:|---:|---|
| 64 | 34,751 | 约 20 Hz | `gyro_x/y/z`、`acc_x/y/z` |
| 65 | 34,751 | 约 20 Hz | `roll/pitch/heading`、`headingspeed`、quaternion |

两种 dtype 的 CRC/end 标志在当前数据中均为 100% 有效。

当前 EKF 实际只可能使用：

- dtype 64 的 `gyro_z`，或
- dtype 65 的 `headingspeed`。

下列字段虽然被读取或保留，但没有进入当前 EKF 状态更新：

- raw acceleration；
- raw `gyro_x/gyro_y`；
- magnetometer；
- roll/pitch；
- AHRS absolute heading/quaternion；
- 温度、气压和其他诊断字段。

## 4. 预检：融合之前先确认数据是否能安全回放

预检程序：

[fusion_preflight.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/fusion_preflight.py)

它检查：

- bag 中是否存在 `/fix` 和 `/ubx_nav_vel_ned`，类型是否正确；
- rosbag storage 时间和 `/fix` header 时间是否严重不一致；
- IMU CSV 是否含必要列；
- dtype 64/65 数值、CRC/end 标志和时间戳单调性；
- dtype 64/65 的频率；
- 每个 dtype 65 样本附近 80 ms 内是否存在 dtype 64 样本；
- IMU 和 `/fix` 是否有足够时间重叠。

当前预检结果：

```text
/fix:                  8796 条，5.704 Hz
/ubx_nav_vel_ned:      8702 条，5.644 Hz
dtype 64:             34751 条，约 20 Hz
dtype 65:             34751 条，约 20 Hz
64/65 的 80 ms 匹配率: 100%
最近时间差中位数:       约 0.666 ms
IMU/GPS 重叠:           约 1541.833 s
IMU 比 bag 提前:        约 195.674 s
```

预检通过只表示文件结构、时间轴和必要字段可用。它不验证：

- GNSS 是否一直是 RTK fixed；
- `/fix.status` 是否在所有时段满足论文质量要求；
- course 是否不存在异常跳变；
- GNSS 与 IMU 是否有固定时间延迟或时钟漂移；
- 传感器是否达到绝对精度指标。

预检报告：

[preflight.json](../results/input_validation/preflight.json)

## 5. 时间同步和 IMU 重采样

### 5.1 为什么使用 rosbag `/clock`

GNSS 由 rosbag 回放，并发布模拟时间 `/clock`。IMU CSV player 根据
`/clock` 发布所有时间戳已经到达的 IMU 行，使两个文件落在同一 Unix/ROS
时间轴上。

当前 `time_offset_ns=0`，即信任两个采集系统的现有 Unix 时间。预检显示
最近邻差很小，但当前还没有完成独立的固定延迟和时钟漂移标定。

### 5.2 为什么必须跳过早于首个 `/clock` 的 IMU

IMU 文件比 bag 提前约 195.674 秒。如果不跳过，首个 `/clock` 到来时，
这些旧 IMU 样本会瞬间全部灌入 EKF，破坏初始化。

因此：

```text
skip_rows_before_first_clock = true
```

首个 `/clock` 到达后，player 用二分查找直接移动到当前模拟时间附近，不
发布更旧的行。

### 5.3 dtype 64/65 是怎样合并的

`imu_file_player` 不是分别原样回放两条独立数据流。它执行：

1. 删除 CRC/end 无效帧；
2. 以有效 dtype 65 行为时间网格；
3. 为每个 dtype 65 时间戳寻找 80 ms 内最近的 dtype 64；
4. 把 raw gyro/acc 字段复制到该 dtype 65 行；
5. 用 dtype 65 的 `t_unix_ns` 作为最终 ROS message stamp。

所以四路实验中的“raw gyro”准确含义是：

> 在有效 dtype 65 时间网格上，以最近邻方式重采样的 dtype 64 raw gyro。

它没有保留 dtype 64 的原生时间戳。如果某个 dtype 65 heading 无效，对应
时刻的 raw gyro 也不会发布。这个设计使 Group 3/4 时间戳完全对齐，但不能
用于比较两条原生数据流各自的可用率或原生延迟。

实现见
[imu_file_player.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/imu_file_player.py)。

## 6. 坐标系和符号约定

### 6.1 ROS 平面坐标

```text
map/odom ENU:
x = East
y = North
z = Up
yaw = 0 表示 East
yaw 逆时针为正
```

### 6.2 GNSS NED heading 转 ROS ENU yaw

u-blox `heading` 为从 North 开始、顺时针为正的运动方向：

```text
heading_rad = radians(heading × 1e-5)
yaw_enu = wrapToPi(π/2 - heading_rad)
```

例子：

```text
heading =   0°（向北） → yaw_ENU =  90°
heading =  90°（向东） → yaw_ENU =   0°
heading = 180°（向南） → yaw_ENU = -90°
```

### 6.3 IMU FRD 转 `base_link` FLU

当前安装约定：

```text
IMU:       x forward, y right, z down  (FRD)
base_link: x forward, y left,  z up    (FLU)
```

因此向量转换为：

```text
x' =  x
y' = -y
z' = -z
```

raw yaw-rate 最终为：

```text
wz = -raw gyro_z
```

AHRS heading 的导数符号为：

```text
wz = -headingspeed
```

这里仅对 gyro/acc 向量做了 FRD→FLU 转换。AHRS orientation 是由 heading
单独构造的 yaw-only quaternion，不是完整三维姿态转换，因此当前代码不能
直接解释成三维 IMU 融合。

### 6.4 AHRS 诊断 yaw 和 `mount_yaw_offset`

当前 launch 设置：

```text
orientation_mode = heading_north_to_enu
mount_yaw_offset_rad = -π
```

所以记录的诊断 yaw 为：

```text
yaw_diagnostic = π/2 - heading - π
               = -π/2 - heading
```

这个 `-π` 只是历史候选中误差较低的坐标表达式，不是已经验证的物理安装角。
分段偏差跨越超过 117°，无法通过固定角校准。当前 EKF 不选择该 orientation，
所以 `mount_yaw_offset_rad` 和 `imu_yaw_variance_rad2` 不会改变当前融合 yaw。

## 7. 四个预处理节点分别做什么

### 7.1 `imu_file_player`

输入：

```text
IMU/AHRS CSV
```

单路生产输出：

```text
/imu/data_clean
```

四路实验输出两个视图：

```text
/imu/raw_gyro_rate
/imu/ahrs_heading_rate
```

消息里可能同时含 orientation、gyro 和 acceleration，但 EKF YAML 决定实际
选择哪些字段。当前生产和比较配置只选择 `angular_velocity.z`。

### 7.2 `gnss_course_to_imu`

输入：

```text
/ubx_nav_vel_ned
```

输出：

```text
/gnss/course_imu
sensor_msgs/msg/Imu
```

这个 topic 名称含 `imu` 只是为了复用 EKF 的 IMU orientation 接口。数据
本身来自 GNSS，不是惯性传感器。

接受条件：

```text
g_speed × 0.01 >= 2.0 m/s
c_acc × 1e-5 <= 30°
```

只发布 yaw：

```text
q = [0, 0, sin(yaw/2), cos(yaw/2)]
yaw_variance = max(c_acc_rad², 0.03)
roll_variance = pitch_variance = 999
```

角速度和线加速度被标记为不可用。

为什么这样配置：

- 低速时速度方向不可观，所以设置 2 m/s 门限；
- `c_acc` 太差时拒绝；
- `0.03 rad²` 相当于约 9.9° 的标准差下限，避免 EKF 过度相信
  “course 等于车体 yaw”的近似。

风险：

- course 是运动方向，不是独立车体姿态真值；
- 急转、侧滑、倒车或推车横移时二者可能不同；
- `g_speed` 没有符号，倒车模型不成立；
- 目前只检查速度和 `c_acc`，没有检查 fix 状态、连续稳定性或跳变；
- 把 `c_acc` 当作 1σ 后平方成方差的解释还没有独立校准。

代码：

[gnss_course_to_imu.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/gnss_course_to_imu.py)

### 7.3 `velned_to_twist`

输入：

```text
/ubx_nav_vel_ned
```

输出：

```text
/gnss/vel_twist
geometry_msgs/msg/TwistWithCovarianceStamped
```

当前使用 `body_forward`：

```text
linear.x = g_speed × 0.01
linear.y = 0
linear.z = 0
velocity_variance = max((s_acc × 0.01)², 0.05)
lateral_variance = 0.05
```

`linear.y=0` 不是 GNSS 实测的横向车体速度，而是自行车通常向前运动、侧滑
较小的非完整约束。它有助于稳定估计，但明显侧滑和倒车时不成立。

代码：

[velned_to_twist.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/velned_to_twist.py)

### 7.4 `fix_after_course_gate`

输入：

```text
/fix
/gnss/course_imu
```

输出：

```text
/fix/fusion
```

实际行为：

1. 等待第一条已经通过 speed/cAcc 门限的 course；
2. 取该 course 的 header 时间加 0.5 秒；
3. 丢弃更早的 `/fix`；
4. 到达阈值后永久解锁；
5. 后续原样转发 NavSatFix，不修改 header、frame 或 payload。

必须注意：

> `/fix/fusion` 不是“融合后的 GPS”，只是 course 初始化后的 gated fix。

这个 gate 也不是 GNSS quality gate；它不检查 RTK 状态、fix status 或
position covariance。永久解锁后，即使后来 course 消失，也继续转发 GPS。

这样设计是为了避免 `navsat_transform_node` 在 yaw 还不可观时建立错误的
map/UTM 变换。`settle_time_s=0.5` 与 navsat 自己的 `delay=0.5` 是两个独立
参数。

代码：

[fix_after_course_gate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/fix_after_course_gate.py)

### 7.5 哪些组件才是真正的“融合器”

真正执行多源状态估计的是 `robot_localization/ekf_node`：

- 单路生产的 local/global EKF；
- 四路公共坐标链的 reference local/global EKF；
- 四路比较中的 Group 2/3/4 EKF。

下列组件不是 EKF：

- `fusion_preflight`：输入安全检查；
- `ros2 bag play/record`：回放和记录；
- `imu_file_player`：CSV 清洗、配对和发布；
- `gnss_course_to_imu`：单位与坐标转换；
- `velned_to_twist`：速度消息转换和运动约束；
- `fix_after_course_gate`、`comparison_sensor_gate`：初始化时序控制；
- `navsat_transform_node`：WGS84、UTM/map 和 odometry 之间的坐标转换；
- `/fix/fusion`：gated fix；
- `/odometry/gps_common` 和 Group 1：公共 position baseline；
- 两个 evaluator：结果读取和统计。

reference EKF 只用于建立公共坐标和公共 GPS 输入，也不是 ground truth。

## 8. 静态协方差怎样得到

标准和四路 launch 都使用：

```text
covariance_mode = estimate_static
static_start_s = 0
static_duration_s = 10
min_static_samples = 100
require_static_window = true
gyro std 上限 = 0.03 rad/s
acc norm std 上限 = 0.15 m/s²
```

窗口相对于整个 IMU CSV 的开头，不是 rosbag 的 `start_offset`。当前窗口有
约 200 个 raw IMU 样本和 201 个 AHRS 样本，满足静止判断。

当使用 AHRS `headingspeed` 时，z 轴 rate 方差由 `headingspeed` 自身计算；
使用 raw gyro 时则由 raw `gyro_z` 计算。

协方差 floor：

```text
roll/pitch orientation: 999
yaw diagnostic orientation: 0.7 rad²
gyro: 1e-8 (rad/s)²
acc:  1e-6 (m/s²)²
```

这里的静态方差只代表短时静止重复性，不能代表：

- 长期 gyro bias；
- 温度漂移；
- Allan variance；
- 动态振动；
- AHRS 磁干扰；
- 绝对 heading 误差。

所以这些协方差目前属于工程初值，不是已经完成统计标定的论文参数。

## 9. EKF 配置中的布尔数组怎样阅读

`robot_localization` 的 15 状态顺序为：

```text
[x, y, z,
 roll, pitch, yaw,
 vx, vy, vz,
 vroll, vpitch, vyaw,
 ax, ay, az]
```

例如：

```text
false, false, false,
false, false, true,
false, false, false,
false, false, false,
false, false, false
```

表示只选择第 6 个状态 `yaw`。

```text
false, false, false,
false, false, false,
false, false, false,
false, false, true,
false, false, false
```

表示只选择 `vyaw`，也就是 `angular_velocity.z`。

EKF 的基本工作可简化为两步：

1. **预测**：根据已有的 `vx、vy、vyaw` 和内部运动模型，把状态传播到新的
   时间；
2. **校正**：当 GPS x/y、GNSS course yaw 或 IMU yaw-rate 到达时，根据
   测量 covariance 修正状态和状态 covariance。

绝对 yaw 会把积分方向拉回全球参考；yaw-rate 则负责两次绝对 yaw 更新之间
的短时变化。测量方差越小，EKF 对该测量的权重通常越大，因此 covariance
必须反映真实不确定性，而不能只为让轨迹“看起来平滑”而调节。

当前 course 配置：

```text
differential: false
relative: false
```

因此 course 被当作绝对 ENU yaw，而不是增量角度。

所有当前 EKF 都设置：

```text
frequency: 20 Hz
sensor_timeout: 0.5 s
two_d_mode: true
queue_size: 100
```

`two_d_mode` 会约束 z、roll 和 pitch，使问题成为平面状态估计。
当前两个 YAML 已经对 production local/global、reference local/global 以及
G2/G3/G4 共 7 个 EKF 显式写出完整 15×15 矩阵：

```text
process_noise_covariance diagonal =
[0.05, 0.05, 0.06, 0.03, 0.03, 0.06,
 0.025, 0.025, 0.04, 0.01, 0.01, 0.02, 0.01, 0.01, 0.015]

initial_estimate_covariance = 1e-9 × I(15)
```

这些数值是从已安装的 `robot_localization` 3.5.4 配置及同版本上游源码
核对的默认值。将其复制进实验 YAML 的目的不是宣称它们已经针对自行车
优化，而是防止更换机器或安装包版本后隐式默认值改变。其他参数的敏感性与
NIS/NEES 仍未完成。

## 10. 单路生产双 EKF 流程

完整拓扑：

```text
                    /imu/data_clean (只融合 wz)
                    /gnss/course_imu (融合 absolute yaw)
                    /gnss/vel_twist (融合 vx、vy)
                              |
                              v
                        local EKF
                              |
                              +--> /odometry/local
                              +--> odom -> base_link

/fix/fusion --------------------------+
                                      |
/odometry/filtered_global ------------+--> navsat_transform
                                           |
                                           +--> /odometry/gps
                                           +--> /gps/filtered
                                                    |
                                                    v
                    /imu/data_clean (wz)       global EKF
                    /gnss/course_imu (yaw)          |
                    /gnss/vel_twist (vx、vy) --------+
                                                    |
                                                    +--> /odometry/filtered_global
                                                    +--> map -> odom
```

### 10.1 Local EKF

输入选择：

| Topic | 选择状态 | 作用 |
|---|---|---|
| `/imu/data_clean` | `vyaw` | 高频转动变化 |
| `/gnss/course_imu` | `yaw` | 运动时绝对方向 |
| `/gnss/vel_twist` | `vx、vy` | 前向速度和零横向速度约束 |

不融合 GPS absolute position，所以 local 输出相对平滑，但长期位置可漂移。

坐标：

```text
world_frame = odom
输出 = /odometry/local
发布 odom -> base_link
```

### 10.2 `navsat_transform_node`

主要输入：

```text
/fix/fusion
/odometry/filtered_global
base_link -> ubx TF
```

关键参数：

```text
frequency = 10 Hz
delay = 0.5 s
zero_altitude = true
use_odometry_yaw = true
yaw_offset = 0
magnetic_declination_radians = 0
wait_for_datum = false
transform_timeout = 0.2 s
```

为什么：

- `use_odometry_yaw=true`：用已经融合 GNSS course 的 global odometry yaw，
  不用不可靠的 AHRS absolute heading；
- `yaw_offset=0`：course 已经转换为 ROS ENU；
- `magnetic_declination=0`：当前 yaw 不是磁罗盘 heading；
- `zero_altitude=true`：当前任务只做二维轨迹；
- `delay=0.5`：给 TF 和滤波状态一定初始化时间。

当前静态 GPS 杆臂：

```text
base_link -> ubx
x = 0.135 m
y = 0.050 m
z = 1.460 m
roll = pitch = yaw = 0
```

论文前应保存该测量方法和不确定度，不能只保存数值。

### 10.3 Global EKF

输入选择：

| Topic | 选择状态 | 作用 |
|---|---|---|
| `/odometry/gps` | `x、y` | 全局位置校正 |
| `/imu/data_clean` | `vyaw` | 高频转动变化 |
| `/gnss/course_imu` | `yaw` | 绝对方向校正 |
| `/gnss/vel_twist` | `vx、vy` | 前向速度和横向约束 |

坐标：

```text
world_frame = map
输出 = /odometry/filtered_global
发布 map -> odom
```

### 10.4 为什么需要 local 和 global 两个 EKF

- local EKF 不接收跳变的绝对 GPS position，适合产生连续的
  `odom -> base_link`；
- global EKF 接收 GPS x/y，负责抑制全局位置漂移并建立 `map -> odom`；
- 两者使用相同 course、yaw-rate 和速度信息，使局部运动方向与全局地图方向
  保持一致。

## 11. 当前 production 默认使用 raw `gyro_z`

单路 production launch 已将默认值统一为：

```text
yaw_rate_source = raw_gyro_z
```

选择 raw gyro 的理由是它更接近惯性传感器原始测量链，而历史四路实验中
G3 与 G4 结果几乎相同。这不等于已经证明 raw gyro 的绝对精度更高；
raw `gyro_z` 与 AHRS `headingspeed` 来自同一设备链，两者都不是对方的独立真值。

若需要显式复现 Group 4 式 rate，仍可传入：

```text
yaw_rate_source:=ahrs_headingspeed
```

正式 run 的 provenance 会保存完整命令和有效 YAML，因此实际选择不再只
依赖文档或安装包默认值。

## 12. 四路消融实验的公共参考链

四路实验先构造公共 GPS position：

```text
/gnss/course_imu + /gnss/vel_twist
                    |
                    v
            reference local EKF

/fix/fusion + reference global odometry
                    |
                    v
       navsat_transform_reference
                    |
                    v
          /odometry/gps_common
                    |
                    v
          comparison_sensor_gate
                    |
                    v
           /compare_input/gps
```

reference global EKF 自身使用：

```text
/odometry/gps_common 的 x、y
/gnss/course_imu 的 yaw
/gnss/vel_twist 的 vx、vy
```

reference pipeline 只是为四组建立统一 map 变换和 GPS 输入，不是独立
ground truth。

`navsat_transform_reference` 虽然把 `imu` remap 到 AHRS 消息，但配置
`use_odometry_yaw: true`，实际 heading 来源是 reference global odometry。

## 13. `comparison_sensor_gate` 做什么

它将：

```text
/odometry/gps_common          → /compare_input/gps
/gnss/course_imu              → /compare_input/course
/imu/raw_gyro_rate            → /compare_input/raw_gyro_rate
/imu/ahrs_heading_rate        → /compare_input/ahrs_heading_rate
```

第一条公共 GPS 到达时：

1. 先转发该 GPS；
2. 保存它的时间戳；
3. 只转发时间不早于该 GPS 的 course 和两条 yaw-rate。

目的：三个比较 EKF 先看到同一条 GPS，避免某组提前用 yaw/rate 初始化。

限制：

- 更早的数据直接丢弃，不缓存、不插值；
- 它保证相同 GPS 起点，但不能消除 DDS 调度差异；
- 它不保证每个时刻四组获得完全相同数量的更新。

代码：

[comparison_sensor_gate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/comparison_sensor_gate.py)

## 14. 四组到底融合了什么

| 组 | 实际输入 | 输出 | 是否为 EKF 融合 |
|---|---|---|---|
| G1 | `/odometry/gps_common` | 同一个 topic | 否；直接公共 GPS position baseline |
| G2 | GPS `x/y` + course `yaw` | `/compare/g02_gps_course` | 是；同一 GNSS 接收机的 position+course |
| G3 | G2 + raw gyro `vyaw` | `/compare/g03_gps_course_raw_gyro` | 是；GNSS+IMU rate |
| G4 | G2 + AHRS `headingspeed` `vyaw` | `/compare/g04_gps_course_ahrs_rate` | 是；GNSS+AHRS rate |

### 14.1 Group 1

Group 1 当前没有 position-only EKF。二维位置无法观测 yaw，旧
position-only EKF 的 quaternion 没有物理意义。因此评估器直接将
`/odometry/gps_common` 作为 baseline，并设置：

```text
yaw_observable = false
yaw metric = null
```

它也不是端到端完全不用 course 的纯 GPS 系统，因为上游公共 map 变换仍由
reference course/velocity 链建立。论文中更准确的名称是：

> common GPS position input baseline

### 14.2 Group 2

选择：

```text
/compare_input/gps:    x, y
/compare_input/course: yaw
```

没有 IMU、没有 yaw-rate、没有 GNSS velocity。它是低频绝对 position +
低频绝对 course 的 EKF。

### 14.3 Group 3

在 Group 2 上增加：

```text
/compare_input/raw_gyro_rate: vyaw
```

course 负责绝对方向校正，raw yaw-rate 负责两个 course 更新之间的短时角度
传播。

### 14.4 Group 4

在 Group 2 上增加：

```text
/compare_input/ahrs_heading_rate: vyaw
```

只融合 `angular_velocity.z=-headingspeed`。AHRS orientation 不参与 EKF。

### 14.5 这个实验公平在哪里，又不公平在哪里

公平之处：

- 同一 rosbag 单次回放；
- 同一个 `/odometry/gps_common`；
- 同一个 GNSS course；
- Group 3/4 使用相同 dtype 65 时间网格；
- 相同第一条 GPS；
- 相同 EKF frequency、timeout 和二维设置；
- comparison EKF 不发布 TF，避免互相冲突。

尚有限制：

- G1 不是与 G2–G4 同结构的 EKF；
- G1 上游建立 map 时仍依赖 course；
- G2–G4 不融合生产链的 GNSS velocity；
- raw gyro 和 AHRS rate 来自同一个设备和同一个 CSV；
- 同时间戳是 player 重采样设计的结果，不是独立时钟同步证明；
- 只有一条 run，没有重复实验和置信区间。

## 15. 回放和记录配置

### 15.1 单路生产默认

```text
playback_rate = 1.0
start_offset = 0.0 s
ROS_DOMAIN_ID = 73
/clock = 100 Hz
回放 /fix、/ubx_nav_vel_ned、/ubx_nav_pvt、/ubx_nav_hp_pos_llh
PVT/HPPOSLLH 只记录用于质量分层，不融合
player 延迟启动 3 s
```

### 15.2 四路正式默认

```text
playback_rate = 1.0
start_offset = 300.0 s
ROS_DOMAIN_ID = 75
ROS_LOCALHOST_ONLY = 1
/clock = 100 Hz
回放并记录 /ubx_nav_pvt、/ubx_nav_hp_pos_llh，不融合
```

为什么正式结果必须用 1×：

- ROS timer、DDS 队列和主机调度受真实计算速度影响；
- 高倍速可能漏记录、降低 navsat 输出率或改变节点调度；
- 10× smoke test 可以验证拓扑，但不能作为输出频率或性能结果。

安全设计：

- launch 启动前验证输入路径；
- 输出目录已存在时拒绝运行，避免覆盖结果；
- 四路 wrapper 仅检查父仓库中 `gps_fusion` 这一 scope 是否 clean，不会把其他
  目录的 dirty 修改带入实验 commit；
- 正式 run 默认拒绝 dirty `gps_fusion`；`ALLOW_DIRTY_GPS_FUSION=1` 只能用于
  非论文开发 run；
- 运行前后自动保存 provenance JSON 与完整 stdout/stderr 日志；
- recorder 和各关键节点退出时终止整个流程；
- 先启动节点和 recorder，3 秒后才播放 bag；
- 使用新的 `results/local_runs/...` 路径保存每次运行。

## 16. 现有评估是怎样计算的

正式四路评估器：

[four_way_compare_evaluate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/four_way_compare_evaluate.py)

通用评估器：

[fusion_result_evaluate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/fusion_result_evaluate.py)

RTK 质量分层评估器：

[rtk_quality_evaluate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/rtk_quality_evaluate.py)

### 16.1 Topic 输出率

按消息 header stamp 计算：

```text
duration = last_stamp - first_stamp
effective_rate = (count - 1) / duration
```

它是结果 bag 中的有效消息频率，不是 CPU throughput、端到端 latency 或
算法精度。

### 16.2 `/fix/fusion` 转 ENU

以第一条 gated fix 为 WGS84 局部原点：

```text
latitude/longitude/altitude
→ ECEF
→ local ENU east/north
```

### 16.3 位置差

每个 odometry 时刻在前后 `/fix/fusion` 之间插值，前后时间间隔必须不超过
0.25 秒。

报告两种对齐：

- `translation_only`：只消除固定 x/y 原点差；
- `rigid_se2`：用全程匹配点拟合一个全局平移和旋转，不允许缩放。

这两个指标适合检查坐标方向、明显发散和轨迹形状，但由于 `/fix/fusion`
本身参与融合，不是独立 position truth。

### 16.4 fix-derived course

对每个中心 fix 使用前后各 5 个 fix 的 ENU 位移：

```text
course = atan2(delta_north, delta_east)
speed = distance / delta_time
```

速度低于 2 m/s 时丢弃。这个窗口会平滑急转，而且不评估停车和低速阶段。

### 16.5 yaw 差

为每条 fix-derived course 找 0.25 秒内最近的 odometry yaw：

```text
error = wrap(yaw_odometry - course_fix)
```

报告：

```text
circular bias
median absolute error
P95 absolute error
```

这个参考与融合输入来自同一个 GNSS 接收机，只是使用不同消息/计算路径。
它属于内部一致性，不是独立车体 yaw truth。

### 16.6 Group pairwise

左侧结果的每个样本寻找 0.03 秒内最近的右侧结果，比较 position、yaw 和
时间差。匹配不是严格一对一，而且方向不对称。

### 16.7 raw rate 与 AHRS rate

在 0.01 秒容差内比较：

- Pearson correlation；
- `raw - AHRS` 有符号均值；
- 绝对差 median/P95/max；
- 两方 covariance 中位数。

当前两条 ROS rate topic 的时间差为 0，是因为 player 给两个视图使用相同
dtype 65 stamp，并不能证明原生传感器链不存在延迟。

### 16.8 `ok=true` 的真实含义

评估 JSON 中：

```text
ok = validation_errors 为空
```

它表示必要 topic、部分 frame、TF 和数值有限性检查通过。diagnostic ERROR
只会形成 warning，不会自动令 `ok=false`。`ok=true` 绝不等于“融合精度已经
证明”。

### 16.9 RTK 质量分层

RTK evaluator 用 PVT 的 carrier solution 状态和 HPPOSLLH 的 `hAcc`，对同一套
位置/course 内部一致性指标重新分层：

| 分层 | 默认选择规则 |
|---|---|
| `all` | 所有时间匹配样本 |
| `fixed` | carrier solution 为 RTK fixed |
| `fixed_hacc` | fixed 且 `hAcc <= 0.1 m` |
| `stable_fixed` | 满足 `fixed_hacc`，且已经连续 fixed 至少 5 s |

相邻 PVT 间隔大于 1 s 时切断状态区间。所有门限都可以通过命令行
修改，并写入每个 JSON，避免只在文档中暗示。`stable_fixed` 的 course 窗口
要求窗口内所有 epoch 都满足质量条件，位置指标则要求中心 epoch 满足。

必须使用下面的表述：

> RTK fixed 是高质量 same-receiver pseudo-reference，不是 independent
> ground truth。

原因是同一 GNSS 接收机的 `/fix` 已经参与融合，PVT/HPPOSLLH 只是对
同一接收机解的质量标记。`hAcc` 也是接收机估计量，不是外部测得的误差。

### 16.10 论文图与可追溯表格

`publication_figures.py` 直接用 pycairo 生成 SVG 和 PNG，不依赖当前机器上与
NumPy 2.2.6 ABI 不兼容的 apt matplotlib。工具会生成：

- 四路全轨迹和自动/手工局部放大图；
- G1–G4 translation-only 位置差 CDF 和箱线图，其时间匹配与每组平移
  对齐严格复用 evaluator 定义；
- G2–G4 yaw-course 误差时序、CDF 和箱线图；
- raw gyro 与 AHRS rate 时序、散点和差值图；
- RTK fixed/float 与 `hAcc` 时序图；
- 每张图的 CSV 数据、caption、summary 和 generation manifest。

工具拒绝已存在的输出目录，只读取 bag 和 JSON，不修改原始数据或已有结果。

## 17. 已有结果

本节同时保留历史结果系谱和当前固定 commit 论文结果。历史 full run 和
91.9 秒 smoke test 仍保留且未修改；新的
`paper_20260803_3268094` 是当前主要可复现四路结果。

### 17.1 GNSS course 转换完整性

历史正式四路结果中：

```text
重放 /ubx_nav_vel_ned:       5918 条
通过 speed/cAcc gate:       4725 条
发布 /gnss/course_imu:       4725 条
最大 yaw 公式重算误差:       2.22e-16 rad
yaw covariance 重算误差:    0
```

这证明归档 bag 中的 course 转换和 gate 与公式一致。

### 17.2 AHRS absolute heading 验证

相对 VELNED 运动方向：

```text
样本数:                  19279
中位绝对分歧:            48.199°
P95:                     78.449°
去除一个全局 bias 后中位: 37.765°
```

相对 fix-ENU 运动方向：

```text
样本数:                  18742
中位绝对分歧:            48.055°
P95:                     78.595°
去除一个全局 bias 后中位: 37.236°
```

结论只能写成：

> 本数据中的 AHRS absolute heading 与 GNSS 运动方向存在大且不能由单一
> 常量 offset 消除的分歧，因此尚未验证到可安全融合的程度。

不能据此断言 AHRS 硬件损坏。可能原因仍包括安装约定、磁北/真北、硬铁或
软铁干扰、磁偏角、倾斜补偿、内部 AHRS 配置、时间延迟和车体侧滑。

证据目录：

[heading_validation](../results/heading_validation/)

### 17.3 历史单路双 EKF

历史 course-gated 单路结果使用 10× 回放，仅作为内部诊断：

```text
/imu/data_clean:                 20.000 Hz
GNSS course:                     4725 条
global yaw vs fix-course median: 0.651°
global yaw vs fix-course P95:    3.023°
global position vs fix ENU:
  rigid-SE2 median/P95:          0.823 / 2.690 m
```

因为这是 10× 回放，不能把其输出率当作生产性能。因为 `/fix/fusion` 是 global
EKF 输入，位置差不能称作 absolute accuracy。

报告：

[historical single-fusion evaluation](../results/single_fusion/historical_course_gated_10x/evaluation.json)

### 17.4 历史正式四路结果

正式历史 run：

```text
start_offset = 300 s
playback_rate = 1.0
记录时长约 1240.96 s
```

| 组 | 消息数 | 输出率 | moving yaw 中位绝对差 | P95 |
|---|---:|---:|---:|---:|
| G1 common GPS position | 4,167 | 3.421 Hz | N/A | N/A |
| G2 GPS + course | 5,295 | 4.348 Hz | 0.817° | 4.062° |
| G3 GPS + course + raw gyro | 24,067 | 19.757 Hz | 0.867° | 4.145° |
| G4 GPS + course + AHRS rate | 24,091 | 19.777 Hz | 0.877° | 4.158° |

`moving yaw` 只覆盖 fix-derived speed ≥ 2 m/s 的区段。

相对 `/fix/fusion` 的 translation-only 位置诊断：

| 组 | 中位数 | P95 |
|---|---:|---:|
| G1 | 0.195 m | 0.326 m |
| G2 | 1.069 m | 2.680 m |
| G3 | 1.258 m | 2.902 m |
| G4 | 1.264 m | 2.937 m |

不能据此说 G1 的真实位置最好。G1 本来就是由同一个 fix 直接转换的公共 GPS
输入，而 G2–G4 是有延迟和平滑的滤波输出。

G3 与 G4 直接比较：

```text
position 差中位数: 0.000374 m
position 差 P95:   0.184097 m
yaw 差中位数:      0.047376°
yaw 差 P95:        0.331345°
```

raw gyro 与 AHRS headingspeed：

```text
样本数:                    24818
correlation:               0.996199
mean(raw-AHRS):           -0.0000777 rad/s
绝对差中位数:              0.006480 rad/s
绝对差 P95:                0.025833 rad/s
```

正式报告：

[four_way_evaluation_v3.json](../results/four_way_comparison/full_run/four_way_evaluation_v3.json)

### 17.5 固定 commit 论文四路结果

当前主要正式 run：

```text
目录:          results/four_way_comparison/paper_20260803_3268094
源码 commit:   3268094bc1dab400ecfaabb0886cd2960f00637a
playback_rate:  1.0
start_offset:   300.0 s
公共评估区间: 1217.634 s
```

provenance 状态：

```text
status = completed
exit_code = 0
gps_fusion scope_clean = true
git_stable_during_capture = true
integrity_errors = []
```

bag 中没有旧 `/compare/g01_gps_position` topic；G1 直接使用
`/odometry/gps_common`。

| 组 | 消息数 | 输出率 | moving yaw 中位绝对差 | P95 |
|---|---:|---:|---:|---:|
| G1 common GPS position | 3,918 | 3.2169 Hz | N/A | N/A |
| G2 GPS + course | 5,250 | 4.3099 Hz | 0.8125° | 4.0838° |
| G3 GPS + course + raw gyro | 24,135 | 19.8133 Hz | 0.9250° | 4.1227° |
| G4 GPS + course + AHRS rate | 24,136 | 19.8141 Hz | 0.9181° | 4.1168° |

G1 的准确链路是：

```text
/fix -> navsat_transform_node -> /odometry/gps_common
```

它不是 raw `/fix`、不是 position-only EKF，yaw 不可观。上游公共 map 变换
使用 course 和 velocity，所以名称必须是 common GPS-position input baseline，
不能写成端到端纯 GPS estimator。

RTK 质量统计：

| 范围/分层 | 样本数 |
|---|---:|
| 全部 PVT | 9,074 |
| 全 bag RTK fixed | 7,402（81.57%） |
| 最长 float 区间 | 67.61 s |
| 公共区间已匹配 quality epochs | 5,760 |
| 公共区间 fixed | 4,161（72.24%） |
| 公共区间 fixed 且 `hAcc <= 0.1 m` | 3,267 |
| 公共区间 stable high-quality fixed `>= 5 s` | 3,000 |

完整记录和报告：

- [RUN_NOTES.md](../results/four_way_comparison/paper_20260803_3268094/RUN_NOTES.md)；
- [four_way_evaluation.json](../results/four_way_comparison/paper_20260803_3268094/analysis/four_way_evaluation.json)；
- [rtk_quality.json](../results/four_way_comparison/paper_20260803_3268094/analysis/rtk_quality.json)；
- [result.provenance.json](../results/four_way_comparison/paper_20260803_3268094/result.provenance.json)。

standard evaluator 报告 `ok=true`、`validation_errors=[]`，但仍保留启动期
`No events recorded` diagnostics 和“`/fix/fusion` 不是独立真值” warning。
`ok=true` 只代表结构检查通过，不代表绝对精度已被证明。

## 18. 如何解释当前结果

现有数据支持：

1. 在固定 commit 的 1217.634 秒公共评估区间中，加入任一约 20 Hz
   yaw-rate 源，将结果输出率从 4.3099 Hz 提高到约 19.81 Hz。
2. 加入 rate 后，运动区段对同源 GNSS course 的内部 yaw 一致性仍保持在
   约 0.92° median、4.12° P95。
3. Group 3/4 的输出率和 moving-course 一致性数值非常接近。
4. 质量分层可量化全 bag 与公共区间的 fixed/float、`hAcc` 以及稳定 fixed
   覆盖，但其角色仍是 same-receiver pseudo-reference。
5. 高频 rate 的主要可见作用是增加 course 样本之间的方向连续性，而不是
   降低当前低频 course 内部误差。
6. 不融合 AHRS absolute heading、只保留诊断，是当前证据下更保守的工程
   选择。

现有数据不支持：

1. 不能说 Group 3/4 提高了绝对定位精度；
2. 不能说 Group 3/4 提高了绝对车体 yaw 精度；
3. 不能说 raw gyro 比 AHRS headingspeed 更准确；
4. 不能说 AHRS headingspeed 准确，因为它和 raw gyro 来自同一设备链；
5. 不能说 Group 1 是最准确的定位算法；
6. 不能把 3.2169/4.3099/19.81 Hz 当作延迟、CPU 性能或精度；
7. 不能把 AHRS absolute heading 的大分歧解释为硬件损坏；
8. 不能从单条路线泛化到其他路线、速度、天气和磁环境。

一个容易误解的现象是：全程 Group 2 与 Group 3/4 的 pairwise yaw P95 可达
约 47–48°。该 pairwise 指标包含低速和停车，没有 2 m/s course 门限；这些
时段 Group 2 没有新 course，而 rate 组仍在传播 yaw。因此它不能替代上表的
moving-yaw 指标，但提示以后必须按运动状态分段评价。

## 19. Diagnostics 和历史结果问题

历史正式四路 bag 中保留了一个后来删除的
`/compare/g01_gps_position` EKF。它只有二维 position，yaw 不可观，持续产生
“既没有 YAW 也没有 yaw velocity”诊断错误。

当前状态：

- current launch 已经删除这个无效 EKF；
- Group 1 现在直接使用 `/odometry/gps_common`；
- 旧 G1 不发布 TF，也不向 G2–G4 提供输入；
- 归档 evaluator v3 已忽略旧 G1；
- 有效 G2–G4 的 ERROR diagnostics 是首个公共 GPS 到来前的启动瞬态，
  初始化后没有持续错误。

历史报告：

```text
ok = true
validation_errors = []
```

这证明结果包结构和有效输出通过当前检查，但历史 bag 的生成源码依赖指向
可变 working tree 的 symlink，且没有保存精确 commit。当前仓库的初始基线
`fa3237c` 只保证整理后文件可以从 Git 找回，不是历史 bag 的生成 commit。

必须区分：

1. 归档 result bag → evaluation v3：现在可以用存档 evaluator 重算；
2. 原始输入 → 相同 result bag：缺少精确生成 commit，不能逐字节重建。

这个历史缺口不能补造，但当前论文 run 已用固定 commit `3268094...`
重新完成。其 provenance 保存了 clean/stable Git 状态、有效配置、环境、命令和
输入/输出哈希，因此它取代旧 full run 成为主要可追溯论文结果。

## 20. 当前已知技术风险

1. **只完成一条固定 commit 正式 run**
   `paper_20260803_3268094` 已经完整运行和验证，但仍没有跨路线、跨日期、
   跨速度和跨磁环境重复实验或 run-level 置信区间。

2. **没有独立 ground truth**  
   `/fix`、course 和 speed 都来自同一个 GNSS 接收机，reference pipeline
   也不是独立真值。PVT/HPPOSLLH 给出的 RTK fixed 和 `hAcc` 只能构成
   same-receiver pseudo-reference。

3. **course 不等于所有时刻的车体 yaw**  
   低速、倒车、急转、侧滑和横向推动时可能失效。

4. **raw gyro 仍依赖 dtype 65 时间网格**  
   当前 Group 3 不是完全独立原生 raw stream。

5. **尚未估计 GNSS/IMU 固定延迟和时钟漂移**  
   现有最近邻容差可能掩盖延迟。

6. **没有 gyro bias 状态或离线 bias 标定**  
   只使用静态方差，尚未做 Allan variance、温漂和长期 drift 分析。

7. **没有融合 acceleration、roll、pitch 或完整 3D 姿态**  
   当前结论只适用于二维平面任务。

8. **协方差和 gate 尚未做系统敏感性分析**  
   EKF Q/P0 虽已显式固定为 3.5.4 数值，但并未针对本数据优化。2 m/s、
   30°、0.03 rad²、0.5 秒等也属于工程选择。

9. **G1 不是端到端纯 GPS**
    公共 map 变换仍依赖 reference course。

10. **历史 full run 与当前论文 run 不能混用**
    历史 bag 缺失精确生成 commit 且含旧 G1；它只能用于 lineage，正式数值
    应引用 `paper_20260803_3268094`。

11. **原始数据含完整 WGS84 路线和校正数据相关 topic**
    公开前需要隐私、许可和 NTRIP/RTCM 再分发审查。

12. **引用与 data license 仍需要 owner 决策**
    代码已有 MIT `LICENSE`，`CITATION.cff` 也已建立，但作者/ORCID/DOI 仍是
    placeholder。`DATA_LICENSE.md` 明确表示当前不授权公开再分发数据。

## 21. 推荐复现步骤

以下命令都应从 `gps_fusion/` 根目录执行。

### 21.1 验证不可变数据

```bash
sha256sum --check CHECKSUMS.sha256
```

### 21.2 构建独立 ROS 2 workspace

```bash
bash scripts/build_ros2_workspace.sh
source /opt/ros/humble/setup.bash
source scripts/ros2_ws/install/setup.bash
repo_root="$(pwd)"
```

### 21.3 运行预检

```bash
ros2 run bikelab_process fusion_preflight \
  --bag "${repo_root}/data/raw/gnss/rosbag2_2026_05_26-17_05_37" \
  --imu-csv "${repo_root}/data/raw/imu/imu_20260526_170222.csv"
```

### 21.4 运行单路生产流程

当前 production 默认已经是 raw gyro。正式命令仍可显式写出，便于人工审计：

```bash
ros2 launch bikelab_process offline_gps_imu_fusion.launch.py \
  bag:="${repo_root}/data/raw/gnss/rosbag2_2026_05_26-17_05_37" \
  imu_file:="${repo_root}/data/raw/imu/imu_20260526_170222.csv" \
  output_bag:="${repo_root}/results/local_runs/fused_raw_gyro_r01" \
  yaw_rate_source:=raw_gyro_z \
  playback_rate:=1.0
```

若要复现 Group 4 式 AHRS rate，使用：

```text
yaw_rate_source:=ahrs_headingspeed
```

不要省略对 rate source 的记录。

### 21.5 评估单路结果

```bash
ros2 run bikelab_process fusion_result_evaluate \
  --bag "${repo_root}/results/local_runs/fused_raw_gyro_r01" \
  --out "${repo_root}/results/local_runs/fused_raw_gyro_r01_evaluation.json"
```

### 21.6 运行四路比较

首先确保 `gps_fusion` 的所有实验代码已提交，再使用唯一的新路径：

```bash
bash scripts/run_four_way_comparison.sh \
  results/local_runs/four_way_r01
```

推荐用统一 post-processing wrapper 生成所有评估、图和 manifest：

```bash
bash scripts/postprocess_four_way_run.sh \
  results/local_runs/four_way_r01 \
  results/local_runs/four_way_r01_release
```

它依次执行：

1. `four_way_compare_evaluate`；
2. `rtk_quality_evaluate`，输出 JSON 和 epoch CSV；
3. publication figure 生成；
4. 对 result bag、provenance/log sidecar 和上述产物生成 artifact manifest 与
   SHA-256 清单。

输出目录包含：

```text
four_way_evaluation.json
rtk_quality.json
rtk_quality_timeline.csv
publication/
artifact_manifest.csv
CHECKSUMS.sha256
```

所有输出路径必须不存在；工具会拒绝覆盖已有数据。若只需单独
调试某一阶段，仍可直接运行 `evaluate_four_way_comparison.sh`、
`rtk_quality_evaluate` 或 `generate_publication_figures.sh`。

## 22. 论文发表前建议增加的评估

### 22.1 独立位置真值

使用与融合输入不同的：

- 参考 RTK/PPK 接收机；
- surveyed control points；
- total station；
- motion capture；
- 经过验证的视觉/激光 SLAM。

报告：

- 2D/3D ATE；
- RPE；
- along-track/cross-track error；
- GNSS outage drift；
- 不同 GNSS 质量等级下的误差。

### 22.2 独立车体 yaw 真值

优先使用：

- 双天线 GNSS heading；
- 参考级 INS；
- motion capture。

同时记录 body yaw 和 velocity course，才能区分传感器错误与真实侧滑。

### 22.3 独立 yaw-rate 真值

raw gyro 和 AHRS headingspeed 来自同一设备链，不能互相充当 ground truth。
需要校准转台或参考级 gyro/INS。

### 22.4 多 run 和分段统计

至少覆盖：

- 多路线、多日期；
- 直行、急转、停车、低速；
- 开阔区、遮挡区；
- 不同速度和磁环境；
- 人工 GNSS outage。

按 run 计算置信区间和 effect size，不应把 20 Hz 样本全部当作相互独立的
统计样本。

### 22.5 动态性能

为了证明高频 yaw-rate 的价值，需要测量：

- turn response；
- yaw/yaw-rate RMSE；
- phase lag；
- overshoot；
- course dropout 期间的短时传播误差；
- latency、jitter 和 drop rate。

仅报告输出 topic 频率不足以证明动态精度提高。

### 22.6 参数和协方差一致性

需要评估：

- course speed gate；
- `c_acc` gate；
- course covariance floor；
- raw/AHRS rate covariance；
- gyro bias 和 process noise；
- 时间 offset；
- 杆臂和安装方向；
- NIS/NEES 或 covariance coverage。

## 23. 每次正式 run 应保存什么

四路 wrapper 现在会在回放前后调用 `collect_run_provenance.py`，自动生成：

```text
<result>.provenance.start.json
<result>.provenance.json
<result>.run.log
```

记录内容包括：

- Git commit、branch、origin、`gps_fusion` scoped status 与 capture 期间是否稳定；
- 完整 launch 命令和有效 YAML 全文/哈希；
- Ubuntu/Python/ROS/RMW 信息和关键 Debian/Python 依赖版本；
- GNSS bag 与 IMU CSV 的文件级 SHA-256 inventory；
- 输入/输出 `ros2 bag info`、topic 数量、输出文件哈希和日志哈希；
- 开始/结束 UTC、launch exit code、完整性错误和最终状态。

工具使用 exclusive create，已存在的 provenance 或日志不会被覆盖。当前归档
缺失精确生成 commit；自动记录只能保证以后的新 run，不能补造历史来源。

post-processing wrapper 再用 `generate_artifact_manifest.py` 为明确选中的 result、
sidecar、evaluation、RTK 评估和图生成 CSV manifest 与 checksum 清单。默认排除：

```text
archive/**
scripts/ros2_ws/build/**
scripts/ros2_ws/install/**
scripts/ros2_ws/log/**
__pycache__ 和 *.pyc
```

约 724 MB 的 `archive/copied_tmp_snapshot` 必须在最终发布审计中再次确认没有
进入发布包。仓库已有 MIT `LICENSE`、占位 `CITATION.cff` 和暂不授权数据公开
再分发的 `DATA_LICENSE.md`。作者/ORCID/DOI、数据所有权、参与者授权、路线隐私和
RTCM/NTRIP 权利必须由 owner 确认，不能从代码或 bag 自动推断。

## 24. 主要代码索引

| 功能 | 文件 |
|---|---|
| 输入预检 | [fusion_preflight.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/fusion_preflight.py) |
| IMU CSV 回放/合并 | [imu_file_player.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/imu_file_player.py) |
| GNSS course 转 yaw | [gnss_course_to_imu.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/gnss_course_to_imu.py) |
| GNSS speed 转 Twist | [velned_to_twist.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/velned_to_twist.py) |
| gated fix | [fix_after_course_gate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/fix_after_course_gate.py) |
| 四路共同起点门控 | [comparison_sensor_gate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/comparison_sensor_gate.py) |
| 单路 production launch | [offline_gps_imu_fusion.launch.py](../scripts/ros2_ws/src/bikelab_process/launch/offline_gps_imu_fusion.launch.py) |
| 单路 production YAML | [offline_gps_imu_fusion.yaml](../scripts/ros2_ws/src/bikelab_process/config/offline_gps_imu_fusion.yaml) |
| 四路 launch | [offline_four_way_compare.launch.py](../scripts/ros2_ws/src/bikelab_process/launch/offline_four_way_compare.launch.py) |
| 四路 YAML | [offline_four_way_compare.yaml](../scripts/ros2_ws/src/bikelab_process/config/offline_four_way_compare.yaml) |
| 单路结果评估 | [fusion_result_evaluate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/fusion_result_evaluate.py) |
| 四路结果评估 | [four_way_compare_evaluate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/four_way_compare_evaluate.py) |
| RTK 质量分层评估 | [rtk_quality_evaluate.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/rtk_quality_evaluate.py) |
| 论文图与源表格 | [publication_figures.py](../scripts/ros2_ws/src/bikelab_process/bikelab_process/publication_figures.py) |
| 四路运行 wrapper | [run_four_way_comparison.sh](../scripts/run_four_way_comparison.sh) |
| 统一后处理 wrapper | [postprocess_four_way_run.sh](../scripts/postprocess_four_way_run.sh) |
| Run provenance | [collect_run_provenance.py](../scripts/collect_run_provenance.py) |
| 发布 manifest/checksum | [generate_artifact_manifest.py](../scripts/generate_artifact_manifest.py) |
| GNSS course 专题说明 | [GNSS_COURSE_METHOD.md](GNSS_COURSE_METHOD.md) |
| 精确评估方法 | [EVALUATION_METHOD.md](EVALUATION_METHOD.md) |
| 固定 commit 论文 run 说明 | [RUN_NOTES.md](../results/four_way_comparison/paper_20260803_3268094/RUN_NOTES.md) |
| 固定 commit 四路报告 | [four_way_evaluation.json](../results/four_way_comparison/paper_20260803_3268094/analysis/four_way_evaluation.json) |
| 历史正式四路报告 | [four_way_evaluation_v3.json](../results/four_way_comparison/full_run/four_way_evaluation_v3.json) |
| 发布待确认决策 | [RELEASE_DECISIONS_REQUIRED.md](RELEASE_DECISIONS_REQUIRED.md) |

## 25. 当前最简洁、最严谨的项目结论

> 本项目完成了一个二维离线 GNSS/IMU 融合数据链：GNSS position 提供全局
> 位置，GNSS course 在运动时提供低频绝对方向，IMU raw gyro 或 AHRS
> headingspeed 提供约 20 Hz yaw-rate，local/global EKF 生成连续里程计。
> 固定 commit `3268094...` 的 1× 正式回放已完成：G2 输出 4.3099 Hz，
> G3/G4 约 19.81 Hz；三组 moving yaw 对 fix-derived course 的中位绝对差为
> 0.81–0.93°，P95 约 4.08–4.12°。provenance 确认源码 scope clean/stable、
> 运行 completed 且无 integrity error；RTK 分层、论文图和 artifact checksum 也已
> 生成和验证。所有当前误差数字都是同源 GNSS 内部一致性诊断；即使限定
> RTK fixed/`hAcc` 区间，也只能称为 same-receiver pseudo-reference，不能替代
> 独立位置、车体 yaw 和 yaw-rate ground truth 验证。
