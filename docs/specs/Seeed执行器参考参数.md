# 使用Seeed参考参数与MuJoCo内置执行器

## 来源和选择

官方配套仓库固定在[Seeed-Projects/Borot-Arm_Mujoco，7456d8bc](https://github.com/Seeed-Projects/Borot-Arm_Mujoco/tree/7456d8bc3cc6d9c470680988543f90bc8f3b03b0)。

- [基础力矩控制示例](https://github.com/Seeed-Projects/Borot-Arm_Mujoco/blob/7456d8bc3cc6d9c470680988543f90bc8f3b03b0/reBotArm_ros2_DM/src/rebotarm_mujoco/rebotarm_mujoco/mujoco_torque_control.py)：Kp `[10,10,8,4,3,2]`、Kd `[1.2,1.2,0.9,0.35,0.25,0.2]`，通用仿真力矩限制18Nm。
- [接触抓取示例](https://github.com/Seeed-Projects/Borot-Arm_Mujoco/blob/7456d8bc3cc6d9c470680988543f90bc8f3b03b0/reBotArm_ros2_DM/src/rebotarm_mujoco/rebotarm_mujoco/mujoco_physics_grasp.py)：另有较高的臂参数 `[140,140,110,55,38,28]`，不是同一套默认值；夹指Kp1800、Kd18、推力限制32N。
- [MoveIt关节限制](https://github.com/Seeed-Projects/Borot-Arm_Mujoco/blob/7456d8bc3cc6d9c470680988543f90bc8f3b03b0/reBotArm_ros2_DM/src/rebotarm_moveit_config/config/joint_limits.yaml)：臂关节1rad/s、1rad/s²，默认速度/加速度缩放均0.2；左指0.08m/s、0.5m/s²。
- [Seeed电机规格](https://www.seeedstudio.com/DM4340P-Actuator-p-6663.html)：DM4340P额定9Nm/峰值27Nm，DM4310额定3Nm/峰值7Nm。它们是厂家规格，不是用户这台机械臂实测值。

最终采用基础控制示例的臂增益，总驱动力矩上限为 `[18,18,18,7,7,7]` Nm：取官方基础示例18Nm与厂家峰值27/7Nm的较小者。夹指使用官方抓取示例参数。旧版3000/1500增益和150/50Nm限制不再用于本轮试跑。

首轮曾把额定9/3Nm当作瞬态硬上限；005000伸展姿态的参考重力需求约9.89Nm，超过9Nm，出现肩关节饱和下垂与54.3°跟踪误差。这是限矩选择不当，保留在 `reports/task1_official_v4`，不作为最终结果。只修正上限，不提高PD。18/7Nm是本轮仿真瞬态限矩，不是允许真机长时间持续输出峰值力矩，也没有模拟热保护。

## 没有自行编写电机力矩模型

执行器使用MuJoCo内置`position`，由引擎计算位置误差、速度阻尼与动力学。MuJoCo也有`dcmotor`等更细模型，但缺少本机可核验的电气/传动参数，不能随意填入参数冒充达妙电机。本轮是采用官方参数的原生位置伺服近似，不是完整复刻电机固件POS_VEL或MIT控制环。

原生position的kv阻尼实际速度，未额外加入上游控制器的目标速度前馈项；因此不能称为逐项复刻官方ROS控制律。

重力补偿改用`body gravcomp=1`与`joint actuatorgravcomp=true`。在`joint actuatorfrcrange`中限制包含重力补偿的总驱动力矩。没有通过额外`qfrc_applied`绕过限矩，也不在控制循环中改写实际qpos/qvel。[MuJoCo对应说明](https://mujoco.readthedocs.io/en/3.8.0/XMLreference.html#body-joint-actuatorgravcomp)

## 速度与加速度究竟限制在哪里

Ruckig仅负责把VLA原始目标变成连续参考轨迹，不充当执行器。其输出写入ctrl，实际反馈仍来自mj_step。

本轮按官方规划默认缩放，臂参考速度上限为0.2rad/s（11.46°/秒），参考加速度上限0.2rad/s²（11.46°/秒²）；夹指参考速度0.016m/s、加速度0.1m/s²。没有另设有限jerk上限。全都属于参考轨迹限制，**不能冒充实际关节速度的绝对机械上限**。实际qvel/qacc在每个2ms物理子步独立统计，碰撞和初始接触可以导致短暂超出参考值。

上游规划原始臂速度1rad/s不是厂家电机最高转速；本次0.2缩放也不是任意声称的电机硬限速。[Ruckig官方说明](https://docs.ruckig.com/installation.html)

## 本机验收

执行了固定目标、小角度阶跃、旧VLA缓存动作重放三项检查。参考速度和加速度均不超过0.2，实际速度峰值约0.336rad/s，总力矩未超过18/7Nm。初始约0.85mm的既有网格自接触造成短暂响应；固定目标6秒后的漂移约0.18°以内、速度接近0。没有用直接改写状态的方式消除该响应。

单元检查另验证Ruckig reset从反馈初始化、实际反馈与参考不同、无外加力矩绕过。详见`reports/actuator_official/servo_acceptance.json`。

## 相机与测试协议

使用用户认可的`scene_task1_camera_review.xml`相机、物体和材质，生成最终场景`scene_task1_seeed_actuators_final.xml`（不带final的文件保留为首轮9/3Nm历史场景）；只改变执行器和原生重力补偿配置。成功判定从实际几何读取盒子尺寸、盘子位置/半径，不再沿用旧场景硬编码。

环境与CLI均默认`actuation_profile='seeed_official'`；`legacy`仅用于历史重现。原始动作、限位后的Ruckig参考、实际关节角、速度、总力矩均分别记录；reference向量前六维是rad，最后一维是夹指滑动距离m，不是夹爪电机角。observation.state最后一维仍保留电机角度接口。

最终试跑seed0、每模型900控制步/30仿真秒、每块执行50步。三次均只做一个固定初始场景，属于工程检查，不能当作标准成功率评测。首轮历史试跑为1350步/45秒。与旧20秒、旧相机/旧执行器的结果不能直接混成一个成功率。

服务器显卡均繁忙，最终服务使用CPU、8个计算线程和1个interop线程、CUDA_VISIBLE_DEVICES为空（首轮历史试跑为2线程）；模型仍加载真实基础权重或真实004000/005000检查点，执行只读推理。仿真等待网络结果，视频按30Hz仿真时间录制，不能代表实时性能。未改训练数据、模型权重或其他人的任务。

## 仍未完成的标定

相机、盒子尺寸与摆放仍属于图像估计；夹爪电机角到滑块位移仍用原有线性近似，缺少实测传动关系。参考规划器缩放0.2会使实际运动明显滞后于模型原始目标，本轮验证的是受限伺服下的行为，不保证与训练时真机执行节奏一致。不能据此单独判定训练是否成功。最终视频和结果见 `reports/task1_seeed_final`。
