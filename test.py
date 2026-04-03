#!/usr/bin/env python
"""
@author Jesse Haviland
"""

"""
Comments by wenhao:
For working with RVC3 python toolbox, downgrade the websockets library 
pip uninstall websockets
pip install websockets==13.1

In line 390 of SwiftRoute.py of Swift library, make the following correction for Windows System  
self.path = urllib.parse.unquote(self.path[10:])# change path[9:] to path[10:]

"""
# pip install rvc3python
import dpax_integration
import swift
import spatialgeometry as sg
import roboticstoolbox as rtb
import spatialmath as sm
import numpy as np
import qpsolvers as qp
import proxsuite
import time

# 性能测量（通用版）

class PerformanceTracker:
    def __init__(self, name="未命名"):
        self.name = name
        self.step_times = []      # 每步耗时
        self.distances = []       # 每步最小距离
        self.constraints = []     # 每步约束数
        self.arrived = False
        self.steps = 0
        
    def record(self, step_time, min_dist, cons_count):
        self.step_times.append(step_time)
        self.distances.append(min_dist)
        self.constraints.append(cons_count)
        self.steps = len(self.step_times)
    
    def set_result(self, arrived, final_pos, target_pos):
        self.arrived = arrived
        self.final_pos = final_pos
        self.target_pos = target_pos
        self.final_distance = np.linalg.norm(final_pos - target_pos)
    
    def report(self):
        if not self.step_times:
            return
        print("\n" + "=" * 60)
        print(f"性能统计报告 - {self.name}")
        print("=" * 60)
        
        # 计算效率
        avg_time = np.mean(self.step_times) * 1000
        max_time = np.max(self.step_times) * 1000
        min_time = np.min(self.step_times) * 1000
        
        print(f"\n【计算效率】")
        print(f"  总步数: {self.steps}")
        print(f"  平均耗时: {avg_time:.2f} ms")
        print(f"  最大耗时: {max_time:.2f} ms")
        print(f"  最小耗时: {min_time:.2f} ms")
        print(f"  控制周期: 50 ms")
        print(f"  实时性: {'✓ 满足' if max_time < 50 else '✗ 超时'}")
        
        # 避障效果
        if self.distances:
            min_dist = np.min(self.distances)
            avg_dist = np.mean(self.distances)
            danger_ratio = np.sum(np.array(self.distances) <= 0.08) / len(self.distances) * 100
            
            print(f"\n【避障效果】")
            print(f"  最小距离: {min_dist:.3f} m")
            print(f"  平均距离: {avg_dist:.3f} m")
            print(f"  危险距离占比(<0.08m): {danger_ratio:.1f}%")
            print(f"  最大激活约束数: {np.max(self.constraints) if self.constraints else 0:.0f}")
        
        # 任务结果
        print(f"\n【任务结果】")
        print(f"  到达目标: {'✓ 是' if self.arrived else '✗ 否'}")
        print(f"  最终末端位置: ({self.final_pos[0]:.2f}, {self.final_pos[1]:.2f}, {self.final_pos[2]:.2f})")
        print(f"  到目标距离: {self.final_distance:.3f} m")
        
        print("=" * 60)

# Launch the simulator Swift
env = swift.Swift()
env.launch()

# Create a Panda robot object
panda = rtb.models.Panda()

# Set joint angles to ready configuration
panda.q = panda.qr

# Number of joint in the panda which we are controlling
n = 7

# 障碍物配置区域 - 方便更换不同形状的障碍物
# 支持形状: Sphere, Cuboid, Cylinder, Capsule
# 每个障碍物可以设置: 形状、参数、位置、速度

# 示例1: 球体
s0 = sg.Sphere(radius=0.06, pose=sm.SE3(0.52, -0.05, 0.32))
s0.v = [0, -0.1, 0, 0, 0, 0]  

# 示例2: 立方体
#s0 = sg.Cuboid([0.1, 0.1, 0.1], pose=sm.SE3(0.52, 0.4, 0.3))
#s0.v = [0, -0.2, 0, 0, 0, 0]


# 示例3: 圆柱体
s1 = sg.Cylinder(radius=0.05, length=0.15, pose=sm.SE3(0.1, 0.35, 0.65))
s1.v = [0, -0.2, 0, 0, 0, 0]

# 障碍物列表 - 在这里添加或移除障碍物
collisions = [s0, s1]

# Make a target
target = sg.Sphere(radius=0.02, pose=sm.SE3(0.6, -0.2, 0.0))

# Add the Panda and shapes to the simulator
env.add(panda)
env.add(s0)
env.add(s1)
env.add(target)

# Set the desired end-effector pose to the location of target
Tep = panda.fkine(panda.q)
Tep.A[:3, 3] = target.T[:3, -1]
# Tep.A[2, 3] += 0.1

collision_debug = {
    'min_distance': float('inf'),
    'active_constraints': 0,
    'closest_obstacle': None,
    'step_count': 0
}

def step(tracker=None):
    """
    原始版本的控制步骤
    tracker: 可选的性能跟踪器
    """
    start_time = time.perf_counter() if tracker else None
    
    # The pose of the Panda's end-effector
    Te = panda.fkine(panda.q)

    # Transform from the end-effector to desired pose
    eTep = Te.inv() * Tep

    # Spatial error
    e = np.sum(np.abs(np.r_[eTep.t, eTep.rpy() * np.pi / 180]))

    # Calulate the required end-effector spatial velocity for the robot
    # to approach the goal. Gain is set to 1.0
    v, arrived = rtb.p_servo(Te, Tep, 0.5, 0.01)

    # Gain term (lambda) for control minimisation
    Y = 0.01

    # Quadratic component of objective function
    Q = np.eye(n + 6)

    # Joint velocity component of Q
    Q[:n, :n] *= Y

    # Slack component of Q
    Q[n:, n:] = (1 / e) * np.eye(6)

    # The equality contraints
    Aeq = np.c_[panda.jacobe(panda.q), np.eye(6)]
    beq = v.reshape((6,))

    # The inequality constraints for joint limit avoidance
    Ain = np.zeros((n + 6, n + 6))
    bin = np.zeros(n + 6)

    # The minimum angle (in radians) in which the joint is allowed to approach
    # to its limit
    ps = 0.05
    pi = 0.9

    # Form the joint limit velocity damper
    Ain[:n, :n], bin[:n] = panda.joint_velocity_damper(ps, pi, n)

    # 计算碰撞约束（用于性能统计）
    total_constraints = 0
    min_dist = 0.5  # 默认安全距离
    
    # For each collision in the scene
    for collision in collisions:
        c_Ain, c_bin = panda.link_collision_damper(
            collision,
            panda.q[:n],
            0.3,
            0.05,
            1.0,
            start=panda.link_dict["panda_link1"],
            end=panda.link_dict["panda_hand"],
        )

        if c_Ain is not None and c_bin is not None:
            total_constraints += c_Ain.shape[0]
            c_Ain = np.c_[c_Ain[:,:7], np.zeros((c_Ain.shape[0], 6))]
            Ain = np.r_[Ain, c_Ain]
            bin = np.r_[bin, c_bin]
            
            # 计算最小距离（近似）
            if hasattr(collision, 'T'):
                obs_pos = collision.T[:3, 3]
            else:
                obs_pos = collision.pose[:3, 3] if hasattr(collision, 'pose') else [0,0,0]
            dist = np.linalg.norm(Te.t - obs_pos)
            if dist < min_dist:
                min_dist = dist

    # Linear component of objective function
    c = np.r_[-panda.jacobm(panda.q).reshape((n,)), np.zeros(6)]

    # The lower and upper bounds
    lb = -np.r_[panda.qdlim[:n], 10 * np.ones(6)]
    ub = np.r_[panda.qdlim[:n], 10 * np.ones(6)]

    # Solve for the joint velocities dq
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="osqp")
    
    # Apply the joint velocities
    panda.qd[:n] = qd[:n]

    # Step the simulator
    env.step(0.01)
    
    # 记录性能数据
    if tracker:
        step_time = time.perf_counter() - start_time
        tracker.record(step_time, min_dist, total_constraints)

    return arrived

def step2_dpax_optimized(tracker=None):

    global collision_debug
    
    start_time = time.perf_counter() if tracker else None
    
    # The pose of the Panda's end-effector
    Te = panda.fkine(panda.q)

    # Transform from the end-effector to desired pose
    eTep = Te.inv() * Tep

    # Spatial error
    e = np.sum(np.abs(np.r_[eTep.t, eTep.rpy() * np.pi / 180]))

    # Calculate the required end-effector spatial velocity
    v, arrived = rtb.p_servo(Te, Tep, 0.5, 0.01)

    # Gain term (lambda) for control minimisation
    Y = 0.01

    # Quadratic component of objective function
    Q = np.eye(n + 6)

    # Joint velocity component of Q
    Q[:n, :n] *= Y

    # Slack component of Q
    if e > 0:
        Q[n:, n:] = (1 / e) * np.eye(6)
    else:
        Q[n:, n:] = 1e6 * np.eye(6)

    # The equality constraints
    Aeq = np.c_[panda.jacobe(panda.q), np.eye(6)]
    beq = v.reshape((6,))

    # The inequality constraints for joint limit avoidance
    Ain = np.zeros((n + 6, n + 6))
    bin_vec = np.zeros(n + 6)

    # Form the joint limit velocity damper
    Ain[:n, :n], bin_vec[:n] = panda.joint_velocity_damper(0.05, 0.9, n)

    # 为每个障碍物记录距离
    obstacle_distances = {}
    total_constraints = 0
    
    # For each collision in the scene
    for idx, collision in enumerate(collisions):
        # 获取障碍物类型
        obs_type = collision.__class__.__name__
        
        # 使用dpax函数生成碰撞约束
        c_Ain, c_bin = dpax_integration.link_collision_damper_dpax(
            panda,
            collision,
            panda.q[:n],
            0.5,      # di: 增大影响距离
            0.08,     # ds: 增大最小距离  
            2.0,      # xi: 增大增益
            start=panda.link_dict["panda_link1"],
            end=panda.link_dict["panda_hand"],
        )
        
        if c_Ain is not None and c_bin is not None:
            total_constraints += c_Ain.shape[0]
            
            # 计算到该障碍物的最小距离
            # 获取障碍物位置
            if hasattr(collision, 'T'):
                obs_pos = collision.T[:3, 3]
            elif hasattr(collision, 'pose'):
                if isinstance(collision.pose, np.ndarray):
                    obs_pos = collision.pose[:3, 3]
                elif hasattr(collision.pose, 'A'):
                    obs_pos = collision.pose.A[:3, 3]
                else:
                    obs_pos = collision.pose[:3, 3]  # SE3对象
            else:
                obs_pos = np.array([0, 0, 0])
            
            # 计算机械臂每个关键点到障碍物的距离
            min_dist = float('inf')
            
            # 检查多个关键点，找到最近距离
            for link_name in ["panda_link3", "panda_link5", "panda_hand"]:
                try:
                    T_link = panda.fkine(panda.q, end=panda.link_dict[link_name])
                    link_pos = T_link.t
                    dist = np.linalg.norm(link_pos - obs_pos)
                    
                    # 减去障碍物半径（粗略估算）
                    if obs_type == 'Sphere':
                        obs_radius = collision.radius if hasattr(collision, 'radius') else 0.05
                        dist = max(0, dist - obs_radius)
                    elif obs_type == 'Cylinder':
                        obs_radius = collision.radius if hasattr(collision, 'radius') else 0.05
                        dist = max(0, dist - obs_radius)
                    elif obs_type == 'Cuboid':
                        # 立方体：使用包围球半径估算
                        size = collision.size if hasattr(collision, 'size') else [0.1, 0.1, 0.1]
                        obs_radius = np.linalg.norm(size) / 2
                        dist = max(0, dist - obs_radius)
                    else:
                        dist = max(0, dist - 0.05)  # 默认半径
                    
                    if dist < min_dist:
                        min_dist = dist
                except:
                    pass
            
            # 存储该障碍物的距离
            obstacle_distances[f"{obs_type}_{idx}"] = min_dist
            
            # 调整c_Ain的维度
            if c_Ain.shape[1] < (n + 6):
                padding = np.zeros((c_Ain.shape[0], n + 6 - c_Ain.shape[1]))
                c_Ain = np.hstack([c_Ain, padding])
            elif c_Ain.shape[1] > (n + 6):
                c_Ain = c_Ain[:, :n+6]
            
            # 确保c_bin是1D数组
            if hasattr(c_bin, 'ndim') and c_bin.ndim == 2:
                c_bin = c_bin.flatten()
            
            # 堆叠约束
            Ain = np.vstack([Ain, c_Ain])
            bin_vec = np.hstack([bin_vec, c_bin])
        else:
            # 没有约束激活时，距离设为较大值
            obstacle_distances[f"{obs_type}_{idx}"] = 0.5  # 安全距离
    
    # 更新调试信息
    collision_debug['distances'] = obstacle_distances
    collision_debug['active_constraints'] = total_constraints
    collision_debug['min_distance'] = min(obstacle_distances.values()) if obstacle_distances else float('inf')
    
    c = np.r_[-panda.jacobm(panda.q).reshape((n,)), np.zeros(6)]

    # The lower and upper bounds
    lb = -np.r_[panda.qdlim[:n], 10 * np.ones(6)]
    ub = np.r_[panda.qdlim[:n], 10 * np.ones(6)]

    try:
        # 解决QP问题
        qd = qp.solve_qp(
            Q, c, Ain, bin_vec, Aeq, beq, 
            lb=lb, ub=ub, 
            solver="osqp",
            verbose=False,
            eps_abs=1e-4,
            eps_rel=1e-4,
            max_iter=1000
        )
        
        if qd is None:
            qd = np.zeros(n + 6)
            
    except Exception as e:
        qd = np.zeros(n + 6)

    # Apply the joint velocities to the Panda
    panda.qd[:n] = qd[:n]

    # Step the simulator
    env.step(0.01)

    if tracker:
        step_time = time.perf_counter() - start_time
        tracker.record(step_time, collision_debug.get('min_distance', 0.5), 
                      collision_debug.get('active_constraints', 0))
    
    return arrived

def run_optimized():
    """运行优化主控制循环 - 精简版"""
    arrived = False
    step_count = 0
    max_steps = 500
    
    # 记录统计信息
    min_distances = {}
    max_constraints = 0
    step_times = []          # 每步耗时
    distance_history = []    # 距离历史
    
    # 创建性能跟踪器
    tracker = PerformanceTracker("DPAX增强版")
    
    print("=" * 60)
    print("开始避障控制循环")
    print(f"目标位置: {target.T[:3, -1]}")
    print(f"初始末端: {panda.fkine(panda.q).t}")
    print(f"障碍物数量: {len(collisions)}")
    print("=" * 60)
    
    # 打印表头
    print(f"{'步数':>5} | {'状态':^4} | {'最小距离':^8} | {'约束数':^6}")
    print("-" * 45)
    
    consecutive_stuck = 0
    
    while not arrived and step_count < max_steps:
        step_count += 1
        
        # 计时开始
        start_time = time.perf_counter()
        
        # 执行控制步骤（传入tracker）
        arrived = step2_dpax_optimized(tracker)
        
        # 计时结束
        step_time = time.perf_counter() - start_time
        step_times.append(step_time)
        
        # 获取当前状态
        distances = collision_debug.get('distances', {})
        active_constraints = collision_debug.get('active_constraints', 0)
        overall_min = collision_debug.get('min_distance', float('inf'))
        
        # 记录距离
        distance_history.append(overall_min)
        
        # 记录各障碍物最小距离
        for name, dist in distances.items():
            if name not in min_distances:
                min_distances[name] = dist
            else:
                min_distances[name] = min(min_distances[name], dist)
        
        if active_constraints > max_constraints:
            max_constraints = active_constraints
        
        # 每20步打印一次状态
        if step_count % 20 == 0 or step_count == 1:
            # 状态符号
            if overall_min > 0.15:
                status = "安全"
            elif overall_min > 0.08:
                status = "接近"
            else:
                status = "危险"
            
            print(f"{step_count:5d} | {status:^4} | {overall_min:8.3f} | {active_constraints:6d}")
        
        # 只检查严重危险
        if overall_min < 0.05:
            print(f"⚠️ 危险! 距离过近: {overall_min:.3f}m")
        
        # 检查是否卡住
        if step_count > 20 and np.linalg.norm(panda.qd[:n]) < 0.001:
            print(f"\n⚠️ 步数 {step_count}: 机器人可能卡住了")
            break
    
    # 设置最终结果并输出报告
    Te = panda.fkine(panda.q)
    tracker.set_result(arrived, Te.t, target.T[:3, -1])
    tracker.report()
    
    # 额外输出各障碍物距离
    if min_distances:
        print(f"\n各障碍物最小距离:")
        for name, dist in min_distances.items():
            short_name = name.replace('_0', '').replace('_1', '')
            print(f"  {short_name}: {dist:.3f} m")
    
    return arrived


if __name__ == "__main__":
    run_optimized()