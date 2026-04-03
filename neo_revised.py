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

# ============================================
# 胶囊体可视化配置
# ============================================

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

#示例2: 立方体
#s0 = sg.Cuboid([0.1, 0.1, 0.1], pose=sm.SE3(0.52, 0.4, 0.3))
#s0.v = [0, -0.3, 0, 0, 0, 0]


# 示例3: 圆柱体
#s2 = sg.Cylinder(radius=0.05, length=0.15, pose=sm.SE3(0.45, 0.25, 0.55))
#s2.v = [0, -0.15, 0, 0, 0, 0]

s1 = sg.Cylinder(radius=0.05, length=0.15, pose=sm.SE3(0.1, 0.35, 0.65))
s1.v = [0, -0.2, 0, 0, 0, 0]

s2 = sg.Cylinder(radius=0.05, length=0.15, pose=sm.SE3(0.3, 0.28, 0.58))
s2.v = [0, -0.15, 0, 0, 0, 0]

# 障碍物列表 - 在这里添加或移除障碍物
collisions = [s2,s1]

# Make a target
target = sg.Sphere(radius=0.02, pose=sm.SE3(0.6, -0.2, 0.0))
# Add the Panda and shapes to the simulator
env.add(panda)
#env.add(s2)
#env.add(s1)
#env.add(target)
# ============================================
# 胶囊体可视化辅助函数
# ============================================
# 在 env.add(panda) 之后，添加以下代码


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
    """DPAX增强版 - 为每个连杆单独添加碰撞约束"""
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
    
    # ========== 关键修改：为每个连杆单独生成约束 ==========
    # 所有需要检查的连杆
    all_links = ['panda_link0', 'panda_link1', 'panda_link2', 
                 'panda_link3', 'panda_link4', 'panda_link5', 
                 'panda_link6', 'panda_link7', 'panda_link8',
                'panda_hand', 'panda_leftfinger', 'panda_rightfinger']
    
    # For each collision in the scene
    for idx, collision in enumerate(collisions):
        obs_type = collision.__class__.__name__
        
        # 获取障碍物位置
        if hasattr(collision, 'T'):
            obs_pos = collision.T[:3, 3]
        else:
            obs_pos = collision.pose[:3, 3] if hasattr(collision, 'pose') else [0,0,0]
        
        obs_radius = collision.radius if hasattr(collision, 'radius') else 0.05
        
        # 计算到每个连杆的最小距离
        min_dist = float('inf')
        
        # 为每个连杆生成碰撞约束
        for link_name in all_links:
            try:
                if link_name in panda.link_dict:
                    link_obj = panda.link_dict[link_name]
                    
                    # 使用dpax函数为这个连杆生成碰撞约束
                    c_Ain, c_bin = dpax_integration.link_collision_damper_dpax(
                        panda,
                        collision,
                        panda.q[:n],
                        0.6,      # di: 影响距离
                        0.1,     # ds: 安全距离  
                        4.0,      # xi: 增益
                        start=link_obj,  # 从当前连杆开始
                        end=link_obj,    # 到当前连杆结束（只检查这一个连杆）
                    )
                    
                    if c_Ain is not None and c_bin is not None:
                        total_constraints += c_Ain.shape[0]
                        
                        # 调整c_Ain的维度
                        if c_Ain.shape[1] < (n + 6):
                            padding = np.zeros((c_Ain.shape[0], n + 6 - c_Ain.shape[1]))
                            c_Ain = np.hstack([c_Ain, padding])
                        elif c_Ain.shape[1] > (n + 6):
                            c_Ain = c_Ain[:, :n+6]
                        
                        if hasattr(c_bin, 'ndim') and c_bin.ndim == 2:
                            c_bin = c_bin.flatten()
                        
                        Ain = np.vstack([Ain, c_Ain])
                        bin_vec = np.hstack([bin_vec, c_bin])
                    
                    # 计算该连杆到障碍物的距离（用于显示）
                    T_link = panda.fkine(panda.q, end=link_obj)
                    link_pos = T_link.t
                    dist = np.linalg.norm(link_pos - obs_pos) - obs_radius
                    if dist < min_dist:
                        min_dist = dist
                        
            except Exception as e:
                pass
        
        obstacle_distances[f"{obs_type}_{idx}"] = max(0, min_dist)
    
    # 更新调试信息
    collision_debug['distances'] = obstacle_distances
    collision_debug['active_constraints'] = total_constraints
    collision_debug['min_distance'] = min(obstacle_distances.values()) if obstacle_distances else float('inf')
    
    # 如果检测到危险，打印警告
    if collision_debug['min_distance'] < 0.08:
        print(f"⚠️ 危险！最小距离: {collision_debug['min_distance']:.3f}m, 约束数: {total_constraints}")
    
    c = np.r_[-panda.jacobm(panda.q).reshape((n,)), np.zeros(6)]

    # The lower and upper bounds
    lb = -np.r_[panda.qdlim[:n], 10 * np.ones(6)]
    ub = np.r_[panda.qdlim[:n], 10 * np.ones(6)]

    try:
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

    panda.qd[:n] = qd[:n]
    env.step(0.01)

    if tracker:
        step_time = time.perf_counter() - start_time
        tracker.record(step_time, collision_debug.get('min_distance', 0.5), 
                      collision_debug.get('active_constraints', 0))
    
    return arrived
def run_optimized():
    """运行优化主控制循环 - 完整优化版"""
    arrived = False
    step_count = 0
    max_steps = 1000  # 减少最大步数
    
    # 记录统计信息
    min_distances = {}
    max_constraints = 0
    step_times = []
    distance_history = []
    
    # 创建性能跟踪器
    tracker = PerformanceTracker("DPAX增强版")
    
    print("=" * 60)
    print("开始避障控制循环")
    print(f"目标位置: {target.T[:3, -1]}")
    print(f"初始末端: {panda.fkine(panda.q).t}")
    print(f"障碍物数量: {len(collisions)}")
    print("=" * 60)
    
    # 打印表头
    print(f"{'步数':>5} | {'状态':^4} | {'最小距离':^8} | {'约束数':^6} | {'到目标':^8}")
    print("-" * 55)
    
    consecutive_stuck = 0
    distance_history_for_termination = []
    
    while not arrived and step_count < max_steps:
        step_count += 1
        
        # 计时开始
        start_time = time.perf_counter()
        
        # 执行控制步骤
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
        
        # 计算到目标的距离
        Te = panda.fkine(panda.q)
        current_distance = np.linalg.norm(Te.t - target.T[:3, -1])
        distance_history_for_termination.append(current_distance)
        
        # 记录各障碍物最小距离
        for name, dist in distances.items():
            if name not in min_distances:
                min_distances[name] = dist
            else:
                min_distances[name] = min(min_distances[name], dist)
        
        if active_constraints > max_constraints:
            max_constraints = active_constraints
        
        # 每10步打印一次状态（更频繁观察）
        if step_count % 10 == 0 or step_count == 1:
            # 状态符号
            if overall_min > 0.15:
                status = "安全"
            elif overall_min > 0.08:
                status = "接近"
            else:
                status = "危险"
            
            print(f"{step_count:5d} | {status:^4} | {overall_min:8.3f} | {active_constraints:6d} | {current_distance:8.3f}")
        
        # ========== 提前终止条件 ==========
        
        # 1. 到达目标（距离小于阈值）
        '''
        if current_distance < 0.02:
            print(f"\n✓ 到达目标! (距离: {current_distance:.3f}m, 步数: {step_count})")
            arrived = True
            break
        '''
        # 2. 接近目标且稳定（连续10步距离都很小）
        if len(distance_history_for_termination) > 10:
            last_10 = distance_history_for_termination[-10:]
            if np.mean(last_10) < 0.05 and np.std(last_10) < 0.01:
                print(f"\n✓ 已稳定接近目标 (平均距离: {np.mean(last_10):.3f}m)")
                arrived = True
                break
        
        # 3. 检查是否卡住（速度太小）
        joint_velocity = np.linalg.norm(panda.qd[:n])
        if joint_velocity < 0.001:
            consecutive_stuck += 1
            if consecutive_stuck > 30:
                print(f"\n⚠️ 机器人连续30步卡住，提前结束")
                break
        else:
            consecutive_stuck = 0

        # 5. 检查危险距离
        if overall_min < 0.05 and overall_min != float('inf'):
            print(f"  ⚠️ 危险! 距离过近: {overall_min:.3f}m")
    
    # 设置最终结果并输出报告
    Te = panda.fkine(panda.q)
    final_distance = np.linalg.norm(Te.t - target.T[:3, -1])
    tracker.set_result(arrived, Te.t, target.T[:3, -1])
    tracker.report()
    
    # 额外输出各障碍物距离
    if min_distances:
        print(f"\n各障碍物最小距离:")
        for name, dist in sorted(min_distances.items()):
            # 美化输出
            if 'Sphere' in name:
                display_name = "球体"
            elif 'Cylinder' in name:
                display_name = "圆柱体"
            elif 'Cuboid' in name:
                display_name = "立方体"
            else:
                display_name = name.replace('_0', '').replace('_1', '')
            print(f"  {display_name}: {dist:.3f} m")
    
    # 输出总结
    print("\n" + "=" * 60)
    print("控制总结")
    print("=" * 60)
    print(f"终止原因: {'到达目标' if arrived else '超时/卡住'}")
    print(f"实际步数: {step_count}/{max_steps}")
    print(f"最终到目标距离: {final_distance:.3f} m")
    if min_distances:
        min_all = min(min_distances.values())
        if min_all > 0.1:
            print(f"避障效果: ✅ 优秀 (最小距离 {min_all:.3f}m)")
        elif min_all > 0.05:
            print(f"避障效果: ⚠️ 良好 (最小距离 {min_all:.3f}m)")
        else:
            print(f"避障效果: ❌ 危险 (最小距离 {min_all:.3f}m)")
    print("=" * 60)
    
    return arrived

if __name__ == "__main__":
    run_optimized()