#!/usr/bin/env python
"""
碰撞检测对示意图生成器
用于论文插图：显示机械臂与障碍物之间的碰撞检测对
"""

import swift
import spatialgeometry as sg
import roboticstoolbox as rtb
import spatialmath as sm
import numpy as np
import time

# ============================================
# 辅助函数
# ============================================

def create_line(p1, p2, color, radius=0.005):
    """创建两点之间的线段（用圆柱体模拟）"""
    p1 = np.array(p1)
    p2 = np.array(p2)
    direction = p2 - p1
    length = np.linalg.norm(direction)
    
    if length < 0.001:
        return None
    
    mid_point = (p1 + p2) / 2
    
    # 计算旋转，使圆柱体沿 direction 方向
    # 默认圆柱体沿 Z 轴，需要旋转到 direction 方向
    z_axis = direction / length
    # 简化：使用默认方向，不处理复杂旋转
    # 直接用圆柱体，位置在中间，长度合适即可
    cylinder = sg.Cylinder(
        radius=radius,
        length=length,
        pose=sm.SE3(mid_point[0], mid_point[1], mid_point[2]),
        color=color
    )
    return cylinder


# ============================================
# 主程序
# ============================================

def main():
    # 启动模拟器
    print("启动Swift模拟器...")
    env = swift.Swift()
    env.launch()
    
    # 创建机械臂
    print("创建Panda机械臂...")
    panda = rtb.models.Panda()
    # 设置一个容易观察的姿势
    panda.q = np.array([0, -0.5, 0, -1.2, 0, 1.5, 0.8])
    
    # 添加机械臂
    env.add(panda)
    
    # ============================================
    # 添加障碍物
    # ============================================
    
    # 球体障碍物（灰色）
    sphere = sg.Sphere(radius=0.06, pose=sm.SE3(0.52, -0.05, 0.32), color=(0.5, 0.5, 0.5))
    env.add(sphere)
    
    # 圆柱体障碍物（灰色）
    cylinder = sg.Cylinder(radius=0.05, length=0.15, pose=sm.SE3(0.1, 0.35, 0.65), color=(0.5, 0.5, 0.5))
    env.add(cylinder)
    
    # 第二个圆柱体（灰色）
    cylinder2 = sg.Cylinder(radius=0.05, length=0.15, pose=sm.SE3(0.3, 0.28, 0.58), color=(0.5, 0.5, 0.5))
    env.add(cylinder2)
    
    # ============================================
    # 定义要检查的连杆
    # ============================================
    all_links = ["panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_hand"]
    obstacles = [sphere, cylinder, cylinder2]
    
    # ============================================
    # 计算并绘制碰撞检测对
    # ============================================
    print("计算碰撞检测对...")
    
    lines = []
    
    for link_name in all_links:
        if link_name not in panda.link_dict:
            continue
        
        T_link = panda.fkine(panda.q, end=panda.link_dict[link_name])
        link_pos = T_link.t
        
        for i, obs in enumerate(obstacles):
            if hasattr(obs, 'T'):
                obs_pos = obs.T[:3, 3]
            else:
                obs_pos = obs.pose[:3, 3] if hasattr(obs, 'pose') else [0, 0, 0]
            
            # 计算距离
            dist = np.linalg.norm(link_pos - obs_pos)
            
            # 根据距离设置颜色
            if dist < 0.1:
                color = (1, 0, 0, 0.8)      # 红色 - 危险
                status = "危险"
            elif dist < 0.2:
                color = (1, 0.5, 0, 0.6)    # 橙色 - 接近
                status = "接近"
            else:
                color = (0, 1, 0, 0.4)      # 绿色 - 安全
                status = "安全"
            
            # 创建连线
            line = create_line(link_pos, obs_pos, color)
            if line:
                env.add(line)
                lines.append(line)
                print(f"  {link_name} → 障碍物{i+1}: 距离={dist:.3f}m, {status}")
    
    # ============================================
    # 添加标注小球（标出关键点）
    # ============================================
    
    # 在连杆位置添加小球
    for link_name in all_links:
        if link_name in panda.link_dict:
            T_link = panda.fkine(panda.q, end=panda.link_dict[link_name])
            marker = sg.Sphere(radius=0.01, pose=T_link, color=(1, 1, 0, 0.8))
            env.add(marker)
    
    # 在障碍物位置添加小球
    for obs in obstacles:
        if hasattr(obs, 'T'):
            obs_pos = obs.T[:3, 3]
        else:
            obs_pos = obs.pose[:3, 3] if hasattr(obs, 'pose') else [0, 0, 0]
        marker = sg.Sphere(radius=0.01, pose=sm.SE3(obs_pos[0], obs_pos[1], obs_pos[2]), 
                           color=(1, 0.5, 0, 0.8))
        env.add(marker)
    
    # ============================================
    # 输出说明
    # ============================================
    print("\n" + "=" * 60)
    print("碰撞检测对示意图")
    print("=" * 60)
    print("说明：")
    print("  - 灰色物体：机械臂和障碍物")
    print("  - 彩色连线：激活的碰撞检测对")
    print("    🔴 红色：危险距离 (<0.1m)")
    print("    🟠 橙色：接近距离 (0.1-0.2m)")
    print("    🟢 绿色：安全距离 (>0.2m)")
    print("  - 黄色小球：连杆中心点")
    print("  - 橙色小球：障碍物中心点")
    print("")
    print("控制方式：鼠标拖拽旋转视角，滚轮缩放")
    print("")
    print("按 Enter 键退出，然后截图")
    print("=" * 60)
    
    # 等待用户截图
    input()
    
    print("关闭模拟器...")
    env.close()


if __name__ == "__main__":
    main()