#!/usr/bin/env python
"""
障碍物胶囊体可视化 - 原始障碍物灰色实色，胶囊体高透明包裹
"""

import swift
import spatialgeometry as sg
import spatialmath as sm
import numpy as np

# ============================================
# 胶囊体创建函数（高透明实体）
# ============================================

def create_capsule_transparent(radius, length, pose, color=(0.6, 0.6, 0.6, 0.3)):
    """
    创建高透明胶囊体包围盒
    
    参数:
        radius: 胶囊体半径
        length: 胶囊体长度（圆柱部分）
        pose: SE3位姿
        color: 颜色 (R,G,B,A) - A为透明度
    """
    parts = []
    
    # 1. 圆柱体部分（高透明）
    cylinder = sg.Cylinder(
        radius=radius,
        length=length,
        pose=pose,
        color=color
    )
    parts.append(cylinder)
    
    # 2. 上端半球（高透明）
    top_pose = pose * sm.SE3(0, 0, length/2)
    top_sphere = sg.Sphere(
        radius=radius,
        pose=top_pose,
        color=color
    )
    parts.append(top_sphere)
    
    # 3. 下端半球（高透明）
    bottom_pose = pose * sm.SE3(0, 0, -length/2)
    bottom_sphere = sg.Sphere(
        radius=radius,
        pose=bottom_pose,
        color=color
    )
    parts.append(bottom_sphere)
    
    return parts


def add_sphere_with_capsule(env, radius, center, capsule_alpha=0.25):
    """
    添加灰色球体及高透明胶囊体包围盒
    """
    pose = sm.SE3(center[0], center[1], center[2])
    
    # 原始球体（灰色实色）
    sphere = sg.Sphere(radius=radius, pose=pose, color=(0.5, 0.5, 0.5))
    env.add(sphere)
    
    # 胶囊体包围盒（高透明，长度L=0退化为球体）
    capsule_color = (0.7, 0.7, 0.7, capsule_alpha)
    capsule_parts = create_capsule_transparent(radius+0.01, 0, pose, capsule_color)
    for part in capsule_parts:
        env.add(part)
    
    return sphere, capsule_parts


def add_cylinder_with_capsule(env, radius, length, center, orientation=None, capsule_alpha=0.25):
    """
    添加灰色圆柱体及高透明胶囊体包围盒
    """
    pose = sm.SE3(center[0], center[1], center[2])
    if orientation is not None:
        pose = pose * orientation
    
    # 原始圆柱体（灰色实色）
    cylinder = sg.Cylinder(radius=radius, length=length, pose=pose, color=(0.5, 0.5, 0.5))
    env.add(cylinder)
    
    # 胶囊体包围盒（高透明，半径相同，长度相同）
    capsule_color = (0.7, 0.7, 0.7, capsule_alpha)
    capsule_parts = create_capsule_transparent(radius, length, pose, capsule_color)
    for part in capsule_parts:
        env.add(part)
    
    return cylinder, capsule_parts


def add_cuboid_with_capsule(env, size, center, capsule_alpha=0.25):
    """
    添加灰色立方体及高透明胶囊体包围盒
    """
    pose = sm.SE3(center[0], center[1], center[2])
    
    # 原始立方体（灰色实色）
    cuboid = sg.Cuboid(size, pose=pose, color=(0.5, 0.5, 0.5))
    env.add(cuboid)
    
    # 计算包围球半径（对角线的一半）
    radius = np.linalg.norm(size) / 2
    
    # 胶囊体包围盒（高透明，退化为球体）
    capsule_color = (0.7, 0.7, 0.7, capsule_alpha)
    capsule_parts = create_capsule_transparent(radius, 0, pose, capsule_color)
    for part in capsule_parts:
        env.add(part)
    
    return cuboid, capsule_parts


# ============================================
# 主程序
# ============================================

def main():
    # 启动Swift模拟器
    print("启动Swift模拟器...")
    env = swift.Swift()
    env.launch()
    
    # 添加坐标轴参考（半透明）
    axes = sg.Axes(length=0.3, color=(0.5, 0.5, 0.5, 0.5))
    env.add(axes)
    
    # 添加地面参考平面（半透明）
    try:
        grid = sg.Cylinder(radius=1.2, length=0.02, pose=sm.SE3(0, 0, -0.25), 
                           color=(0.5, 0.5, 0.5, 0.2))
        env.add(grid)
    except:
        pass
    
    # ============================================
    # 示例1：球体 → 高透明胶囊体
    # ============================================
    sphere_center = [-0.3, 0, 0.2]
    sphere_radius = 0.07
    
    add_sphere_with_capsule(env, sphere_radius, sphere_center, 0.25)
    
    # ============================================
    # 示例2：圆柱体 → 高透明胶囊体
    # ============================================
    cylinder_center = [0, 0, 0.2]
    cylinder_radius = 0.05
    cylinder_length = 0.18
    
    add_cylinder_with_capsule(env, cylinder_radius, cylinder_length, cylinder_center, 
                              None, 0.25)
    
    # ============================================
    # 示例3：立方体 → 高透明胶囊体（包围球）
    # ============================================
    cuboid_center = [0.3, 0, 0.2]
    cuboid_size = [0.12, 0.12, 0.12]
    
    add_cuboid_with_capsule(env, cuboid_size, cuboid_center, 0.25)
    
    # ============================================
    # 添加文字标注
    # ============================================
    labels = [
        (-0.8, 0.35, 0.45, "球体 + 胶囊体包围盒"),
        (0, 0.35, 0.45, "圆柱体 + 胶囊体包围盒"),
        (0.8, 0.35, 0.45, "立方体 + 胶囊体包围盒"),
    ]
    
    for x, y, z, text in labels:
        marker = sg.Sphere(radius=0.015, pose=sm.SE3(x, y, z), color=(0.8, 0.8, 0.8, 0.9))
        env.add(marker)
    
    # ============================================
    # 输出说明
    # ============================================
    print("\n" + "=" * 60)
    print("障碍物胶囊体包围盒可视化")
    print("=" * 60)
    print("说明：")
    print("  - ⚪ 灰色实色物体：原始障碍物（球体/圆柱体/立方体）")
    print("  - ◻️ 半透明灰色外壳：转换后的胶囊体包围盒")
    print("")
    print("转换规则：")
    print("  • 球体 → 胶囊体 (R=半径, L=0)")
    print("  • 圆柱体 → 胶囊体 (R=半径, L=高度)")
    print("  • 立方体 → 胶囊体 (R=包围球半径, L=0)")
    print("")
    print("控制方式：鼠标拖拽旋转，右键平移，滚轮缩放")
    print("")
    print("按 Enter 键退出")
    print("=" * 60)
    
    # 保持窗口打开
    input()
    
    print("关闭模拟器...")
    env.close()


if __name__ == "__main__":
    main()