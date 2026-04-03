#!/usr/bin/env python
"""
Panda机械臂精确碰撞形状可视化
基于实际碰撞检测数据
"""

import swift
import spatialgeometry as sg
import roboticstoolbox as rtb
import spatialmath as sm
import numpy as np

# ============================================
# 从打印输出中提取的完整碰撞数据
# ============================================

COLLISION_DATA = {
    "panda_link0": [
        {"type": "cylinder", "radius": 0.06, "length": 0.03, "pose": [-0.075, 0.0, 0.06]},
        {"type": "sphere", "radius": 0.06, "pose": [-0.06, 0.0, 0.06]},
        {"type": "sphere", "radius": 0.06, "pose": [-0.09, 0.0, 0.06]},
    ],
    "panda_link1": [
        {"type": "cylinder", "radius": 0.06, "length": 0.283, "pose": [0.0, 0.0, -0.1915]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, -0.333]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, -0.05]},
    ],
    "panda_link2": [
        {"type": "cylinder", "radius": 0.06, "length": 0.12, "pose": [0.0, 0.0, 0.0]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, -0.06]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, 0.06]},
    ],
    "panda_link3": [
        {"type": "cylinder", "radius": 0.06, "length": 0.15, "pose": [0.0, 0.0, -0.145]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, -0.22]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, -0.07]},
    ],
    "panda_link4": [
        {"type": "cylinder", "radius": 0.06, "length": 0.12, "pose": [0.0, 0.0, 0.0]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, 0.06]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, -0.06]},
    ],
    "panda_link5": [
        {"type": "cylinder", "radius": 0.06, "length": 0.1, "pose": [0.0, 0.0, -0.26]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, -0.31]},
        {"type": "sphere", "radius": 0.06, "pose": [0.0, 0.0, -0.21]},
        {"type": "cylinder", "radius": 0.025, "length": 0.14, "pose": [0.0, 0.08, -0.13]},
        {"type": "sphere", "radius": 0.025, "pose": [0.0, 0.08, -0.06]},
        {"type": "sphere", "radius": 0.025, "pose": [0.0, 0.08, -0.2]},
    ],
    "panda_link6": [
        {"type": "cylinder", "radius": 0.05, "length": 0.08, "pose": [0.0, 0.0, -0.03]},
        {"type": "sphere", "radius": 0.05, "pose": [0.0, 0.0, 0.01]},
        {"type": "sphere", "radius": 0.05, "pose": [0.0, 0.0, -0.07]},
    ],
    "panda_link7": [
        {"type": "cylinder", "radius": 0.04, "length": 0.14, "pose": [0.0, 0.0, 0.01]},
        {"type": "sphere", "radius": 0.025, "pose": [0.0, 0.0, 0.08]},
        {"type": "sphere", "radius": 0.04, "pose": [0.0, 0.0, -0.06]},
    ],
    "panda_link8": [
        {"type": "cylinder", "radius": 0.03, "length": 0.01, "pose": [0.0424, 0.0424, -0.025]},
        {"type": "sphere", "radius": 0.03, "pose": [0.0424, 0.0424, -0.02]},
        {"type": "sphere", "radius": 0.03, "pose": [0.0424, 0.0424, -0.03]},
    ],
    "panda_hand": [
        {"type": "cylinder", "radius": 0.04, "length": 0.1, "pose": [0.0, 0.0, 0.04]},
        {"type": "sphere", "radius": 0.04, "pose": [0.0, -0.05, 0.04]},
        {"type": "sphere", "radius": 0.04, "pose": [0.0, 0.05, 0.04]},
        {"type": "cylinder", "radius": 0.02, "length": 0.1, "pose": [0.0, 0.0, 0.1]},
        {"type": "sphere", "radius": 0.02, "pose": [0.0, -0.05, 0.1]},
        {"type": "sphere", "radius": 0.02, "pose": [0.0, 0.05, 0.1]},
    ],
}

# 每个连杆的颜色（半透明）
LINK_COLORS = {
    "panda_link0": (0.5, 0.5, 0.5, 0.4),   # 灰色
    "panda_link1": (1, 0.2, 0.2, 0.4),     # 红色
    "panda_link2": (1, 0.5, 0, 0.4),       # 橙色
    "panda_link3": (1, 1, 0, 0.4),         # 黄色
    "panda_link4": (0.2, 0.8, 0.2, 0.4),   # 绿色
    "panda_link5": (0, 1, 1, 0.4),         # 青色
    "panda_link6": (0.2, 0.4, 1, 0.4),     # 蓝色
    "panda_link7": (0.6, 0.2, 0.8, 0.4),   # 紫色
    "panda_link8": (0.8, 0.4, 0.2, 0.4),   # 橙色
    "panda_hand": (1, 0.6, 0.8, 0.4),      # 粉色
}


class PandaCollisionVisualizer:
    """Panda机械臂精确碰撞形状可视化"""
    
    def __init__(self, env, panda):
        self.env = env
        self.panda = panda
        self.visual_shapes = {}
        self.collision_data = COLLISION_DATA
    
    def create_shape(self, shape_info, link_pose, color):
        """创建单个碰撞形状"""
        shape_type = shape_info["type"]
        radius = shape_info.get("radius", 0.05)
        length = shape_info.get("length", 0.1)
        pose_local = shape_info["pose"]
        
        # 计算全局位姿
        T_local = sm.SE3(pose_local[0], pose_local[1], pose_local[2])
        T_global = link_pose * T_local
        
        if shape_type == "cylinder":
            return sg.Cylinder(
                radius=radius,
                length=length,
                pose=T_global,
                color=color
            )
        elif shape_type == "sphere":
            return sg.Sphere(
                radius=radius,
                pose=T_global,
                color=color
            )
        return None
    
    def create_all(self):
        """创建所有碰撞形状"""
        total = 0
        
        for link_name, shapes in self.collision_data.items():
            if link_name not in self.panda.link_dict:
                print(f"⚠️ 跳过 {link_name}（不在机械臂中）")
                continue
            
            # 获取连杆当前位姿
            T_link = self.panda.fkine(self.panda.q, end=self.panda.link_dict[link_name])
            color = LINK_COLORS.get(link_name, (0, 0, 1, 0.4))
            
            self.visual_shapes[link_name] = []
            for shape_info in shapes:
                shape_obj = self.create_shape(shape_info, T_link, color)
                if shape_obj:
                    self.env.add(shape_obj)
                    self.visual_shapes[link_name].append(shape_obj)
                    total += 1
        
        print(f"\n✓ 已创建 {total} 个碰撞形状")
        print(f"  - 覆盖 {len(self.visual_shapes)} 个连杆")
    
    def update_all(self):
        """更新所有形状位姿"""
        for link_name, shapes in self.visual_shapes.items():
            if link_name in self.panda.link_dict:
                T_link = self.panda.fkine(self.panda.q, end=self.panda.link_dict[link_name])
                link_shapes = self.collision_data.get(link_name, [])
                
                for i, shape_info in enumerate(link_shapes):
                    if i < len(shapes):
                        pose_local = shape_info["pose"]
                        T_local = sm.SE3(pose_local[0], pose_local[1], pose_local[2])
                        shapes[i].T = T_link * T_local


def main():
    # 启动Swift
    print("启动Swift模拟器...")
    env = swift.Swift()
    env.launch()
    
    # 创建机械臂
    print("创建Panda机械臂...")
    panda = rtb.models.Panda()
    panda.q = panda.qr  # 初始姿态
    
    # 可选：设置不同姿势
    # panda.q = np.array([0, -0.5, 0, -1.2, 0, 1.5, 0.8])
    
    # 添加机械臂
    env.add(panda)
    '''
    # 创建可视化
    print("创建碰撞形状可视化...")
    viz = PandaCollisionVisualizer(env, panda)
    viz.create_all()
    
    print("\n" + "=" * 60)
    print("Panda机械臂精确碰撞形状可视化")
    print("=" * 60)
    print("说明：")
    print("  - 灰色：机械臂本体")
    print("  - 彩色半透明：每个连杆的真实碰撞形状")
    print("")
    print("连杆颜色对应：")
    print("  🔴 红色: link1 | 🟠 橙色: link2 | 🟡 黄色: link3")
    print("  🟢 绿色: link4 | 🔵 青色: link5 | 🔵 蓝色: link6")
    print("  🟣 紫色: link7 | 🟠 橙色: link8 | 🩷 粉色: hand")
    print("")
    print("控制方式：鼠标拖拽旋转，右键平移，滚轮缩放")
    print("按 Enter 退出")
    print("=" * 60)
    '''
    # 保持窗口
    input()
    
    env.close()
    print("关闭模拟器")
   


if __name__ == "__main__":
    main()