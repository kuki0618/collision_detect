#!/usr/bin/env python
"""
深度调试dpax约束计算
"""
import numpy as np
import dpax_integration
import swift
import roboticstoolbox as rtb
import spatialmath as sm
import spatialgeometry as sg

# 创建机器人
panda = rtb.models.Panda()
panda.q = panda.qr

# 创建障碍物
s0 = sg.Sphere(radius=0.05, pose=sm.SE3(0.52, 0.4, 0.3))
s1 = sg.Sphere(radius=0.05, pose=sm.SE3(0.1, 0.35, 0.65))

# 创建约束生成器
generator = dpax_integration.DPAXCollisionConstraintGenerator(panda)

# 测试1: 单个障碍物
print("测试1: 单个障碍物 s0")
Ain1, bin1 = generator.compute_constraints(
    s0,
    panda.q[:7],
    di=0.3,
    ds=0.05,
    xi=1.0,
    start=panda.link_dict["panda_link1"],
    end=panda.link_dict["panda_hand"]
)

# 测试2: 检查雅可比计算
print("\n\n" + "="*80)
print("测试2: 直接检查雅可比计算")
print("="*80)

# 选择一个具体的连杆
test_link = panda.link_dict["panda_link3"]
print(f"\n测试连杆: {test_link.name}")
print(f"连杆索引: {getattr(test_link, 'index', 'N/A')}")

# 直接计算雅可比
q = panda.q[:7]
Je = panda.jacobe(q, end=test_link)
print(f"完整雅可比形状: {Je.shape}")
print(f"位置雅可比 (前3行):")
print(Je[:3, :])
print(f"位置雅可比范数: {np.linalg.norm(Je[:3, :]):.6f}")

# 测试3: 检查连杆碰撞属性
print("\n\n" + "="*80)
print("测试3: 检查连杆碰撞属性")
print("="*80)

for i, link in enumerate(panda.links):
    if hasattr(link, 'collision'):
        print(f"\n连杆 {i}: {link.name}")
        print(f"  isjoint: {link.isjoint}")
        print(f"  collision属性: {link.collision}")
        if link.collision:
            for j, col in enumerate(link.collision):
                print(f"    碰撞形状 {j}: {type(col)}")
                if hasattr(col, 'shape'):
                    print(f"      形状: {col.shape}")
                if hasattr(col, 'T'):
                    print(f"      变换: {col.T}")

# 测试4: 使用原函数对比
print("\n\n" + "="*80)
print("测试4: 原函数输出对比")
print("="*80)

try:
    orig_Ain, orig_bin = panda.link_collision_damper(
        s0,
        panda.q[:7],
        0.3,
        0.05,
        1.0,
        start=panda.link_dict["panda_link1"],
        end=panda.link_dict["panda_hand"]
    )
    
    if orig_Ain is not None:
        print(f"原函数输出:")
        print(f"  Ain形状: {orig_Ain.shape}")
        print(f"  bin形状: {orig_bin.shape}")
        print(f"  Ain非零元素: {np.count_nonzero(np.abs(orig_Ain) > 1e-8)}")
        print(f"  Ain第一行: {orig_Ain[0] if orig_Ain.shape[0] > 0 else '无'}")
    else:
        print("原函数返回None")
except Exception as e:
    print(f"原函数调用出错: {e}")