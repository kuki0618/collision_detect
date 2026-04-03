#!/usr/bin/env python
"""
获取Panda机械臂所有连杆的碰撞形状信息
"""

import roboticstoolbox as rtb
import spatialgeometry as sg
import numpy as np

def get_all_link_info():
    """获取所有连杆的碰撞形状信息"""
    
    # 创建Panda机械臂
    panda = rtb.models.Panda()
    
    print("=" * 80)
    print("Panda机械臂所有连杆信息")
    print("=" * 80)
    
    # 遍历所有连杆
    for link_name in panda.link_dict.keys():
        link = panda.link_dict[link_name]
        
        print(f"\n{'='*60}")
        print(f"连杆名称: {link_name}")
        print(f"{'='*60}")
        print(f"  类型: {type(link)}")
        
        # 获取连杆的几何信息
        if hasattr(link, 'a'):
            print(f"  DH参数 a: {link.a}")
        if hasattr(link, 'd'):
            print(f"  DH参数 d: {link.d}")
        if hasattr(link, 'alpha'):
            print(f"  DH参数 alpha: {link.alpha}")
        
        # 获取碰撞形状
        if hasattr(link, 'collision') and link.collision:
            print(f"  碰撞形状数量: {len(link.collision)}")
            for i, col in enumerate(link.collision):
                print(f"\n  碰撞形状 {i+1}:")
                print(f"    类型: {col.stype}")
                if hasattr(col, 'radius'):
                    print(f"    半径: {col.radius}")
                if hasattr(col, 'length'):
                    print(f"    长度: {col.length}")
                if hasattr(col, 'size'):
                    print(f"    尺寸: {col.size}")
                if hasattr(col, 'T'):
                    print(f"    局部位姿: {col.T[:3, 3] if hasattr(col.T, 'shape') else col.T}")
        else:
            print("  无碰撞形状")
        
        # 获取可视化形状
        if hasattr(link, 'graphics') and link.graphics:
            print(f"  可视化形状数量: {len(link.graphics)}")
        else:
            print("  无可视化形状")

def export_collision_data():
    """导出所有碰撞形状数据为Python字典格式"""
    
    panda = rtb.models.Panda()
    
    collision_data = {}
    
    for link_name in panda.link_dict.keys():
        link = panda.link_dict[link_name]
        
        if hasattr(link, 'collision') and link.collision:
            shapes = []
            for col in link.collision:
                shape_info = {"type": col.stype}
                
                if hasattr(col, 'radius'):
                    shape_info["radius"] = col.radius
                if hasattr(col, 'length'):
                    shape_info["length"] = col.length
                if hasattr(col, 'size'):
                    shape_info["size"] = col.size
                if hasattr(col, 'T'):
                    # 提取平移部分
                    if hasattr(col.T, 'shape'):
                        shape_info["pose"] = col.T[:3, 3].tolist()
                    else:
                        shape_info["pose"] = [0, 0, 0]
                
                shapes.append(shape_info)
            
            if shapes:
                collision_data[link_name] = shapes
    
    print("\n" + "=" * 80)
    print("导出的碰撞形状数据（可直接复制到代码中）")
    print("=" * 80)
    print("collision_data = {")
    for link_name, shapes in collision_data.items():
        print(f'    "{link_name}": [')
        for shape in shapes:
            print(f'        {{"type": "{shape["type"]}", ', end="")
            if "radius" in shape:
                print(f'"radius": {shape["radius"]}, ', end="")
            if "length" in shape:
                print(f'"length": {shape["length"]}, ', end="")
            if "pose" in shape:
                print(f'"pose": {shape["pose"]}', end="")
            print("},")
        print("    ],")
    print("}")
    
    return collision_data

if __name__ == "__main__":
    # 打印所有连杆信息
    get_all_link_info()
    
    # 导出碰撞数据
    collision_data = export_collision_data()
    
    print("\n" + "=" * 80)
    print("所有连杆名称列表")
    print("=" * 80)
    panda = rtb.models.Panda()
    print(list(panda.link_dict.keys()))