"""
dpax 增强的 BoundPlanner 包装器
保留作者的图搜索和路径规划，用 dpax 替换碰撞检测
"""

import copy
import numpy as np
from scipy.spatial.transform import Rotation as R
import networkx as nx

from bound_planner.BoundPlanner import BoundPlanner
from bound_planner.utils import normalize_set_size
from dpax_enhanced_convex_set_finder import DPAXEnhancedConvexSetFinder


class DPAXBoundPlannerWrapper:
    """
    dpax 增强的 BoundPlanner
    
    功能：
    1. 使用作者的 BoundPlanner 进行图搜索和路径规划
    2. 用 dpax 替换内部的碰撞检测
    3. 提供与 neo_revised.py 兼容的接口
    """
    
    def __init__(
        self,
        robot_model,
        dpax_generator,
        workspace_min=[-0.14, -1.0, 0.0],
        workspace_max=[1.0, 0.38, 1.0],
        e_p_max=0.5
    ):
        self.robot = robot_model
        self.dpax = dpax_generator
        self.workspace_min = workspace_min
        self.workspace_max = workspace_max
        
        # 创建 BoundPlanner 实例
        self.planner = BoundPlanner(
            obstacles=[],  # 稍后设置
            e_p_max=e_p_max,
            workspace_max=workspace_max,
            workspace_min=workspace_min
        )
        
        # 替换凸集生成器为 dpax 增强版本
        self._replace_convex_set_finder()
        
        # 存储当前路径
        self.current_path = None
        self.current_sets = None
        self.current_path_param = 0.0
        
        # 障碍物列表（dpax 格式）
        self.obstacles = []
        
    def _replace_convex_set_finder(self):
        """替换凸集生成器为 dpax 增强版本"""
        self.planner.set_finder = DPAXEnhancedConvexSetFinder(
            self.planner.obs_sets,
            self.planner.obs_points_sets,
            self.workspace_max,
            self.workspace_min,
            dpax_generator=self.dpax
        )
        
    def set_obstacles(self, obstacles):
        """
        设置障碍物
        
        Args:
            obstacles: 障碍物列表（sg.Sphere, sg.Cylinder 等）
        """
        self.obstacles = obstacles
        
        # 转换为 BoundPlanner 的 AABB 格式
        bound_obstacles = self._convert_obstacles_to_bound_format(obstacles)
        
        # 更新 BoundPlanner 的障碍物
        self.planner.add_obstacle_reps(bound_obstacles, reset=True, update=True)
        
    def _convert_obstacles_to_bound_format(self, obstacles):
        """
        将障碍物转换为 BoundPlanner 的 AABB 格式
        
        BoundPlanner 使用 [xmin, ymin, zmin, xmax, ymax, zmax]
        """
        bound_obstacles = []
        
        for obs in obstacles:
            # 获取障碍物位置
            if hasattr(obs, 'T'):
                center = obs.T[:3, 3]
            else:
                center = obs.pose[:3, 3] if hasattr(obs, 'pose') else [0, 0, 0]
            
            # 获取半径
            radius = obs.radius if hasattr(obs, 'radius') else 0.05
            
            # 添加安全裕度
            margin = 0.02
            
            # 创建 AABB
            bound_obs = [
                center[0] - radius - margin,
                center[1] - radius - margin,
                center[2] - radius - margin,
                center[0] + radius + margin,
                center[1] + radius + margin,
                center[2] + radius + margin
            ]
            bound_obstacles.append(bound_obs)
            
        return bound_obstacles
    
    def plan_path(self, start_pose, goal_pose, replanning=False, p_horizon=[]):
        """
        规划路径
        
        Args:
            start_pose: {'pos': (3,), 'rot': (3,3) 或四元数}
            goal_pose: 同上
            replanning: 是否重规划
            p_horizon: 重规划时的预测点
            
        Returns:
            p_via: 路径点列表
            sets_via: 凸集列表 [(A, b), ...]
            r_via: 姿态路径点
        """
        # 提取位置
        p0 = start_pose['pos']
        p1 = goal_pose['pos']
        
        # 提取姿态
        r0 = self._to_rotation_matrix(start_pose['rot'])
        r1 = self._to_rotation_matrix(goal_pose['rot'])
        
        try:
            # 调用 BoundPlanner 规划
            p_via_list, r_via, bp1_list, sets_via = self.planner.plan_convex_set_path(
                p0, p1, r0, r1,
                replanning=replanning,
                p_horizon=p_horizon
            )
            
            print(f"路径规划成功，共 {len(p_via_list)} 个路径点")
            return p_via_list, sets_via, r_via
            
        except Exception as e:
            print(f"路径规划失败: {e}")
            return None, None, None
    
    def _to_rotation_matrix(self, rot):
        """转换为旋转矩阵"""
        if isinstance(rot, np.ndarray) and rot.shape == (3, 3):
            return rot
        elif isinstance(rot, np.ndarray) and rot.shape == (4,):
            return R.from_quat(rot).as_matrix()
        elif hasattr(rot, 'as_matrix'):
            return rot.as_matrix()
        else:
            return np.eye(3)
    
    def get_convex_set_constraint(self, current_pos, path_param=None):
        """
        获取当前路径参数对应的凸集约束
        
        Returns:
            A: 凸集矩阵 (n, 3)
            b: 凸集边界 (n,)
            target_pos: 当前目标点
            next_idx: 下一个路径点索引
        """
        if self.current_path is None or len(self.current_path) == 0:
            return None, None, None, 0
        
        if path_param is None:
            path_param = self.current_path_param
        
        # 找到当前路径段
        current_idx = min(int(path_param), len(self.current_path) - 2)
        next_idx = current_idx + 1
        
        # 获取当前目标点
        target_pos = self.current_path[next_idx]
        
        # 获取当前凸集
        if current_idx < len(self.current_sets):
            A, b = self.current_sets[current_idx]
            return np.array(A), np.array(b), target_pos, next_idx
        
        return None, None, target_pos, next_idx
    
    def update_path_param(self, current_pos, dt=0.01):
        """更新路径参数"""
        if self.current_path is None:
            return
        
        # 找到路径上最近的点
        min_dist = float('inf')
        best_param = self.current_path_param
        
        for i, p in enumerate(self.current_path):
            dist = np.linalg.norm(current_pos - p)
            if dist < min_dist:
                min_dist = dist
                best_param = i
        
        # 向目标方向推进
        if best_param < len(self.current_path) - 1:
            self.current_path_param = best_param + 0.01
        else:
            self.current_path_param = best_param
        
        self.current_path_param = min(self.current_path_param, len(self.current_path) - 1)
    
    def is_path_complete(self):
        """检查是否到达终点"""
        if self.current_path is None:
            return False
        return self.current_path_param >= len(self.current_path) - 0.5
    
    def reset_path(self):
        """重置路径"""
        self.current_path = None
        self.current_sets = None
        self.current_path_param = 0.0