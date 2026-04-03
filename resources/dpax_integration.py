import numpy as np
import jax
import jax.numpy as jnp
from typing import Optional, Tuple, List
import warnings

# 导入dpax
try:
    from dpax.mrp import proximityMRP
    DPAX_AVAILABLE = True
except ImportError:
    DPAX_AVAILABLE = False


class DPAXCollisionConstraintGenerator:
    """
    使用dpax生成碰撞约束的完整类
    完全替代neo中的link_collision_damper函数
    """
    
    def __init__(self, planner):
        self.planner = planner
        self.cache = {}
    
    def compute_constraints(
        self,
        shape,
        q: np.ndarray,
        di: float = 0.3,
        ds: float = 0.05,
        xi: float = 1.0,
        end=None,
        start=None,
        collision_list=None
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        
        if not DPAX_AVAILABLE:
            # 回退到原方法
            return self.planner.link_collision_damper(
                shape, q, di, ds, xi, end, start, collision_list
            )
        
        # 获取要检查的连杆
        end, start, _ = self.planner._get_limit_links(start=start, end=end)
        links, n, _ = self.planner.get_path(start=start, end=end)
        
        q = np.array(q)
        Ain_list = []
        bin_list = []
        
        # 遍历所有连杆
        for link in links:
            if not link.isjoint:
                continue
            
            # 获取该连杆的碰撞形状
            link_constraints = self._compute_link_constraints(
                link, shape, q, di, ds, xi, collision_list
            )
            
            if link_constraints is not None:
                Ain_list.extend(link_constraints[0])
                bin_list.extend(link_constraints[1])
        
        # 合并结果
        if not Ain_list:
            return None, None
        
        # 合并所有约束
        try:
            final_Ain = np.vstack(Ain_list)
            final_bin = np.array(bin_list)
        except Exception:
            return None, None
        
        return final_Ain, final_bin
    
    def _compute_link_constraints(self, link, shape, q, di, ds, xi, collision_list):
        """计算单个连杆的所有约束"""
        try:
            # 获取连杆的碰撞形状
            if collision_list is None:
                link_col = link.collision[0] if hasattr(link, 'collision') and link.collision else None
            else:
                link_col = collision_list.get(link.name, None)
            
            if link_col is None:
                return None
            
            # 计算单个约束
            constraint = self._compute_single_constraint(
                link, link_col, shape, q, di, ds, xi
            )
            
            if constraint is None:
                return None
            
            # 包装为列表以与其他代码兼容
            return [constraint[0]], [constraint[1]]
            
        except Exception:
            return None
    
    def _get_full_jacobian(self, link, q):
        """
        获取完整的 (6, n_joints) 雅可比矩阵
        正确处理雅可比矩阵的填充
        """
        n_joints = len(q)
        
        try:
            # 获取原始雅可比
            J_raw = self.planner.jacob0(q, end=link)
            
            # 创建完整雅可比 (6, n_joints)
            J_full = np.zeros((6, n_joints))
            
            # 计算填充位置
            if J_raw.shape[1] < n_joints:
                # 填充前面的零列
                start_col = n_joints - J_raw.shape[1]
                J_full[:, start_col:] = J_raw
            else:
                # 截取前n_joints列
                J_full = J_raw[:, :n_joints]
            
            return J_full
            
        except Exception:
            # 备选：使用jacobe
            try:
                Je_raw = self.planner.jacobe(q, end=link)
                
                J_full = np.zeros((6, n_joints))
                
                if Je_raw.shape[1] < n_joints:
                    start_col = n_joints - Je_raw.shape[1]
                    J_full[:, start_col:] = Je_raw
                else:
                    J_full = Je_raw[:, :n_joints]
                    
                return J_full
                
            except Exception:
                # 最后手段：使用数值差分
                return self._numerical_jacobian(link, q)
    
    def _numerical_jacobian(self, link, q):
        """数值差分计算雅可比矩阵"""
        n_joints = len(q)
        epsilon = 1e-6
        
        # 计算当前位置
        T_current = self.planner.fkine(q, end=link)
        pos_current = T_current.t
        
        J = np.zeros((6, n_joints))
        
        for j in range(n_joints):
            q_perturbed = q.copy()
            q_perturbed[j] += epsilon
            
            T_perturbed = self.planner.fkine(q_perturbed, end=link)
            pos_perturbed = T_perturbed.t
            
            # 位置雅可比（线速度）
            J[:3, j] = (pos_perturbed - pos_current) / epsilon
            
            # 姿态雅可比（角速度）- 简化版本
            try:
                rpy_current = T_current.rpy()
                rpy_perturbed = T_perturbed.rpy()
                J[3:, j] = (rpy_perturbed - rpy_current) / epsilon
            except:
                J[3:, j] = 0
        
        return J
    
    def _compute_single_constraint(
        self, link, link_col, shape, q, di, ds, xi
    ) -> Optional[Tuple[np.ndarray, float]]:
        try:
            # 转换为胶囊体表示
            link_capsule = self._convert_to_capsule(link, link_col, q)
            obstacle_capsule = self._convert_to_capsule(None, shape, None)
            
            R1, L1, r1, p1 = link_capsule
            R2, L2, r2, p2 = obstacle_capsule
            
            # 计算距离
            vec = r1 - r2
            distance_centers = np.linalg.norm(vec)
            d = distance_centers - (R1 + R2)
            
            # 检查是否在影响范围内
            if d > di or d <= 0:
                return None
            
            # 计算梯度
            if distance_centers < 1e-12:
                g_r1 = np.array([1, 0, 0])
            else:
                g_r1 = vec / distance_centers  # 单位方向向量
            
            #获取雅可比矩阵
            J_full = self._get_full_jacobian(link, q)
            if J_full is None:
                return None
                
            #提取位置雅可比（前3行）
            J_pos = J_full[:3, :]
            
            # 如果位置雅可比接近零，添加扰动避免全零
            if np.linalg.norm(J_pos) < 1e-6:
                J_pos = J_pos + 1e-6 * np.random.randn(*J_pos.shape)
            
            # 计算约束矩阵 A
            g_r1_row = g_r1.reshape(1, -1)  # (1, 3)
            
            # 计算 l_Ain = g_r1 · J_pos
            try:
                l_Ain = g_r1_row @ J_pos
                
                # 检查约束矩阵是否全零
                if np.linalg.norm(l_Ain) < 1e-6:
                    l_Ain = l_Ain + 1e-6 * np.random.randn(*l_Ain.shape)
                    
            except Exception:
                return None
            
            # 计算 b 项
            if di - ds > 1e-6:
                l_bin = xi * (d - ds) / (di - ds)
            else:
                l_bin = 0.1
            
            return l_Ain, float(l_bin)
            
        except Exception:
            return None
    def _convert_to_capsule(self, link, shape, q):
        """
        将形状转换为胶囊体参数 (R, L, r, p)
        支持多种形状类型
        """
        R = 0.05  # 默认半径
        L = 0.0   # 默认长度
        r = np.zeros(3)
        p = np.zeros(3)
        
        # 获取形状类型
        shape_type = shape.__class__.__name__
        
        # 处理不同形状
            #球体
        if shape_type == 'Sphere':
            R = float(shape.radius)
            L = 0.0
            
        elif shape_type == 'Cuboid':
            # 立方体：使用包围球半径（安全裕度）
            size = np.array(shape.size)
            R = np.linalg.norm(size) / 2  # 对角线的一半
            L = 0  # 作为球体处理（简化）
            # 可选：更精确的表示
            # R = max(size) / 2  # 使用最大边长的一半
            
        elif shape_type == 'Cylinder':
            R = float(shape.radius)
            L = float(shape.length)  # 注意：Cylinder使用length参数
            # 增加安全裕度
            R *= 1.1
            
        elif shape_type == 'Capsule':
            R = float(shape.radius)
            L = float(shape.length)
            
        elif shape_type == 'Box':  # 兼容旧版本
            if hasattr(shape, 'size'):
                size = np.array(shape.size)
                R = np.linalg.norm(size) / 2
                L = 0
        
        # 获取位置和姿态（保持原有代码）
        if link is not None and q is not None:
            try:
                T = self.planner.fkine(q, end=link).A
                
                if hasattr(shape, 'T') and shape.T is not None:
                    T = T @ shape.T
                
                r = T[:3, 3]
                R_mat = T[:3, :3]
                p = self._rotation_matrix_to_mrp(R_mat)
            except Exception:
                pass
        else:
            # 障碍物位置
            try:
                if hasattr(shape, 'T'):
                    T_mat = np.array(shape.T)
                    if T_mat.shape == (4, 4):
                        r = T_mat[:3, 3]
                        R_mat = T_mat[:3, :3]
                        p = self._rotation_matrix_to_mrp(R_mat)
                elif hasattr(shape, 'pose'):
                    pose = shape.pose
                    if isinstance(pose, np.ndarray) and pose.shape == (4, 4):
                        r = pose[:3, 3]
                        R_mat = pose[:3, :3]
                        p = self._rotation_matrix_to_mrp(R_mat)
                    elif hasattr(pose, 'A'):
                        T_mat = pose.A
                        r = T_mat[:3, 3]
                        R_mat = T_mat[:3, :3]
                        p = self._rotation_matrix_to_mrp(R_mat)
            except Exception:
                pass
        
        # 确保有最小半径
        R = max(R, 1e-6)
        L = max(L, 0.0)
        
        return (R, L, r, p)
    '''
    def _convert_to_capsule(self, link, shape, q):
        """
        将形状转换为胶囊体参数 (R, L, r, p)
        R: 半径, L: 长度, r: 位置, p: MRP姿态
        """
        # 默认参数
        R = 0.05  # 默认半径
        L = 0.0   # 默认长度
        r = np.zeros(3)
        p = np.zeros(3)
        
        # 提取形状参数
        if hasattr(shape, 'radius'):
            R = float(shape.radius)
        
        # 对于球形障碍物，长度L=0
        if hasattr(shape, '__class__') and shape.__class__.__name__ == 'Sphere':
            L = 0.0
        
        # 获取位置和姿态
        if link is not None and q is not None:
            # 计算连杆位姿
            try:
                T = self.planner.fkine(q, end=link).A
                
                # 考虑形状的相对变换
                if hasattr(shape, 'T') and shape.T is not None:
                    T = T @ shape.T
                
                r = T[:3, 3]
                R_mat = T[:3, :3]
                p = self._rotation_matrix_to_mrp(R_mat)
                
            except Exception:
                pass
                
        else:
            # 障碍物
            try:
                # 优先使用T属性
                if hasattr(shape, 'T'):
                    T_mat = np.array(shape.T)
                    
                    if T_mat.shape == (4, 4):
                        r = T_mat[:3, 3]
                        R_mat = T_mat[:3, :3]
                        p = self._rotation_matrix_to_mrp(R_mat)
                        
                # 备选：尝试pose属性
                elif hasattr(shape, 'pose'):
                    pose = shape.pose
                    
                    if isinstance(pose, np.ndarray) and pose.shape == (4, 4):
                        r = pose[:3, 3]
                        R_mat = pose[:3, :3]
                        p = self._rotation_matrix_to_mrp(R_mat)
                    elif hasattr(pose, 'A'):  # SE3对象
                        T_mat = pose.A
                        r = T_mat[:3, 3]
                        R_mat = T_mat[:3, :3]
                        p = self._rotation_matrix_to_mrp(R_mat)
                        
            except Exception:
                pass
        
        R = max(R, 1e-6)
        L = max(L, 0.0)
        
        return (R, L, r, p)
        '''
    
    def _rotation_matrix_to_mrp(self, R: np.ndarray) -> np.ndarray:
        """
        旋转矩阵转MRP (Modified Rodrigues Parameters)
        """
        # 计算四元数
        q_w = 0.5 * np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2]))
        
        if q_w < 1e-8:
            # 处理奇异情况
            return np.zeros(3)
        
        q_x = (R[2, 1] - R[1, 2]) / (4 * q_w)
        q_y = (R[0, 2] - R[2, 0]) / (4 * q_w)
        q_z = (R[1, 0] - R[0, 1]) / (4 * q_w)
        
        # 四元数转MRP
        p = np.array([q_x, q_y, q_z]) / (1 + q_w)
        
        return p
    
    def _compute_B_matrix(self, p: np.ndarray) -> np.ndarray:
        """
        计算MRP运动学微分方程中的B矩阵
        """
        p = np.array(p)
        p_squared = np.dot(p, p)
        
        I = np.eye(3)
        
        # 2[p×] 斜对称矩阵
        p_cross = np.array([
            [0, -p[2], p[1]],
            [p[2], 0, -p[0]],
            [-p[1], p[0], 0]
        ])
        
        #外积
        p_outer = 2 * np.outer(p, p)
        
        # B(p) = (1 - p²)I + 2[p×] + 2ppᵀ
        B = (1 - p_squared) * I + 2 * p_cross + p_outer
        
        return B
    
    def _compute_proximity_and_gradient(
        self, R1, L1, r1, p1, R2, L2, r2, p2
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        使用dpax计算距离和完整梯度
        """
        try:
            # 转换为jax数组
            R1_j, L1_j, r1_j, p1_j = map(jnp.array, [R1, L1, r1, p1])
            R2_j, L2_j, r2_j, p2_j = map(jnp.array, [R2, L2, r2, p2])
            
            # 定义距离计算函数
            def compute_distance(r1, p1, r2, p2):
                phi = proximityMRP(R1_j, L1_j, r1, p1, R2_j, L2_j, r2, p2)
                d_squared = phi + (R1 + R2) ** 2
                return jnp.sqrt(jnp.maximum(d_squared, 1e-12))
            
            # 计算距离值
            d_val = compute_distance(r1_j, p1_j, r2_j, p2_j)
            d = float(d_val)
            
            # 使用JAX自动微分计算完整梯度
            grad_func = jax.grad(compute_distance, argnums=(0, 1, 2, 3))
            gradients = grad_func(r1_j, p1_j, r2_j, p2_j)
            
            # 提取梯度
            g_r1 = np.array(gradients[0])
            g_p1 = np.array(gradients[1])
            g_r2 = np.array(gradients[2])
            g_p2 = np.array(gradients[3])
            
            return d, g_r1, g_p1, g_r2, g_p2
            
        except Exception:
            warnings.warn("dpax gradient computation failed, using fallback")
            return self._fallback_distance_gradient(R1, L1, r1, p1, R2, L2, r2, p2)
    
    def _fallback_distance_gradient(
        self, R1, L1, r1, p1, R2, L2, r2, p2
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        回退方法：当dpax不可用时使用简化计算
        """
        # 简化的距离计算
        if L1 > 0:
            axis1 = np.array([0, 0, 1])
            end1_1 = r1 + 0.5 * L1 * axis1
            end1_2 = r1 - 0.5 * L1 * axis1
        else:
            end1_1 = r1
            end1_2 = r1
            
        if L2 > 0:
            axis2 = np.array([0, 0, 1])
            end2_1 = r2 + 0.5 * L2 * axis2
            end2_2 = r2 - 0.5 * L2 * axis2
        else:
            end2_1 = r2
            end2_2 = r2
        
        # 计算最近点
        distances = []
        points = []
        
        for e1 in [end1_1, end1_2]:
            for e2 in [end2_1, end2_2]:
                dist = np.linalg.norm(e1 - e2) - (R1 + R2)
                distances.append(dist)
                points.append((e1, e2))
        
        # 找到最小距离
        min_idx = np.argmin(distances)
        d = max(distances[min_idx], 1e-6)
        
        # 计算梯度
        e1_min, e2_min = points[min_idx]
        vec = e1_min - e2_min
        norm = max(np.linalg.norm(vec), 1e-12)
        direction = vec / norm
        
        # 位置梯度
        g_r1 = direction
        g_r2 = -direction
        
        # 姿态梯度（简化，设为0）
        g_p1 = np.zeros_like(p1)
        g_p2 = np.zeros_like(p2)
        
        return d, g_r1, g_p1, g_r2, g_p2
    
    def _get_obstacle_velocity(self, shape) -> np.ndarray:
        """获取障碍物速度"""
        if hasattr(shape, 'velocity'):
            v = np.array(shape.velocity)
            if v.shape[0] >= 6:
                return v[:6]
            elif v.shape[0] == 3:
                return np.concatenate([v, np.zeros(3)])
        
        return np.zeros(6)


# 与neo兼容的接口函数 

def link_collision_damper_dpax(
    planner,
    shape,
    q: np.ndarray,
    di: float = 0.3,
    ds: float = 0.05,
    xi: float = 1.0,
    end=None,
    start=None,
    collision_list=None
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    直接替换原link_collision_damper的函数
    """
    # 创建约束生成器
    generator = DPAXCollisionConstraintGenerator(planner)
    
    # 计算约束
    Ain, bin = generator.compute_constraints(
        shape, q, di, ds, xi, end, start, collision_list
    )
    
    # 如果无约束，直接返回
    if Ain is None or bin is None:
        return None, None
    
    # 确保bin是1D数组
    if hasattr(bin, 'ndim') and bin.ndim == 2:
        bin = bin.flatten()
    
    # 扩展维度：dpax返回的是 (m, 7)，需要扩展为 (m, 13)
    n_joints = len(q)
    expected_cols = n_joints + 6
    
    # 如果Ain列数小于期望值，添加零列
    if Ain.shape[1] < expected_cols:
        padding_cols = expected_cols - Ain.shape[1]
        padding = np.zeros((Ain.shape[0], padding_cols))
        Ain = np.hstack([Ain, padding])
    
    # 如果Ain列数大于期望值，截断
    elif Ain.shape[1] > expected_cols:
        Ain = Ain[:, :expected_cols]
    
    return Ain, bin