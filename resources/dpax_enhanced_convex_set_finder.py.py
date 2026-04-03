import numpy as np
class DPAXConvexSetFinder:
    """
    用 dpax 增强的凸集生成器
    借鉴 BoundPlanner 的算法框架，用 dpax 替换碰撞检测
    """
    
    def __init__(self, dpax_generator, workspace_min, workspace_max):
        self.dpax = dpax_generator
        self.workspace_min = workspace_min
        self.workspace_max = workspace_max
        self.max_iter = 5
        
    def find_set_around_point(self, p_seed, obstacles):
        """
        使用 dpax 在点周围生成安全凸集
        """
        # 初始化：用包围盒作为初始凸集
        a_set, b_set = self._init_bounding_box(p_seed)
        
        # 初始化椭球（小半径）
        q_ellipse = 0.01 * np.eye(3)
        q_inv = np.linalg.inv(q_ellipse)
        
        for _ in range(self.max_iter):
            # 1. 用 dpax 找到所有障碍物的投影点
            obs_points = self._compute_projection_points(
                obstacles, p_seed, q_inv
            )
            
            # 2. 找到最近的障碍物
            closest_point, min_dist = self._find_closest_obstacle(
                obs_points, obstacles, q_ellipse, p_seed
            )
            
            if min_dist > 0.1:  # 已经足够安全
                break
            
            # 3. 用 dpax 构造半空间约束
            a_new, b_new = self._create_halfspace_with_dpax(
                closest_point, p_seed, q_ellipse
            )
            a_set.append(a_new)
            b_set.append(b_new)
            
            # 4. 计算最大体积内切椭球（简化版）
            q_inv, p_seed = self._compute_max_volume_ellipsoid(
                np.array(a_set), np.array(b_set)
            )
            q_ellipse = np.linalg.inv(q_inv)
        
        return np.array(a_set), np.array(b_set), q_ellipse, p_seed
    
    def _compute_projection_points(self, obstacles, p_seed, q_inv):
        """
        用 dpax 计算椭球上的投影点
        """
        projection_points = []
        
        for obs in obstacles:
            # 用梯度下降找到椭球上离障碍物最近的点
            closest = self._find_closest_on_ellipsoid(obs, p_seed, q_inv)
            projection_points.append(closest)
        
        return np.array(projection_points)
    
    def _find_closest_on_ellipsoid(self, obstacle, center, q_inv):
        """
        用 dpax 的梯度找到椭球上离障碍物最近的点
        """
        # 在椭球表面采样初始点
        point = self._sample_ellipsoid(center, q_inv)
        
        # 梯度下降
        for _ in range(50):
            # 计算到障碍物的距离和梯度（使用 dpax）
            dist, grad = self._dpax_distance_gradient(point, obstacle)
            
            # 梯度方向指向远离障碍物
            point = point - 0.01 * grad
            
            # 投影回椭球表面
            point = self._project_to_ellipsoid(point, center, q_inv)
        
        return point
    
    def _dpax_distance_gradient(self, point, obstacle):
        """
        调用 dpax 计算距离和梯度
        """
        # 创建虚拟的球体形状（半径为0，表示点）
        R1 = 0.0  # 半径
        L1 = 0.0
        r1 = point
        p1 = np.zeros(3)
        
        # 获取障碍物参数
        if hasattr(obstacle, 'radius'):
            R2 = obstacle.radius
            L2 = obstacle.length if hasattr(obstacle, 'length') else 0.0
        else:
            R2 = 0.05
            L2 = 0.0
        
        if hasattr(obstacle, 'T'):
            r2 = obstacle.T[:3, 3]
        else:
            r2 = obstacle.pose[:3, 3] if hasattr(obstacle, 'pose') else np.zeros(3)
        
        p2 = np.zeros(3)
        
        # 调用 dpax 的 proximity 函数
        try:
            from dpax.mrp import proximityMRP
            import jax.numpy as jnp
            
            # 计算距离
            phi = proximityMRP(
                jnp.array(R1), jnp.array(L1), 
                jnp.array(r1), jnp.array(p1),
                jnp.array(R2), jnp.array(L2),
                jnp.array(r2), jnp.array(p2)
            )
            d_sq = float(phi) + (R1 + R2) ** 2
            d = np.sqrt(max(d_sq, 0))
            
            # 数值梯度（因为 jax 可能不可用）
            eps = 1e-6
            grad = np.zeros(3)
            for i in range(3):
                r1_eps = r1.copy()
                r1_eps[i] += eps
                phi_eps = proximityMRP(
                    jnp.array(R1), jnp.array(L1),
                    jnp.array(r1_eps), jnp.array(p1),
                    jnp.array(R2), jnp.array(L2),
                    jnp.array(r2), jnp.array(p2)
                )
                d_eps_sq = float(phi_eps) + (R1 + R2) ** 2
                d_eps = np.sqrt(max(d_eps_sq, 0))
                grad[i] = (d_eps - d) / eps
            
            return d, grad
            
        except Exception as e:
            # 回退：简化距离计算
            dist = np.linalg.norm(point - r2) - R2
            grad = (point - r2) / (np.linalg.norm(point - r2) + 1e-6)
            return dist, grad
    
    def _create_halfspace_with_dpax(self, closest_point, center, q_ellipse):
        """
        用 dpax 的梯度信息创建半空间约束
        """
        # 计算切平面法向（椭球在最近点处的法线）
        # 对于椭球 (x-c)^T Q (x-c) = 1，法线方向是 Q @ (x-c)
        normal = 2 * q_ellipse @ (closest_point - center)
        normal = normal / (np.linalg.norm(normal) + 1e-6)
        
        # 半空间：normal · p <= normal · closest_point
        a_halfspace = normal
        b_halfspace = normal @ closest_point
        
        return a_halfspace, b_halfspace