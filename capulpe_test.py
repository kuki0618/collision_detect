# test_cylinder_proximity.py
import jax
# jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import time
from collision.primitives import create_cylinder_mrp
from collision.proximity import cylinder_cylinder_proximity, proximity_gradient

def test_cylinder_proximity_performance():
    """测试圆柱体距离计算和梯度的性能"""
    
    # 圆柱体参数
    R1 = 1.4  # 圆柱体1的半径
    L1 = 1.8  # 圆柱体1的长度
    r1 = jnp.array([2.1, -3.3, 1.4])  # 圆柱体1的位置
    p1 = jnp.array([0.1, 0.3, 0.4])   # 圆柱体1的姿态（MRP参数）

    R2 = 0.7  # 圆柱体2的半径
    L2 = 1.1  # 圆柱体2的长度
    r2 = jnp.array([-2.1, -4.3, -4.4])  # 圆柱体2的位置
    p2 = jnp.array([-0.23, 0.11, -0.32])  # 圆柱体2的姿态（MRP参数）
    
    # 创建圆柱体
    cylinder1 = create_cylinder_mrp(r=r1, p=p1, R=R1, L=L1)
    cylinder2 = create_cylinder_mrp(r=r2, p=p2, R=R2, L=L2)
    
    print("=== 圆柱体参数 ===")
    print(f"圆柱体1: 位置={r1}, 姿态={p1}, 半径={R1}, 长度={L1}")
    print(f"圆柱体2: 位置={r2}, 姿态={p2}, 半径={R2}, 长度={L2}")
    print()
    
    # 预热JAX JIT编译
    print("预热JIT编译...")
    for _ in range(5):
        alpha, witness1= cylinder_cylinder_proximity(cylinder1, cylinder2)
        alpha, gradient = proximity_gradient(cylinder1, cylinder2)
    
    # 测试距离计算性能
    print("测试距离计算性能...")
    start_time = time.time()
    
    alphas = []
    witness_points = []
    
    for i in range(100):
        alpha, witness = cylinder_cylinder_proximity(cylinder1, cylinder2)
        alphas.append(alpha)
        witness_points.append(witness)
        
    
    distance_time = time.time() - start_time
    avg_distance_time = distance_time / 100
    
    # 计算平均结果
    avg_alpha = jnp.mean(jnp.array(alphas))
    avg_witness = jnp.mean(jnp.array(witness_points), axis=0)
    
    print(f"\n=== 距离计算结果 ===")
    print(f"平均alpha值: {avg_alpha}")
    print(f"平均witness点: {avg_witness}")
    print(f"最后一次计算的alpha: {alphas[-1]}")
    print(f"最后一次计算的witness点: {witness_points[-1]}")
    
    # 测试梯度计算性能
    print("\n测试梯度计算性能...")
    
    start_time = time.time()
    
    gradients = []
    gradient_alphas = []
    
    for i in range(100):
        alpha, gradient = proximity_gradient(cylinder1, cylinder2)
        gradients.append(gradient)
        gradient_alphas.append(alpha)
        
    gradient_time = time.time() - start_time
    avg_gradient_time = gradient_time / 100
    
    # 计算平均梯度
    avg_gradient = jnp.mean(jnp.array(gradients), axis=0)
    avg_gradient_alpha = jnp.mean(jnp.array(gradient_alphas))
    
    # 解析梯度向量
    grad_r1 = avg_gradient[:3]
    grad_p1 = avg_gradient[3:6]
    grad_r2 = avg_gradient[6:9]
    grad_p2 = avg_gradient[9:12]
    
    print(f"\n✓ 梯度计算成功")
    print(f"\n平均alpha值: {avg_gradient_alpha:.10f}")
    print(f"\n平均梯度:")
    print(f"∂/∂r1 = {grad_r1}")
    print(f"∂/∂p1 = {grad_p1}")
    print(f"∂/∂r2 = {grad_r2}")
    print(f"∂/∂p2 = {grad_p2}")
    
    print(f"\n梯度范数:")
    print(f"  ||∂/∂r1|| = {jnp.linalg.norm(grad_r1):.6e}")
    print(f"  ||∂/∂p1|| = {jnp.linalg.norm(grad_p1):.6e}")
    print(f"  ||∂/∂r2|| = {jnp.linalg.norm(grad_r2):.6e}")
    print(f"  ||∂/∂p2|| = {jnp.linalg.norm(grad_p2):.6e}")
    
    print(f"\n=== 性能统计 ===")
    print(f"距离计算总时间: {distance_time:.4f} 秒")
    print(f"平均每次距离计算时间: {avg_distance_time:.6f} 秒")
    print(f"梯度计算总时间: {gradient_time:.4f} 秒")
    print(f"平均每次梯度计算时间: {avg_gradient_time:.6f} 秒")
    print(f"总测试时间: {distance_time + gradient_time:.4f} 秒")
    
    # 返回结果用于进一步分析
    results = {
        'avg_alpha': avg_alpha,
        'avg_witness': avg_witness,
        'last_alpha': alphas[-1],
        'last_witness': witness_points[1],
        'grad_r1': grad_r1,
        'grad_p1': grad_p1,
        'grad_r2': grad_r2,
        'grad_p2': grad_p2,
        'distance_time': distance_time,
        'gradient_time': gradient_time,
        'avg_distance_time': avg_distance_time,
        'avg_gradient_time': avg_gradient_time
    }
    
    return results


if __name__ == "__main__":
    print("开始圆柱体距离和梯度性能测试...")
    

    
    # 运行性能测试
    results = test_cylinder_proximity_performance()
    
    print("\n=== 性能测试完成 ===")
    print(f"最终alpha值: {results['last_alpha']}")
    print(f"最终witness点: {results['last_witness']}")
    
