# test_capsule_proximity.py
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import time
from collision.primitives import create_capsule_mrp
from collision.proximity import proximity,capsule_capsule_proximity

def test_capsule_proximity_performance():
    """测试胶囊体距离计算和梯度的性能"""
    
    # 胶囊体参数
    R1 = 1.4  # 胶囊体1的半径
    L1 = 1.8  # 胶囊体1的长度
    r1 = jnp.array([2.1, -3.3, 1.4])  # 胶囊体1的位置
    p1 = jnp.array([0.1, 0.3, 0.4])   # 胶囊体1的姿态（MRP参数）

    R2 = 0.7  # 胶囊体2的半径
    L2 = 1.1  # 胶囊体2的长度
    r2 = jnp.array([-2.1, -4.3, -4.4])  # 胶囊体2的位置
    p2 = jnp.array([-0.23, 0.11, -0.32])  # 胶囊体2的姿态（MRP参数）
    
    # 创建胶囊体
    capsule1 = create_capsule_mrp(r=r1, p=p1, R=R1, L=L1)
    capsule2 = create_capsule_mrp(r=r2, p=p2, R=R2, L=L2)
    
    print("=== 胶囊体参数 ===")
    print(f"胶囊体1: 位置={r1}, 姿态={p1}, 半径={R1}, 长度={L1}")
    print(f"胶囊体2: 位置={r2}, 姿态={p2}, 半径={R2}, 长度={L2}")
    print()
    
    # 预热JAX JIT编译
    print("预热JIT编译...")
    for _ in range(5):
        alpha, witness = capsule_capsule_proximity(capsule1, capsule2)
    
    # 测试距离计算性能
    print("测试距离计算性能...")
    start_time = time.time()
    
    alphas = []
    witness_points = []
    
    for i in range(100):
        alpha, witness = capsule_capsule_proximity(capsule2,capsule1)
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
    
    # 定义梯度函数
    def proximity_function(params):
        """计算两个胶囊体距离的函数"""
        r1, p1, r2, p2 = params
        capsule1 = create_capsule_mrp(r=r1, p=p1, R=R1, L=L1)
        capsule2 = create_capsule_mrp(r=r2, p=p2, R=R2, L=L2)
        alpha, _ = capsule_capsule_proximity(capsule1, capsule2)
        return alpha
    
    # 计算梯度
    grad_function = jax.grad(proximity_function)
    
    # 预热梯度计算
    params = (r1, p1, r2, p2)
    for _ in range(5):
        grad_result = grad_function(params)
    
    # 测试梯度计算性能
    start_time = time.time()
    
    gradients = []
    
    for i in range(100):
        grad_result = grad_function(params)
        gradients.append(grad_result)
        

    gradient_time = time.time() - start_time
    avg_gradient_time = gradient_time / 100
    
    # 计算平均梯度
    avg_grad_r1 = jnp.mean(jnp.array([g[0] for g in gradients]), axis=0)
    avg_grad_p1 = jnp.mean(jnp.array([g[1] for g in gradients]), axis=0)
    avg_grad_r2 = jnp.mean(jnp.array([g[2] for g in gradients]), axis=0)
    avg_grad_p2 = jnp.mean(jnp.array([g[3] for g in gradients]), axis=0)
    
    print(f"\n=== 梯度计算结果 ===")
    print(f"胶囊体1位置梯度: {avg_grad_r1}")
    print(f"胶囊体1姿态梯度: {avg_grad_p1}")
    print(f"胶囊体2位置梯度: {avg_grad_r2}")
    print(f"胶囊体2姿态梯度: {avg_grad_p2}")
    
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
        'last_witness': witness_points[-1],
        'avg_grad_r1': avg_grad_r1,
        'avg_grad_p1': avg_grad_p1,
        'avg_grad_r2': avg_grad_r2,
        'avg_grad_p2': avg_grad_p2,
        'distance_time': distance_time,
        'gradient_time': gradient_time,
        'avg_distance_time': avg_distance_time,
        'avg_gradient_time': avg_gradient_time
    }
    
    return results

if __name__ == "__main__":
    print("开始胶囊体距离和梯度性能测试...")
    results = test_capsule_proximity_performance()
    
    print("\n=== 测试完成 ===")
    print(f"最终alpha值: {results['last_alpha']}")
    print(f"最终witness点: {results['last_witness']}")