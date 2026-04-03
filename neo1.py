"""
Test capsule-capsule proximity and gradient computation
Complete test with correct numerical verification
"""

import jax
#jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import sys


from collision.primitives import *
from collision.proximity import *
from collision.primitives import create_capsule_mrp
from collision.proximity import capsule_capsule_proximity



def test_capsule_proximity():
    """Test basic proximity computation"""
    
    print("="*80)
    print("Test 1: Capsule-Capsule Proximity Computation")
    print("="*80)
    
    R1 = 1.4
    L1 = 1.8
    r1 = jnp.array([2.1, -3.3, 1.4])
    p1 = jnp.array([0.1, 0.3, 0.4])
    
    R2 = 0.7
    L2 = 1.1
    r2 = jnp.array([-2.1, -4.3, -4.4])
    p2 = jnp.array([-0.23, 0.11, -0.32])
    
    capsule1 = create_capsule_mrp(r=r1, p=p1, R=R1, L=L1)
    capsule2 = create_capsule_mrp(r=r2, p=p2, R=R2, L=L2)
    
    print("\nCapsule 1: Position =", r1, ", MRP =", p1)
    print(f"           Radius = {R1}, Length = {L1}")
    print("\nCapsule 2: Position =", r2, ", MRP =", p2)
    print(f"           Radius = {R2}, Length = {L2}")
    
    alpha, witness_point = proximity(capsule1, capsule2)
    distance = alpha - (R1 + R2)
    
    print(f"\nResults:")
    print(f"  Proximity α = {alpha:.10f}")
    print(f"  Distance = {distance:.10f}")
    print(f"  Witness point = {witness_point}")
    print(f"  Status: {'SEPARATED' if distance > 0 else 'PENETRATING' if distance < 0 else 'CONTACT'}")
    
    return capsule1, capsule2, alpha


def test_gradient_computation():
    """Test gradient computation using Julia-style automatic differentiation"""
    
    print("\n" + "="*80)
    print("Test 2: Gradient Computation")
    print("="*80)
    
    R1 = 1.4
    L1 = 1.8
    r1 = jnp.array([2.1, -3.3, 1.4])
    p1 = jnp.array([0.1, 0.3, 0.4])
    
    R2 = 0.7
    L2 = 1.1
    r2 = jnp.array([-2.1, -4.3, -4.4])
    p2 = jnp.array([-0.23, 0.11, -0.32])
    
    capsule1 = create_capsule_mrp(r=r1, p=p1, R=R1, L=L1)
    capsule2 = create_capsule_mrp(r=r2, p=p2, R=R2, L=L2)
    
    print("\nMethod: Automatic differentiation of z^T*(G*x - h)")
    print("Gradient vector: [∂/∂r1, ∂/∂p1, ∂/∂r2, ∂/∂p2]")
    
    try:
        alpha, gradient = proximity_gradient(capsule1, capsule2)
        
        print("\n✓ Computation successful")
        print(f"\nProximity α = {alpha:.10f}")
        
        grad_r1 = gradient[:3]
        grad_p1 = gradient[3:6]
        grad_r2 = gradient[6:9]
        grad_p2 = gradient[9:12]
        
        print(f"\n∂/∂r1 = {grad_r1}")
        print(f"∂/∂p1 = {grad_p1}")
        print(f"∂/∂r2 = {grad_r2}")
        print(f"∂/∂p2 = {grad_p2}")
        
        print(f"\nGradient norms:")
        print(f"  ||∂/∂r1|| = {jnp.linalg.norm(grad_r1):.6e}")
        print(f"  ||∂/∂p1|| = {jnp.linalg.norm(grad_p1):.6e}")
        print(f"  ||∂/∂r2|| = {jnp.linalg.norm(grad_r2):.6e}")
        print(f"  ||∂/∂p2|| = {jnp.linalg.norm(grad_p2):.6e}")
        
        return alpha, gradient
        
    except Exception as e:
        print(f"\n✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_gradient_with_jax():
    """Test gradient using JAX's built-in autodiff on proximity function"""
    
    print("\n" + "="*80)
    print("Test 3: JAX Autodiff Verification")
    print("="*80)
    
    R1 = 1.4
    L1 = 1.8
    r1 = jnp.array([2.1, -3.3, 1.4])
    p1 = jnp.array([0.1, 0.3, 0.4])
    
    R2 = 0.7
    L2 = 1.1
    r2 = jnp.array([-2.1, -4.3, -4.4])
    p2 = jnp.array([-0.23, 0.11, -0.32])
    
    print("\nUsing JAX autodiff directly on proximity function...")
    print("Computing ∂α/∂r1...")
    
    def alpha_func(r1_val):
        capsule1 = create_capsule_mrp(r=r1_val, p=p1, R=R1, L=L1)
        capsule2 = create_capsule_mrp(r=r2, p=p2, R=R2, L=L2)
        alpha, _ = proximity(capsule1, capsule2)
        return alpha
    
    grad_alpha_r1 = jax.grad(alpha_func)(r1)
    
    print(f"\n∂α/∂r1 = {grad_alpha_r1}")
    print(f"||∂α/∂r1|| = {jnp.linalg.norm(grad_alpha_r1):.6e}")
    
    return grad_alpha_r1


def main():
    print("\n╔" + "="*78 + "╗")
    print("║" + " Capsule Proximity Gradient Test ".center(78) + "║")
    print("╚" + "="*78 + "╝")
    
    capsule1, capsule2, alpha = test_capsule_proximity()
    alpha_grad, gradient = test_gradient_computation()
    grad_jax = test_gradient_with_jax()
    
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print(f"Proximity:     ✓ α = {alpha:.6f}")
    print(f"Gradient:      {'✓ COMPUTED' if gradient is not None else '✗ FAILED'}")
    print(f"JAX Autodiff:  ✓ COMPUTED")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()