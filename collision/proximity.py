

import jax
import jax.numpy as jnp
from jax import grad, jit, vjp
from functools import partial
jax.config.update("jax_enable_x64", True)
from .combine_matrices import combine_problem_matrices
from .socp_solver import solve_socp
from .problem_matrices import problem_matrices, get_primitive_param_count
from .utils import dcm_from_q, dcm_from_mrp


@partial(jax.jit, static_argnums=(8, 9, 10, 11, 12, 13, 14))
def _proximity_core_jit(G_ort1, h_ort1, G_soc1, h_soc1,
                        G_ort2, h_ort2, G_soc2, h_soc2,
                        n_ort1, n_soc1, n_ort2, n_soc2,
                        n_cols, pdip_tol, max_iter):
    """
    Core proximity computation - fully JIT compiled
    """
    c, G, h, idx_ort, idx_soc1_idx, idx_soc2_idx = combine_problem_matrices(
        n_ort1, n_soc1, n_ort2, n_soc2, n_cols,
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2
    )
    
    x, s, z = solve_socp(c, G, h, idx_ort, idx_soc1_idx, idx_soc2_idx, pdip_tol, max_iter)
    
    alpha = x[3]
    witness_point = x[:3]
    
    return alpha, witness_point, x, s, z, c, G, h, idx_ort, idx_soc1_idx, idx_soc2_idx


def proximity(prim1, prim2, pdip_tol=1e-6, max_iter=50):
    """
    Compute proximity (signed distance) between two primitives
    """
    extra1 = get_primitive_param_count(prim1)
    extra2 = get_primitive_param_count(prim2)
    
    n_cols = 4 + extra1 + extra2
    
    param_col1 = 4
    param_col2 = 4 + extra1
    
    G_ort1, h_ort1, G_soc1, h_soc1 = problem_matrices(prim1, n_cols, param_col1)
    G_ort2, h_ort2, G_soc2, h_soc2 = problem_matrices(prim2, n_cols, param_col2)
    
    n_ort1 = len(h_ort1) if len(h_ort1.shape) > 0 and h_ort1.shape[0] > 0 else 0
    n_ort2 = len(h_ort2) if len(h_ort2.shape) > 0 and h_ort2.shape[0] > 0 else 0
    n_soc1 = len(h_soc1) if len(h_soc1.shape) > 0 and h_soc1.shape[0] > 0 else 0
    n_soc2 = len(h_soc2) if len(h_soc2.shape) > 0 and h_soc2.shape[0] > 0 else 0
    
    alpha, witness_point, _, _, _, _, _, _, _, _, _ = _proximity_core_jit(
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2,
        n_ort1, n_soc1, n_ort2, n_soc2,
        n_cols, pdip_tol, max_iter
    )
    
    return alpha, witness_point


def lag_con_part(prim1, prim2, x, s, z, r1, param1, r2, param2, 
                 n_cols, param_col1, param_col2, use_quaternion=False):
    """
    Lagrangian constraint part: z^T * (G*x - h)
    
    This is the key function for gradient computation in Julia style.
    We compute gradients by differentiating this function with respect to
    the primitive parameters (r, q/p).
    
    Args:
        prim1, prim2: primitive objects (for type information)
        x, s, z: SOCP solution
        r1, param1: position and rotation (q or p) for primitive 1
        r2, param2: position and rotation (q or p) for primitive 2
        n_cols: total number of variables
        param_col1, param_col2: column indices for extra parameters
        use_quaternion: whether using quaternion (True) or MRP (False)
    
    Returns:
        scalar value: z^T * (G*x - h)
    """
    # Reconstruct primitives with new parameters
    if use_quaternion:
        prim1_new = prim1._replace(r=r1, q=param1)
        prim2_new = prim2._replace(r=r2, q=param2)
    else:
        prim1_new = prim1._replace(r=r1, p=param1)
        prim2_new = prim2._replace(r=r2, p=param2)
    
    # Generate problem matrices with new parameters
    G_ort1, h_ort1, G_soc1, h_soc1 = problem_matrices(prim1_new, n_cols, param_col1)
    G_ort2, h_ort2, G_soc2, h_soc2 = problem_matrices(prim2_new, n_cols, param_col2)
    
    n_ort1 = len(h_ort1) if len(h_ort1.shape) > 0 and h_ort1.shape[0] > 0 else 0
    n_ort2 = len(h_ort2) if len(h_ort2.shape) > 0 and h_ort2.shape[0] > 0 else 0
    n_soc1 = len(h_soc1) if len(h_soc1.shape) > 0 and h_soc1.shape[0] > 0 else 0
    n_soc2 = len(h_soc2) if len(h_soc2.shape) > 0 and h_soc2.shape[0] > 0 else 0
    
    # Combine matrices
    c, G, h, idx_ort, idx_soc1, idx_soc2 = combine_problem_matrices(
        n_ort1, n_soc1, n_ort2, n_soc2, n_cols,
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2
    )
    
    # Compute Lagrangian constraint part: z^T * (G*x - h)
    residual = G @ x - h
    lag_value = jnp.dot(z, residual)
    
    return lag_value


def proximity_gradient(prim1, prim2, pdip_tol=1e-6, max_iter=50):
    """
    Compute proximity and gradient using automatic differentiation
    
    This follows the Julia implementation:
    1. Solve SOCP to get (x, s, z)
    2. Define Lagrangian constraint part: lag = z^T * (G*x - h)
    3. Use automatic differentiation to compute ∂lag/∂θ where θ = [r1, q1/p1, r2, q2/p2]
    
    Returns:
        alpha: proximity value
        gradient: gradient with respect to [r1, param1, r2, param2]
    """
    # Determine if using quaternion or MRP
    use_quaternion = hasattr(prim1, 'q')
    
    # Get parameter counts
    extra1 = get_primitive_param_count(prim1)
    extra2 = get_primitive_param_count(prim2)
    
    n_cols = 4 + extra1 + extra2
    param_col1 = 4
    param_col2 = 4 + extra1
    
    # Generate initial problem matrices
    G_ort1, h_ort1, G_soc1, h_soc1 = problem_matrices(prim1, n_cols, param_col1)
    G_ort2, h_ort2, G_soc2, h_soc2 = problem_matrices(prim2, n_cols, param_col2)
    
    n_ort1 = len(h_ort1) if len(h_ort1.shape) > 0 and h_ort1.shape[0] > 0 else 0
    n_ort2 = len(h_ort2) if len(h_ort2.shape) > 0 and h_ort2.shape[0] > 0 else 0
    n_soc1 = len(h_soc1) if len(h_soc1.shape) > 0 and h_soc1.shape[0] > 0 else 0
    n_soc2 = len(h_soc2) if len(h_soc2.shape) > 0 and h_soc2.shape[0] > 0 else 0
    
    # Solve SOCP
    alpha, witness_point, x, s, z, c, G, h, idx_ort, idx_soc1, idx_soc2 = _proximity_core_jit(
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2,
        n_ort1, n_soc1, n_ort2, n_soc2,
        n_cols, pdip_tol, max_iter
    )
    
    # Extract current parameters
    r1 = prim1.r
    r2 = prim2.r
    
    if use_quaternion:
        param1 = prim1.q
        param2 = prim2.q
        param_size = 4
    else:
        param1 = prim1.p
        param2 = prim2.p
        param_size = 3
    
    # Concatenate all parameters into a single vector
    theta = jnp.concatenate([r1, param1, r2, param2])
    
    # Define the function to differentiate
    def lag_func(theta_vec):
        r1_new = theta_vec[:3]
        param1_new = theta_vec[3:3+param_size]
        r2_new = theta_vec[3+param_size:6+param_size]
        param2_new = theta_vec[6+param_size:]
        
        return lag_con_part(prim1, prim2, x, s, z, 
                           r1_new, param1_new, r2_new, param2_new,
                           n_cols, param_col1, param_col2, use_quaternion)
    
    # Compute gradient using JAX automatic differentiation
    gradient = jax.grad(lag_func)(theta)
    
    return alpha, gradient


def capsule_capsule_proximity(capsule1, capsule2, pdip_tol=1e-6, max_iter=50):
    """Compute proximity between two capsules"""
    return proximity(capsule1, capsule2, pdip_tol, max_iter)


def capsule_cone_proximity(capsule, cone, pdip_tol=1e-6, max_iter=50):
    """Compute proximity between capsule and cone"""
    return proximity(capsule, cone, pdip_tol, max_iter)


def sphere_polytope_proximity(sphere, polytope, pdip_tol=1e-6, max_iter=50):
    """Compute proximity between sphere and polytope"""
    return proximity(sphere, polytope, pdip_tol, max_iter)


def sphere_sphere_proximity(sphere1, sphere2, pdip_tol=1e-6, max_iter=50):
    """Compute proximity between two spheres"""
    return proximity(sphere1, sphere2, pdip_tol, max_iter)


def cylinder_cylinder_proximity(cylinder1, cylinder2, pdip_tol=1e-6, max_iter=50):
    """Compute proximity between two cylinders"""
    return proximity(cylinder1, cylinder2, pdip_tol, max_iter)


def capsule_capsule_proximity_gradient(capsule1, capsule2, pdip_tol=1e-6, max_iter=50):
    """Compute proximity and gradient between two capsules"""
    return proximity_gradient(capsule1, capsule2, pdip_tol, max_iter)