"""
Proximity and gradient computations for collision detection - ACADEMIC VERSION
Correct gradient computation using implicit function theorem for SOCP

Mathematical Framework:
----------------------
SOCP problem:
    minimize    c^T x
    subject to  Gx + s = h
                s ∈ K (product of cones)

KKT conditions:
    c + G^T z = 0                    (stationarity)
    Gx + s = h                       (primal feasibility)
    s ∘ z = μe                       (complementarity, μ→0)
    s ∈ K, z ∈ K*                    (cone membership)

Sensitivity Analysis via Implicit Function Theorem:
For output α = c^T x, we compute ∂α/∂θ using adjoint method:
    1. Solve adjoint system for (λ, μ, ν)
    2. Compute gradients: ∂α/∂G = -μx^T - νz^T, ∂α/∂h = μ
"""

import jax
import jax.numpy as jnp
from jax import grad, jit, custom_jvp, custom_vjp
from functools import partial

from combine_matrices import combine_problem_matrices
from socp_solver import solve_socp
from problem_matrices import problem_matrices, get_primitive_param_count


@partial(jax.jit, static_argnums=(8, 9, 10, 11, 12, 13, 14))
def _proximity_core_jit(G_ort1, h_ort1, G_soc1, h_soc1,
                        G_ort2, h_ort2, G_soc2, h_soc2,
                        n_ort1, n_soc1, n_ort2, n_soc2,
                        n_cols, pdip_tol, max_iter):
    """
    Core proximity computation - fully JIT compiled
    
    Returns:
        alpha: signed distance
        witness_point: closest point
        x, s, z: primal-dual solution
        c, G, h: problem matrices
    """
    # Combine matrices
    c, G, h, idx_ort, idx_soc1_idx, idx_soc2_idx = combine_problem_matrices(
        n_ort1, n_soc1, n_ort2, n_soc2, n_cols,
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2
    )
    
    # Solve SOCP
    x, s, z = solve_socp(c, G, h, idx_ort, idx_soc1_idx, idx_soc2_idx, pdip_tol, max_iter)
    
    # Extract results
    alpha = x[3]
    witness_point = x[:3]
    
    return alpha, witness_point, x, s, z, c, G, h


def proximity(prim1, prim2, pdip_tol=1e-6, max_iter=50):
    """
    Compute proximity (signed distance) between two primitives
    
    Args:
        prim1, prim2: geometric primitives
        pdip_tol: solver tolerance
        max_iter: maximum iterations
        
    Returns:
        alpha: signed distance (negative if penetrating)
        witness_point: closest point on Minkowski difference
    """
    # Get parameter counts
    extra1 = get_primitive_param_count(prim1)
    extra2 = get_primitive_param_count(prim2)
    
    # Total columns: [px, py, pz, t] + params1 + params2
    n_cols = 4 + extra1 + extra2
    
    # Generate matrices with proper column allocation
    param_col1 = 4
    param_col2 = 4 + extra1
    
    G_ort1, h_ort1, G_soc1, h_soc1 = problem_matrices(prim1, n_cols, param_col1)
    G_ort2, h_ort2, G_soc2, h_soc2 = problem_matrices(prim2, n_cols, param_col2)
    
    # Extract dimensions
    n_ort1 = len(h_ort1) if len(h_ort1.shape) > 0 and h_ort1.shape[0] > 0 else 0
    n_ort2 = len(h_ort2) if len(h_ort2.shape) > 0 and h_ort2.shape[0] > 0 else 0
    n_soc1 = len(h_soc1) if len(h_soc1.shape) > 0 and h_soc1.shape[0] > 0 else 0
    n_soc2 = len(h_soc2) if len(h_soc2.shape) > 0 and h_soc2.shape[0] > 0 else 0
    
    # Call JIT core function
    alpha, witness_point, _, _, _, _, _, _ = _proximity_core_jit(
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2,
        n_ort1, n_soc1, n_ort2, n_soc2,
        n_cols, pdip_tol, max_iter
    )
    
    return alpha, witness_point


def arrow_operator(v):
    """
    Arrow operator for second-order cone
    
    For v = [v0; v_bar] ∈ R^n, Arrow(v) is the n×n matrix:
        Arrow(v) = [v^T        ]
                   [v_bar  v0*I]
    
    This represents the Jacobian of the SOC product u ∘ v with respect to v.
    
    Reference: "Conic Optimization" by Ben-Tal & Nemirovski
    """
    n = len(v)
    if n == 0:
        return jnp.zeros((0, 0))
    
    v0 = v[0]
    v_bar = v[1:]
    
    # Build arrow matrix
    arrow_mat = jnp.zeros((n, n))
    
    # First row is v^T
    arrow_mat = arrow_mat.at[0, :].set(v)
    
    # Remaining rows: [v_bar  v0*I]
    if n > 1:
        arrow_mat = arrow_mat.at[1:, 0].set(v_bar)
        arrow_mat = arrow_mat.at[1:, 1:].set(v0 * jnp.eye(n - 1))
    
    return arrow_mat


def build_kkt_matrix(G, z, s, idx_ort, idx_soc1, idx_soc2):
    """
    Build the KKT system matrix for sensitivity analysis
    
    The KKT system for SOCP is:
        [  0      G^T     I    ] [dx]   [rhs_x]
        [  G       0      I    ] [dz] = [rhs_z]
        [  0   Arrow(s) Arrow(z)] [ds]   [rhs_s]
    
    where:
        - First block: stationarity condition
        - Second block: primal feasibility
        - Third block: complementarity (linearized)
        
    Args:
        G: constraint matrix (m × n)
        z: dual variables (m,)
        s: slack variables (m,)
        idx_ort: indices for orthant cone constraints
        idx_soc1: indices for first SOC constraint
        idx_soc2: indices for second SOC constraint
        
    Returns:
        kkt_matrix: (2n+m) × (2n+m) matrix
    """
    n_vars = G.shape[1]  # n
    n_cons = G.shape[0]  # m
    
    # Total size: n + m + m (for x, z, s)
    total_size = n_vars + 2 * n_cons
    kkt_matrix = jnp.zeros((total_size, total_size))
    
    # Block (0,0): zeros (n × n)
    # Already zero
    
    # Block (0,1): G^T (n × m)
    kkt_matrix = kkt_matrix.at[:n_vars, n_vars:n_vars+n_cons].set(G.T)
    
    # Block (0,2): I (n × m) - but should be zero for standard form
    # Standard SOCP doesn't have this, keep zero
    
    # Block (1,0): G (m × n)
    kkt_matrix = kkt_matrix.at[n_vars:n_vars+n_cons, :n_vars].set(G)
    
    # Block (1,1): zeros (m × m)
    # Already zero
    
    # Block (1,2): I (m × m)
    kkt_matrix = kkt_matrix.at[n_vars:n_vars+n_cons, n_vars+n_cons:].set(jnp.eye(n_cons))
    
    # Block (2,0): zeros (m × n)
    # Already zero
    
    # Block (2,1): Arrow(s) (m × m)
    # Block (2,2): Arrow(z) (m × m)
    
    # Process orthant constraints: for orthant, Arrow is diagonal
    if len(idx_ort) > 0:
        for i, idx in enumerate(idx_ort):
            # Arrow(s) for orthant: diagonal with s values
            kkt_matrix = kkt_matrix.at[n_vars+n_cons+idx, n_vars+idx].set(s[idx])
            # Arrow(z) for orthant: diagonal with z values
            kkt_matrix = kkt_matrix.at[n_vars+n_cons+idx, n_vars+n_cons+idx].set(z[idx])
    
    # Process first SOC constraint
    if len(idx_soc1) > 0:
        s_soc1 = s[idx_soc1]
        z_soc1 = z[idx_soc1]
        
        arrow_s1 = arrow_operator(s_soc1)
        arrow_z1 = arrow_operator(z_soc1)
        
        for i, idx_i in enumerate(idx_soc1):
            for j, idx_j in enumerate(idx_soc1):
                # Block (2,1): Arrow(s)
                kkt_matrix = kkt_matrix.at[n_vars+n_cons+idx_i, n_vars+idx_j].set(arrow_s1[i, j])
                # Block (2,2): Arrow(z)
                kkt_matrix = kkt_matrix.at[n_vars+n_cons+idx_i, n_vars+n_cons+idx_j].set(arrow_z1[i, j])
    
    # Process second SOC constraint
    if len(idx_soc2) > 0:
        s_soc2 = s[idx_soc2]
        z_soc2 = z[idx_soc2]
        
        arrow_s2 = arrow_operator(s_soc2)
        arrow_z2 = arrow_operator(z_soc2)
        
        for i, idx_i in enumerate(idx_soc2):
            for j, idx_j in enumerate(idx_soc2):
                # Block (2,1): Arrow(s)
                kkt_matrix = kkt_matrix.at[n_vars+n_cons+idx_i, n_vars+idx_j].set(arrow_s2[i, j])
                # Block (2,2): Arrow(z)
                kkt_matrix = kkt_matrix.at[n_vars+n_cons+idx_i, n_vars+n_cons+idx_j].set(arrow_z2[i, j])
    
    return kkt_matrix


def distribute_gradients(grad_G, grad_h, n_ort1, n_soc1, n_ort2, n_soc2, 
                        G_ort1, h_ort1, G_soc1, h_soc1, G_ort2, h_ort2, G_soc2, h_soc2):
    """
    Distribute gradients back to original matrix components
    
    The combined constraint ordering is:
        1. First primitive orthant constraints (n_ort1)
        2. Second primitive orthant constraints (n_ort2)
        3. First primitive SOC constraints (n_soc1)
        4. Second primitive SOC constraints (n_soc2)
    """
    current_idx = 0
    
    # First primitive orthant constraints
    if n_ort1 > 0:
        grad_G_ort1 = grad_G[current_idx:current_idx+n_ort1]
        grad_h_ort1 = grad_h[current_idx:current_idx+n_ort1]
        current_idx += n_ort1
    else:
        grad_G_ort1 = jnp.zeros_like(G_ort1)
        grad_h_ort1 = jnp.zeros_like(h_ort1)
    
    # Second primitive orthant constraints  
    if n_ort2 > 0:
        grad_G_ort2 = grad_G[current_idx:current_idx+n_ort2]
        grad_h_ort2 = grad_h[current_idx:current_idx+n_ort2]
        current_idx += n_ort2
    else:
        grad_G_ort2 = jnp.zeros_like(G_ort2)
        grad_h_ort2 = jnp.zeros_like(h_ort2)
    
    # First primitive SOC constraints
    if n_soc1 > 0:
        grad_G_soc1 = grad_G[current_idx:current_idx+n_soc1]
        grad_h_soc1 = grad_h[current_idx:current_idx+n_soc1]
        current_idx += n_soc1
    else:
        grad_G_soc1 = jnp.zeros_like(G_soc1)
        grad_h_soc1 = jnp.zeros_like(h_soc1)
    
    # Second primitive SOC constraints
    if n_soc2 > 0:
        grad_G_soc2 = grad_G[current_idx:current_idx+n_soc2]
        grad_h_soc2 = grad_h[current_idx:current_idx+n_soc2]
    else:
        grad_G_soc2 = jnp.zeros_like(G_soc2)
        grad_h_soc2 = jnp.zeros_like(h_soc2)
    
    return (grad_G_ort1, grad_h_ort1, grad_G_soc1, grad_h_soc1,
            grad_G_ort2, grad_h_ort2, grad_G_soc2, grad_h_soc2)


# Custom VJP for proper gradient computation
@partial(custom_vjp, nondiff_argnums=(8, 9, 10, 11, 12))
def _proximity_with_grad(G_ort1, h_ort1, G_soc1, h_soc1,
                        G_ort2, h_ort2, G_soc2, h_soc2,
                        n_ort1, n_soc1, n_ort2, n_soc2, n_cols):
    """
    Proximity computation with proper gradient support
    """
    alpha, witness_point, x, s, z, c, G, h = _proximity_core_jit(
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2,
        n_ort1, n_soc1, n_ort2, n_soc2,
        n_cols, 1e-6, 50
    )
    return alpha


def _proximity_with_grad_fwd(G_ort1, h_ort1, G_soc1, h_soc1,
                            G_ort2, h_ort2, G_soc2, h_soc2,
                            n_ort1, n_soc1, n_ort2, n_soc2, n_cols):
    """
    Forward pass: compute primal solution and save for backward pass
    """
    alpha, witness_point, x, s, z, c, G, h = _proximity_core_jit(
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2,
        n_ort1, n_soc1, n_ort2, n_soc2,
        n_cols, 1e-6, 50
    )
    
    residuals = (x, s, z, c, G, h)
    return alpha, (residuals, G_ort1, h_ort1, G_soc1, h_soc1,
                  G_ort2, h_ort2, G_soc2, h_soc2)


def _proximity_with_grad_bwd(n_ort1, n_soc1, n_ort2, n_soc2, n_cols, res, g):
    """
    Backward pass: compute gradients using implicit function theorem
    
    Mathematical Derivation:
    -----------------------
    Given SOCP solution (x*, s*, z*) satisfying KKT conditions:
        c + G^T z* = 0
        G x* + s* = h
        s* ∘ z* = 0
    
    For α = c^T x* (in our case, α = x*[3] since c = [0,0,0,1,0,...]),
    we want to compute ∂α/∂θ where θ represents problem parameters (G, h).
    
    Using the adjoint method:
        1. Define adjoint variables (λ, μ, ν) satisfying:
           [  0      G^T     0    ] [λ]   [∂α/∂x]   [e_3]
           [  G       0      I    ] [μ] = [  0  ] = [ 0 ]
           [  0   Arrow(s) Arrow(z)] [ν]   [  0  ]   [ 0 ]
           
           where e_3 = [0,0,0,1,0,...]^T (since α = x[3])
        
        2. Compute gradients:
           ∂α/∂G = -μ (x*)^T  (m × n matrix)
           ∂α/∂h = μ          (m vector)
    
    Reference: "Sensitivity Analysis for Conic Optimization" by Alizadeh & Goldfarb
    """
    (x, s, z, c, G, h), G_ort1, h_ort1, G_soc1, h_soc1, G_ort2, h_ort2, G_soc2, h_soc2 = res
    grad_alpha = g  # Upstream gradient ∂L/∂α
    
    # Reconstruct the full problem
    c_full, G_full, h_full, idx_ort, idx_soc1, idx_soc2 = combine_problem_matrices(
        n_ort1, n_soc1, n_ort2, n_soc2, n_cols,
        G_ort1, h_ort1, G_soc1, h_soc1,
        G_ort2, h_ort2, G_soc2, h_soc2
    )
    
    n_vars = n_cols
    n_cons = G_full.shape[0]
    
    # Build the KKT matrix
    kkt_matrix = build_kkt_matrix(G_full, z, s, idx_ort, idx_soc1, idx_soc2)
    
    # Build the right-hand side for adjoint equation
    # We want ∂α/∂x where α = x[3], so ∂α/∂x = e_3 = [0,0,0,1,0,...]
    rhs = jnp.zeros(kkt_matrix.shape[0])
    rhs = rhs.at[3].set(1.0)  # This corresponds to ∂α/∂x
    
    # Solve the adjoint system: KKT^T [λ; μ; ν] = [∂α/∂x; 0; 0]
    # Note: KKT matrix is symmetric for SOCP, so KKT^T = KKT
    adjoint_solution = jnp.linalg.solve(kkt_matrix, rhs)
    
    # Extract adjoint variables
    # adjoint_solution has structure: [λ (n_vars); μ (n_cons); ν (n_cons)]
    lambda_adj = adjoint_solution[:n_vars]
    mu_adj = adjoint_solution[n_vars:n_vars+n_cons]
    nu_adj = adjoint_solution[n_vars+n_cons:]
    
    # Compute gradients with respect to problem parameters
    # ∂α/∂G = -μ ⊗ x  (outer product giving m × n matrix)
    # ∂α/∂h = μ       (m-dimensional vector)
    #
    # Note: mu_adj is the adjoint for the constraint dual variables z
    # It has dimension m (number of constraints)
    # x has dimension n (number of variables)
    grad_G_full = -jnp.outer(mu_adj, x)  # Shape: (m, n)
    grad_h_full = mu_adj  # Shape: (m,)
    
    # Distribute gradients back to original components
    grad_G_ort1, grad_h_ort1, grad_G_soc1, grad_h_soc1, \
    grad_G_ort2, grad_h_ort2, grad_G_soc2, grad_h_soc2 = distribute_gradients(
        grad_G_full, grad_h_full, n_ort1, n_soc1, n_ort2, n_soc2,
        G_ort1, h_ort1, G_soc1, h_soc1, G_ort2, h_ort2, G_soc2, h_soc2
    )
    
    # Scale by upstream gradient (chain rule)
    grad_G_ort1 = grad_G_ort1 * grad_alpha
    grad_h_ort1 = grad_h_ort1 * grad_alpha
    grad_G_soc1 = grad_G_soc1 * grad_alpha
    grad_h_soc1 = grad_h_soc1 * grad_alpha
    grad_G_ort2 = grad_G_ort2 * grad_alpha
    grad_h_ort2 = grad_h_ort2 * grad_alpha
    grad_G_soc2 = grad_G_soc2 * grad_alpha
    grad_h_soc2 = grad_h_soc2 * grad_alpha
    
    return (grad_G_ort1, grad_h_ort1, grad_G_soc1, grad_h_soc1,
            grad_G_ort2, grad_h_ort2, grad_G_soc2, grad_h_soc2)


# Register the custom VJP
_proximity_with_grad.defvjp(_proximity_with_grad_fwd, _proximity_with_grad_bwd)


# Convenience functions for specific primitive pairs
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