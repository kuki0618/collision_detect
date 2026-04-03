

import jax
import jax.numpy as jnp
from functools import partial
from .utils import dcm_from_q, dcm_from_mrp
from .primitives import *


def get_primitive_param_count(primitive):
    """获取几何体需要的额外参数数量"""
    if isinstance(primitive, (Capsule, CapsuleMRP)):
        return 1  # λ for capsule
    elif isinstance(primitive, (Cylinder, CylinderMRP)):
        return 1  # λ for cylinder
    elif isinstance(primitive, (Cone, ConeMRP)):
        return 0  # cone uses only base params
    elif isinstance(primitive, (Sphere, SphereMRP)):
        return 0  # sphere has no extra params
    elif isinstance(primitive, (Polytope, PolytopeMRP)):
        return 0  # polytope has no extra params
    elif isinstance(primitive, (Ellipsoid, EllipsoidMRP)):
        return 0  # ellipsoid has no extra params
    else:
        return 0


@partial(jax.jit, static_argnums=(4, 5))
def capsule_problem_matrices(R, L, r, n_Q_b, n_cols, param_col):
    """修正版的胶囊体问题矩阵"""
    bx = n_Q_b @ jnp.array([1.0, 0.0, 0.0])
    
    # SOC约束: ||p - r - λ*bx|| ≤ R*t
    G_soc = jnp.zeros((4, n_cols))
    G_soc = G_soc.at[0, 3].set(-R)         # -R*t
    G_soc = G_soc.at[1, 0].set(-1.0)       # -px
    G_soc = G_soc.at[1, param_col].set(bx[0])  # λ*bx[0]
    G_soc = G_soc.at[2, 1].set(-1.0)       # -py
    G_soc = G_soc.at[2, param_col].set(bx[1])  # λ*bx[1]
    G_soc = G_soc.at[3, 2].set(-1.0)       # -pz
    G_soc = G_soc.at[3, param_col].set(bx[2])  # λ*bx[2]
    
    h_soc = jnp.concatenate([jnp.array([0.0]), -r])
    
    # 正交约束: |λ| ≤ L/2
    G_ort = jnp.zeros((2, n_cols))
    G_ort = G_ort.at[0, 3].set(-L/2.0)        # -L/2*t
    G_ort = G_ort.at[0, param_col].set(1.0)   # +λ
    G_ort = G_ort.at[1, 3].set(-L/2.0)        # -L/2*t  
    G_ort = G_ort.at[1, param_col].set(-1.0)  # -λ
    
    h_ort = jnp.zeros(2)
    
    return G_ort, h_ort, G_soc, h_soc

@partial(jax.jit, static_argnums=(4, 5))  
def cylinder_problem_matrices(R, L, r, n_Q_b, n_cols, param_col):
    """修正版的圆柱体问题矩阵"""
    bx = n_Q_b @ jnp.array([1.0, 0.0, 0.0])
    
    # SOC约束: 同胶囊体
    G_soc = jnp.zeros((4, n_cols))
    G_soc = G_soc.at[0, 3].set(-R)
    G_soc = G_soc.at[1, 0].set(-1.0)
    G_soc = G_soc.at[1, param_col].set(bx[0])
    G_soc = G_soc.at[2, 1].set(-1.0)
    G_soc = G_soc.at[2, param_col].set(bx[1])
    G_soc = G_soc.at[3, 2].set(-1.0)
    G_soc = G_soc.at[3, param_col].set(bx[2])
    
    h_soc = jnp.concatenate([jnp.array([0.0]), -r])
    
    # 正交约束: 4行约束
    G_ort = jnp.zeros((4, n_cols))
    
    # 行0-1: λ边界 |λ| ≤ L/2
    G_ort = G_ort.at[0, 3].set(-L/2.0)
    G_ort = G_ort.at[0, param_col].set(1.0)
    G_ort = G_ort.at[1, 3].set(-L/2.0)
    G_ort = G_ort.at[1, param_col].set(-1.0)
    
    # 行2-3: 轴向边界 -L/2 ≤ bx·(p-r)/t ≤ L/2
    G_ort = G_ort.at[2, :3].set(-bx)
    G_ort = G_ort.at[2, 3].set(-L/2.0)
    G_ort = G_ort.at[3, :3].set(bx)
    G_ort = G_ort.at[3, 3].set(-L/2.0)
    
    h_ort = jnp.array([0.0, 0.0, -jnp.dot(bx, r), jnp.dot(bx, r)])
    
    return G_ort, h_ort, G_soc, h_soc


@partial(jax.jit, static_argnums=(4,))
def cone_problem_matrices(H, beta, r, n_Q_b, n_cols):
    """
    Generate problem matrices for cone
    
    Exactly matching C++ implementation in combine_problem_matrices.hpp
    """
    tan_beta = jnp.tan(beta)
    bx = n_Q_b @ jnp.array([1.0, 0.0, 0.0])
    
    # E matrix: diag([-tan(beta), -1, -1]) in C++
    E = jnp.diag(jnp.array([-tan_beta, -1.0, -1.0]))
    EQt = E @ n_Q_b.T
    EQTr = EQt @ r
    
    # Orthant constraint: bx^T*p - H/4*t ≥ bx^T*r
    # h - G*x ≥ 0: [bx^T*r] - [bx^T, -H/4]*[p;t] ≥ 0
    G_ort = jnp.zeros((1, n_cols))
    G_ort = G_ort.at[0, :3].set(bx)
    G_ort = G_ort.at[0, 3].set(-H / 4.0)
    h_ort = jnp.array([jnp.dot(bx, r)])
    
    # SOC constraint: h_soc = [EQTr[0]; EQTr[1:2]]
    # G_soc = [[EQT[0,:], (-3/4)*H*tan(beta)]; 
    #          [EQT[1,:], 0];
    #          [EQT[2,:], 0]]
    G_soc = jnp.zeros((3, n_cols))
    G_soc = G_soc.at[0, :3].set(EQt[0, :])
    G_soc = G_soc.at[0, 3].set((-3.0 / 4.0) * H * tan_beta)
    G_soc = G_soc.at[1, :3].set(EQt[1, :])
    G_soc = G_soc.at[2, :3].set(EQt[2, :])
    
    h_soc = EQTr
    
    return G_ort, h_ort, G_soc, h_soc


@partial(jax.jit, static_argnums=(4,))
def polytope_problem_matrices(A, b, r, n_Q_b, n_cols):
    """Generate problem matrices for polytope"""
    AQt = A @ n_Q_b.T
    n_constraints = A.shape[0]
    
    # Orthant constraints: A*Q^T*(p-r) ≤ b + t*ones
    G_ort = jnp.zeros((n_constraints, n_cols))
    G_ort = G_ort.at[:, :3].set(AQt)
    G_ort = G_ort.at[:, 3].set(-jnp.ones(n_constraints))
    
    h_ort = b + AQt @ r
    
    # Empty SOC constraints
    G_soc = jnp.zeros((0, n_cols))
    h_soc = jnp.array([])
    
    return G_ort, h_ort, G_soc, h_soc


@partial(jax.jit, static_argnums=(2,))
def sphere_problem_matrices(R, r, n_cols):
    """
    Generate problem matrices for sphere
    
    Constraint: ||p - r|| ≤ R*t 
    """
    # Empty orthant constraints
    G_ort = jnp.zeros((0, n_cols))
    h_ort = jnp.array([])
    
    # SOC constraint: ||p - r|| ≤ R*t
    # SOCP form: h - G*x ∈ K
    # [0; -r] - [0,0,0,-R; -I,0]*[p;t] = [R*t; p-r] ∈ SOC
    G_soc = jnp.zeros((4, n_cols))
    G_soc = G_soc.at[0, 3].set(-R)    # -R*t (so h-Gx gives R*t)
    G_soc = G_soc.at[1, 0].set(-1.0)  # -px
    G_soc = G_soc.at[2, 1].set(-1.0)  # -py
    G_soc = G_soc.at[3, 2].set(-1.0)  # -pz
    
    h_soc = jnp.concatenate([jnp.array([0.0]), -r])
    
    return G_ort, h_ort, G_soc, h_soc


@partial(jax.jit, static_argnums=(3,))
def ellipsoid_problem_matrices(P, r, n_Q_b, n_cols):
    """
    Generate problem matrices for ellipsoid (matches C++ implementation)
    
    C++ uses upper triangular U from Cholesky: P = U^T*U
    Constraint: ||U*Q^T*(p-r)|| ≤ t
    """
    P_world = n_Q_b @ P @ n_Q_b.T
    # Cholesky gives lower triangular L where P = L*L^T
    # But we need U where P = U^T*U, so U = L^T
    L = jnp.linalg.cholesky(P_world + 1e-8 * jnp.eye(3))
    U = L.T  # Upper triangular
    
    # SOC constraint: ||U*Q^T*(p-r)|| ≤ t
    # h - G*x ∈ SOC: [0; -U*Q^T*r] - [0,0,0,-1; -U*Q^T,0]*[p;t] 
    # = [t; U*Q^T*(p-r)] ∈ SOC
    G_soc = jnp.zeros((4, n_cols))
    G_soc = G_soc.at[0, 3].set(-1.0)
    G_soc = G_soc.at[1:, :3].set(-U @ n_Q_b.T)
    
    h_soc = jnp.concatenate([jnp.array([0.0]), -U @ n_Q_b.T @ r])
    
    G_ort = jnp.zeros((0, n_cols))
    h_ort = jnp.array([])
    
    return G_ort, h_ort, G_soc, h_soc


def problem_matrices(primitive, n_cols, param_col):
    """
    Generate problem matrices for any primitive type
    
    Args:
        primitive: geometric primitive
        n_cols: total number of columns (will be passed as static to JIT functions)
        param_col: starting column index for this primitive's extra parameters
    
    Returns:
        G_ort, h_ort: orthant constraint matrices
        G_soc, h_soc: second-order cone constraint matrices
    """
    # Extract common parameters
    r = primitive.r + primitive.r_offset
    Q_offset = primitive.Q_offset
    
    # Get rotation matrix based on representation
    if hasattr(primitive, 'q'):
        Q_body = dcm_from_q(primitive.q)
    else:
        Q_body = dcm_from_mrp(primitive.p)
    
    n_Q_b = Q_body @ Q_offset
    
    # Dispatch based on primitive type
    # Note: n_cols and param_col are passed as static arguments
    if isinstance(primitive, (Capsule, CapsuleMRP)):
        return capsule_problem_matrices(primitive.R, primitive.L, r, n_Q_b, n_cols, param_col)
    elif isinstance(primitive, (Sphere, SphereMRP)):
        return sphere_problem_matrices(primitive.R, r, n_cols)
    elif isinstance(primitive, (Cylinder, CylinderMRP)):
        return cylinder_problem_matrices(primitive.R, primitive.L, r, n_Q_b, n_cols, param_col)
    elif isinstance(primitive, (Cone, ConeMRP)):
        return cone_problem_matrices(primitive.H, primitive.beta, r, n_Q_b, n_cols)
    elif isinstance(primitive, (Polytope, PolytopeMRP)):
        return polytope_problem_matrices(primitive.A, primitive.b, r, n_Q_b, n_cols)
    elif isinstance(primitive, (Ellipsoid, EllipsoidMRP)):
        return ellipsoid_problem_matrices(primitive.P, r, n_Q_b, n_cols)
    else:
        # Default case - empty matrices
        G_ort = jnp.zeros((0, n_cols))
        h_ort = jnp.array([])
        G_soc = jnp.zeros((0, n_cols))
        h_soc = jnp.array([])
        return G_ort, h_ort, G_soc, h_soc