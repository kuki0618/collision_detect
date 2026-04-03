"""
Combine problem matrices from two primitives 

"""

import jax
import jax.numpy as jnp
from functools import partial


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))    #是 JAX 中用于 即时编译（JIT） 函数的一种装饰器写法，它的作用是：将函数中指定的参数视为静态参数（static arguments），在编译时固定下来，不参与追踪
def combine_problem_matrices(n_ort1, n_soc1, n_ort2, n_soc2, n_cols,
                             G_ort1, h_ort1, G_soc1, h_soc1,
                             G_ort2, h_ort2, G_soc2, h_soc2):
    """
    Combine problem matrices from two primitives 
    
    Args:
        n_ort1, n_soc1: Dimensions for first primitive (STATIC)
        n_ort2, n_soc2: Dimensions for second primitive (STATIC)
        n_cols: Total number of columns in combined matrices (STATIC)
        G_ort1, h_ort1, G_soc1, h_soc1: Matrices for first primitive
        G_ort2, h_ort2, G_soc2, h_soc2: Matrices for second primitive
    
    Returns:
        c: cost vector
        G: combined constraint matrix
        h: combined constraint vector
        idx_ort: indices for orthant constraints
        idx_soc1: indices for first SOC constraint
        idx_soc2: indices for second SOC constraint
    

    """
    n_ort = n_ort1 + n_ort2
    
    # Stack matrices 
    G_parts = []
    h_parts = []
    
    if n_ort1 > 0:
        G_parts.append(G_ort1)
        h_parts.append(h_ort1)
    
    if n_ort2 > 0:
        G_parts.append(G_ort2)
        h_parts.append(h_ort2)
    
    if n_soc1 > 0:
        G_parts.append(G_soc1)
        h_parts.append(h_soc1)
    
    if n_soc2 > 0:
        G_parts.append(G_soc2)
        h_parts.append(h_soc2)
    
    # Combine all constraint matrices
    G = jnp.vstack(G_parts) if len(G_parts) > 0 else jnp.zeros((0, n_cols))
    h = jnp.concatenate(h_parts) if len(h_parts) > 0 else jnp.array([])
    
    # Cost vector 
    c = jnp.zeros(n_cols)
    c = c.at[3].set(1.0)
    
    # Create index vectors for different constraint types
    idx_ort = jnp.arange(n_ort, dtype=jnp.int32)
    idx_soc1 = jnp.arange(n_ort, n_ort + n_soc1, dtype=jnp.int32)
    idx_soc2 = jnp.arange(n_ort + n_soc1, n_ort + n_soc1 + n_soc2, dtype=jnp.int32)
    
    return c, G, h, idx_ort, idx_soc1, idx_soc2