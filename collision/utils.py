"""
Utility functions for rotations and transformations
"""

import jax
import jax.numpy as jnp

@jax.jit
def mrp_from_q(q):
    """Convert quaternion to Modified Rodrigues Parameters"""
    return q[1:4] / (1 + q[0])

@jax.jit
def q_from_mrp(p):
    """Convert Modified Rodrigues Parameters to quaternion"""
    p_dot_p = jnp.dot(p, p)
    return jnp.concatenate([
        jnp.array([(1 - p_dot_p) / (1 + p_dot_p)]),
        2 * p / (1 + p_dot_p)
    ])

@jax.jit
def dcm_from_q(q):
    """Direction Cosine Matrix from quaternion"""
    q = q / jnp.linalg.norm(q)  # normalize
    q4, q1, q2, q3 = q
    
    return jnp.array([
        [2*q1**2 + 2*q4**2 - 1, 2*(q1*q2 - q3*q4), 2*(q1*q3 + q2*q4)],
        [2*(q1*q2 + q3*q4), 2*q2**2 + 2*q4**2 - 1, 2*(q2*q3 - q1*q4)],
        [2*(q1*q3 - q2*q4), 2*(q2*q3 + q1*q4), 2*q3**2 + 2*q4**2 - 1]
    ])

@jax.jit
def dcm_from_mrp(p):
    """Direction Cosine Matrix from Modified Rodrigues Parameters"""
    p1, p2, p3 = p
    den = (p1**2 + p2**2 + p3**2 + 1)**2
    a = 4 * (p1**2 + p2**2 + p3**2 - 1)
    
    return jnp.array([
        [-(8*p2**2 + 8*p3**2)/den + 1, (8*p1*p2 + p3*a)/den, (8*p1*p3 - p2*a)/den],
        [(8*p1*p2 - p3*a)/den, -(8*p1**2 + 8*p3**2)/den + 1, (8*p2*p3 + p1*a)/den],
        [(8*p1*p3 + p2*a)/den, (8*p2*p3 - p1*a)/den, -(8*p1**2 + 8*p2**2)/den + 1]
    ])

@jax.jit
def arrow(x):
    """Arrow operator for second-order cone"""
    if len(x) == 0:
        return jnp.zeros((0, 0))
    top = x.reshape(1, -1)
    bot = jnp.hstack([x[1:].reshape(-1, 1), x[0] * jnp.eye(len(x) - 1)])
    return jnp.vstack([top, bot])

@jax.jit
def soc_cone_product(u, v):
    """Second-order cone product"""
    if len(u) == 0:
        return jnp.array([])
    u0 = u[0]
    u1 = u[1:]
    v0 = v[0]
    v1 = v[1:]
    return jnp.concatenate([jnp.array([jnp.dot(u, v)]), u0 * v1 + v0 * u1])

@jax.jit
def inverse_soc_cone_product(u, w):
    """Inverse second-order cone product"""
    if len(u) == 0:
        return jnp.array([])
    u0 = u[0]
    u1 = u[1:]
    w0 = w[0]
    w1 = w[1:]
    
    sigma = u0**2 - jnp.dot(u1, u1)
    nu = jnp.dot(u1, w1)
    
    return (1/sigma) * jnp.concatenate([
        jnp.array([u0*w0 - nu]),
        (nu/u0 - w0)*u1 + (sigma/u0)*w1
    ])

@jax.jit
def normalize_soc(x):
    """Normalize second-order cone vector"""
    return x / jnp.sqrt(soc_quad_J(x))

@jax.jit
def soc_quad_J(x):
    """Quadratic form for second-order cone"""
    if len(x) == 0:
        return 0.0
    xs = x[0]
    xv = x[1:]
    return xs**2 - jnp.dot(xv, xv)