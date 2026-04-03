# differentiable_collisions/primitives.py


import jax
import jax.numpy as jnp
from typing import NamedTuple

# 每个primitive类型定义完整的NamedTuple（不使用继承）

# Quaternion-based primitives
class Polytope(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    q: jnp.ndarray  # quaternion [4]
    A: jnp.ndarray  # polytope matrix [n,3]
    b: jnp.ndarray  # polytope vector [n]

class Capsule(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    q: jnp.ndarray  # quaternion [4]
    R: jnp.ndarray  # radius [scalar as array]
    L: jnp.ndarray  # length [scalar as array]

class Cylinder(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    q: jnp.ndarray  # quaternion [4]
    R: jnp.ndarray  # radius [scalar as array]
    L: jnp.ndarray  # length [scalar as array]

class Cone(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    q: jnp.ndarray  # quaternion [4]
    H: jnp.ndarray  # height [scalar as array]
    beta: jnp.ndarray  # half-angle [scalar as array]

class Sphere(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    q: jnp.ndarray  # quaternion [4] (optional)
    R: jnp.ndarray  # radius [scalar as array]

class Polygon(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    q: jnp.ndarray  # quaternion [4]
    A: jnp.ndarray  # polygon matrix [n,2]
    b: jnp.ndarray  # polygon vector [n]
    R: jnp.ndarray  # cushion radius [scalar as array]

class Ellipsoid(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    q: jnp.ndarray  # quaternion [4]
    P: jnp.ndarray  # ellipsoid matrix [3,3]

# MRP-based primitives
class PolytopeMRP(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    p: jnp.ndarray  # MRP [3]
    A: jnp.ndarray  # polytope matrix [n,3]
    b: jnp.ndarray  # polytope vector [n]

class CapsuleMRP(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    p: jnp.ndarray  # MRP [3]
    R: jnp.ndarray  # radius [scalar as array]
    L: jnp.ndarray  # length [scalar as array]

class CylinderMRP(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    p: jnp.ndarray  # MRP [3]
    R: jnp.ndarray  # radius [scalar as array]
    L: jnp.ndarray  # length [scalar as array]

class ConeMRP(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    p: jnp.ndarray  # MRP [3]
    H: jnp.ndarray  # height [scalar as array]
    beta: jnp.ndarray  # half-angle [scalar as array]

class SphereMRP(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    p: jnp.ndarray  # MRP [3]
    R: jnp.ndarray  # radius [scalar as array]

class PolygonMRP(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    p: jnp.ndarray  # MRP [3]
    A: jnp.ndarray  # polygon matrix [n,2]
    b: jnp.ndarray  # polygon vector [n]
    R: jnp.ndarray  # cushion radius [scalar as array]

class EllipsoidMRP(NamedTuple):
    r: jnp.ndarray  # position [3]
    r_offset: jnp.ndarray  # position offset [3]
    Q_offset: jnp.ndarray  # rotation offset [3,3]
    p: jnp.ndarray  # MRP [3]
    P: jnp.ndarray  # ellipsoid matrix [3,3]

# Factory functions to create primitives with proper initialization
def create_capsule(r=None, q=None, R=0.0, L=0.0, r_offset=None, Q_offset=None):
    """Create a Capsule primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    q = jnp.array([1.0, 0.0, 0.0, 0.0]) if q is None else jnp.asarray(q)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    R = jnp.array(R, dtype=jnp.float64)
    L = jnp.array(L, dtype=jnp.float64)
    
    return Capsule(r=r, r_offset=r_offset, Q_offset=Q_offset, q=q, R=R, L=L)

def create_capsule_mrp(r=None, p=None, R=0.0, L=0.0, r_offset=None, Q_offset=None):
    """Create a CapsuleMRP primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    p = jnp.zeros(3) if p is None else jnp.asarray(p)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    R = jnp.array(R, dtype=jnp.float64)
    L = jnp.array(L, dtype=jnp.float64)
    
    return CapsuleMRP(r=r, r_offset=r_offset, Q_offset=Q_offset, p=p, R=R, L=L)

def create_sphere(r=None, R=1.0, q=None, r_offset=None, Q_offset=None):
    """Create a Sphere primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    q = jnp.array([1.0, 0.0, 0.0, 0.0]) if q is None else jnp.asarray(q)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    R = jnp.array(R, dtype=jnp.float64)
    
    return Sphere(r=r, r_offset=r_offset, Q_offset=Q_offset, q=q, R=R)

def create_sphere_mrp(r=None, R=1.0, p=None, r_offset=None, Q_offset=None):
    """Create a SphereMRP primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    p = jnp.zeros(3) if p is None else jnp.asarray(p)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    R = jnp.array(R, dtype=jnp.float64)
    
    return SphereMRP(r=r, r_offset=r_offset, Q_offset=Q_offset, p=p, R=R)

def create_cylinder(r=None, q=None, R=0.0, L=0.0, r_offset=None, Q_offset=None):
    """Create a Cylinder primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    q = jnp.array([1.0, 0.0, 0.0, 0.0]) if q is None else jnp.asarray(q)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    R = jnp.array(R, dtype=jnp.float64)
    L = jnp.array(L, dtype=jnp.float64)
    
    return Cylinder(r=r, r_offset=r_offset, Q_offset=Q_offset, q=q, R=R, L=L)

def create_cylinder_mrp(r=None, p=None, R=0.0, L=0.0, r_offset=None, Q_offset=None):
    """Create a CylinderMRP primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    p = jnp.zeros(3) if p is None else jnp.asarray(p)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    R = jnp.array(R, dtype=jnp.float64)
    L = jnp.array(L, dtype=jnp.float64)
    
    return CylinderMRP(r=r, r_offset=r_offset, Q_offset=Q_offset, p=p, R=R, L=L)

def create_cone(r=None, q=None, H=0.0, beta=0.0, r_offset=None, Q_offset=None):
    """Create a Cone primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    q = jnp.array([1.0, 0.0, 0.0, 0.0]) if q is None else jnp.asarray(q)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    H = jnp.array(H, dtype=jnp.float64)
    beta = jnp.array(beta, dtype=jnp.float64)
    
    return Cone(r=r, r_offset=r_offset, Q_offset=Q_offset, q=q, H=H, beta=beta)

def create_cone_mrp(r=None, p=None, H=0.0, beta=0.0, r_offset=None, Q_offset=None):
    """Create a ConeMRP primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    p = jnp.zeros(3) if p is None else jnp.asarray(p)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    H = jnp.array(H, dtype=jnp.float64)
    beta = jnp.array(beta, dtype=jnp.float64)
    
    return ConeMRP(r=r, r_offset=r_offset, Q_offset=Q_offset, p=p, H=H, beta=beta)

def create_polytope(r=None, q=None, A=None, b=None, r_offset=None, Q_offset=None):
    """Create a Polytope primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    q = jnp.array([1.0, 0.0, 0.0, 0.0]) if q is None else jnp.asarray(q)
    A = jnp.zeros((1, 3)) if A is None else jnp.asarray(A)
    b = jnp.zeros(1) if b is None else jnp.asarray(b)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    
    return Polytope(r=r, r_offset=r_offset, Q_offset=Q_offset, q=q, A=A, b=b)

def create_polytope_mrp(r=None, p=None, A=None, b=None, r_offset=None, Q_offset=None):
    """Create a PolytopeMRP primitive with proper initialization"""
    r = jnp.zeros(3) if r is None else jnp.asarray(r)
    p = jnp.zeros(3) if p is None else jnp.asarray(p)
    A = jnp.zeros((1, 3)) if A is None else jnp.asarray(A)
    b = jnp.zeros(1) if b is None else jnp.asarray(b)
    r_offset = jnp.zeros(3) if r_offset is None else jnp.asarray(r_offset)
    Q_offset = jnp.eye(3) if Q_offset is None else jnp.asarray(Q_offset)
    
    return PolytopeMRP(r=r, r_offset=r_offset, Q_offset=Q_offset, p=p, A=A, b=b)

# Utility functions for working with primitives
@jax.jit
def get_position(primitive):
    """Get the position of a primitive"""
    return primitive.r

@jax.jit
def get_rotation(primitive):
    """Get the rotation representation of a primitive"""
    if hasattr(primitive, 'q'):
        return primitive.q
    else:
        return primitive.p

@jax.jit
def get_radius(primitive):
    """Get the radius of a primitive (if applicable)"""
    if hasattr(primitive, 'R'):
        return primitive.R
    else:
        return jnp.array(0.0)

@jax.jit
def get_length(primitive):
    """Get the length of a primitive (if applicable)"""
    if hasattr(primitive, 'L'):
        return primitive.L
    else:
        return jnp.array(0.0)