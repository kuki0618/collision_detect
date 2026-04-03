# collision/__init__.py
"""
Differentiable Collisions Library - Python/JAX Implementation
Based on the Julia DifferentiableCollisions.jl library
"""

__version__ = "0.2.0"

# 使用绝对导入
from .primitives import *
from .socp_solver import *
from .proximity import *
from .utils import *
from .combine_matrices import *
from .problem_matrices import *