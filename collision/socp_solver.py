# socp_solver_corrected.py


import jax
import jax.numpy as jnp
from jax import lax
from functools import partial

@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _gen_e(n, n_ort, n_soc1, n_soc2):
    """Generate identity element for cone"""
    e = jnp.zeros(n)
    
    def set_ort():
        ones = jnp.ones(n_ort)
        return lax.dynamic_update_slice(e, ones, [0])
    
    def set_soc1():
        return e.at[n_ort].set(1.0)
    
    def set_soc2():
        return e.at[n_ort + n_soc1].set(1.0)
    
    e = lax.cond(n_ort > 0, set_ort, lambda: e)
    e = lax.cond(n_soc1 > 0, set_soc1, lambda: e)
    e = lax.cond(n_soc2 > 0, set_soc2, lambda: e)
    
    return e

@partial(jax.jit, static_argnums=(2, 3, 4))
def _cone_product_static(s, z, n_ort, n_soc1, n_soc2):
    """Compute cone product"""
    result = jnp.zeros_like(s)
    
    def apply_ort():
        ort_slice = lax.dynamic_slice(s, [0], [n_ort])
        ort_z_slice = lax.dynamic_slice(z, [0], [n_ort])
        ort_result = ort_slice * ort_z_slice
        return lax.dynamic_update_slice(result, ort_result, [0])
    
    result = lax.cond(n_ort > 0, apply_ort, lambda: result)
    
    def apply_soc1():
        idx_start = n_ort
        s_soc = lax.dynamic_slice(s, [idx_start], [n_soc1])
        z_soc = lax.dynamic_slice(z, [idx_start], [n_soc1])
        s0, s_tail = s_soc[0], s_soc[1:]
        z0, z_tail = z_soc[0], z_soc[1:]
        
        prod0 = jnp.dot(s_soc, z_soc)
        prod_tail = s0 * z_tail + z0 * s_tail
        
        result_soc = result.at[idx_start].set(prod0)
        tail_update = lax.dynamic_update_slice(
            lax.dynamic_slice(result, [idx_start+1], [n_soc1-1]),
            prod_tail, [0]
        )
        return lax.dynamic_update_slice(result_soc, tail_update, [idx_start+1])
    
    result = lax.cond(n_soc1 > 0, apply_soc1, lambda: result)
    
    def apply_soc2():
        idx_start = n_ort + n_soc1
        s_soc = lax.dynamic_slice(s, [idx_start], [n_soc2])
        z_soc = lax.dynamic_slice(z, [idx_start], [n_soc2])
        s0, s_tail = s_soc[0], s_soc[1:]
        z0, z_tail = z_soc[0], z_soc[1:]
        
        prod0 = jnp.dot(s_soc, z_soc)
        prod_tail = s0 * z_tail + z0 * s_tail
        
        result_soc = result.at[idx_start].set(prod0)
        tail_update = lax.dynamic_update_slice(
            lax.dynamic_slice(result, [idx_start+1], [n_soc2-1]),
            prod_tail, [0]
        )
        return lax.dynamic_update_slice(result_soc, tail_update, [idx_start+1])
    
    result = lax.cond(n_soc2 > 0, apply_soc2, lambda: result)
    
    return result

@partial(jax.jit, static_argnums=(2, 3, 4))
def _inverse_cone_product_static(u, v, n_ort, n_soc1, n_soc2):
    """Inverse cone product"""
    result = jnp.zeros_like(v)
    
    def apply_ort():
        u_ort = lax.dynamic_slice(u, [0], [n_ort])
        v_ort = lax.dynamic_slice(v, [0], [n_ort])
        ort_result = v_ort / u_ort
        return lax.dynamic_update_slice(result, ort_result, [0])
    
    result = lax.cond(n_ort > 0, apply_ort, lambda: result)
    
    def apply_soc1():
        idx_start = n_ort
        u_soc = lax.dynamic_slice(u, [idx_start], [n_soc1])
        v_soc = lax.dynamic_slice(v, [idx_start], [n_soc1])
        u0, u_tail = u_soc[0], u_soc[1:]
        v0, v_tail = v_soc[0], v_soc[1:]
        
        rho = u0**2 - jnp.dot(u_tail, u_tail)
        nu = jnp.dot(u_tail, v_tail)
        
        res0 = (u0 * v0 - nu) / rho
        res_tail = ((nu / u0 - v0) * u_tail + (rho / u0) * v_tail) / rho
        
        result_soc = result.at[idx_start].set(res0)
        tail_update = lax.dynamic_update_slice(
            lax.dynamic_slice(result, [idx_start+1], [n_soc1-1]),
            res_tail, [0]
        )
        return lax.dynamic_update_slice(result_soc, tail_update, [idx_start+1])
    
    result = lax.cond(n_soc1 > 0, apply_soc1, lambda: result)
    
    def apply_soc2():
        idx_start = n_ort + n_soc1
        u_soc = lax.dynamic_slice(u, [idx_start], [n_soc2])
        v_soc = lax.dynamic_slice(v, [idx_start], [n_soc2])
        u0, u_tail = u_soc[0], u_soc[1:]
        v0, v_tail = v_soc[0], v_soc[1:]
        
        rho = u0**2 - jnp.dot(u_tail, u_tail)
        nu = jnp.dot(u_tail, v_tail)
        
        res0 = (u0 * v0 - nu) / rho
        res_tail = ((nu / u0 - v0) * u_tail + (rho / u0) * v_tail) / rho
        
        result_soc = result.at[idx_start].set(res0)
        tail_update = lax.dynamic_update_slice(
            lax.dynamic_slice(result, [idx_start+1], [n_soc2-1]),
            res_tail, [0]
        )
        return lax.dynamic_update_slice(result_soc, tail_update, [idx_start+1])
    
    result = lax.cond(n_soc2 > 0, apply_soc2, lambda: result)
    
    return result

@jax.jit
def _soc_quad_form(x):
    """Compute quadratic form for SOC"""
    return x[0]**2 - jnp.dot(x[1:], x[1:])

@jax.jit
def _soc_NT_scaling(s_soc, z_soc):
    """Compute NT scaling matrix for SOC"""
    s_quad = _soc_quad_form(s_soc)
    z_quad = _soc_quad_form(z_soc)
    
    s_bar = s_soc / jnp.sqrt(s_quad)
    z_bar = z_soc / jnp.sqrt(z_quad)
    
    gamma = jnp.sqrt((1.0 + jnp.dot(z_bar, s_bar)) / 2.0)
    
    w_bar = jnp.zeros_like(s_bar)
    w_bar = w_bar.at[0].set((s_bar[0] + z_bar[0]) / (2.0 * gamma))
    w_bar = w_bar.at[1:].set((s_bar[1:] - z_bar[1:]) / (2.0 * gamma))
    
    n = len(s_soc)
    W = jnp.zeros((n, n))
    
    w0, w_tail = w_bar[0], w_bar[1:]
    W = W.at[0, :].set(w_bar)
    W = W.at[1:, 0].set(w_tail)
    
    b = 1.0 / (w0 + 1.0)
    W = W.at[1:, 1:].set(jnp.eye(n-1) + b * jnp.outer(w_tail, w_tail))
    
    eta = (s_quad / z_quad) ** 0.25
    
    return eta * W

@jax.jit
def _soc_linesearch(y, delta):
    """Line search for second-order cone"""
    y0, y_tail = y[0], y[1:]
    delta0, delta_tail = delta[0], delta[1:]
    
    nu = y0**2 - jnp.dot(y_tail, y_tail)
    zeta = y0 * delta0 - jnp.dot(y_tail, delta_tail)
    
    sqrt_nu = jnp.sqrt(nu)
    rho_0 = zeta / nu
    
    denominator = y0 / sqrt_nu + 1.0
    rho_tail = delta_tail / sqrt_nu - ((zeta / sqrt_nu + delta0) / denominator) * (y_tail / nu)
    
    rho_norm = jnp.linalg.norm(rho_tail)
    
    return lax.cond(
        rho_norm > jnp.abs(rho_0),
        lambda: jnp.minimum(1.0, 1.0 / (rho_norm - rho_0)),
        lambda: 1.0
    )

@partial(jax.jit, static_argnums=(2, 3, 4))
def _linesearch_static(x, dx, n_ort, n_soc1, n_soc2):
    """Compute maximum step size"""
    alpha = 1.0
    
    def ort_search():
        x_ort = lax.dynamic_slice(x, [0], [n_ort])
        dx_ort = lax.dynamic_slice(dx, [0], [n_ort])
        mask = dx_ort < 0
        ratios = jnp.where(mask, -x_ort / dx_ort, jnp.inf)
        min_ratio = jnp.min(ratios, initial=jnp.inf)
        return jnp.minimum(alpha, min_ratio)
    
    alpha = lax.cond(n_ort > 0, ort_search, lambda: alpha)
    
    def soc1_search():
        x_soc = lax.dynamic_slice(x, [n_ort], [n_soc1])
        dx_soc = lax.dynamic_slice(dx, [n_ort], [n_soc1])
        return jnp.minimum(alpha, _soc_linesearch(x_soc, dx_soc))
    
    alpha = lax.cond(n_soc1 > 0, soc1_search, lambda: alpha)
    
    def soc2_search():
        idx_start = n_ort + n_soc1
        x_soc = lax.dynamic_slice(x, [idx_start], [n_soc2])
        dx_soc = lax.dynamic_slice(dx, [idx_start], [n_soc2])
        return jnp.minimum(alpha, _soc_linesearch(x_soc, dx_soc))
    
    alpha = lax.cond(n_soc2 > 0, soc2_search, lambda: alpha)
    
    return alpha

@partial(jax.jit, static_argnums=(4, 5, 6))
def _W_mult_static(W_ort, W_soc1, W_soc2, v, n_ort, n_soc1, n_soc2):
    """Multiply by W scaling"""
    result = v.copy()
    
    def mult_ort():
        v_ort = lax.dynamic_slice(v, [0], [n_ort])
        ort_result = W_ort * v_ort
        return lax.dynamic_update_slice(result, ort_result, [0])
    
    result = lax.cond(n_ort > 0, mult_ort, lambda: result)
    
    def mult_soc1():
        v_soc = lax.dynamic_slice(v, [n_ort], [n_soc1])
        soc_result = W_soc1 @ v_soc
        return lax.dynamic_update_slice(result, soc_result, [n_ort])
    
    result = lax.cond(n_soc1 > 0, mult_soc1, lambda: result)
    
    def mult_soc2():
        idx_start = n_ort + n_soc1
        v_soc = lax.dynamic_slice(v, [idx_start], [n_soc2])
        soc_result = W_soc2 @ v_soc
        return lax.dynamic_update_slice(result, soc_result, [idx_start])
    
    result = lax.cond(n_soc2 > 0, mult_soc2, lambda: result)
    
    return result

@partial(jax.jit, static_argnums=(4, 5, 6))
def _W_solve_static(W_ort, W_soc1, W_soc2, v, n_ort, n_soc1, n_soc2):
    """Solve W*x = v"""
    result = v.copy()
    
    def solve_ort():
        v_ort = lax.dynamic_slice(v, [0], [n_ort])
        ort_result = v_ort / W_ort
        return lax.dynamic_update_slice(result, ort_result, [0])
    
    result = lax.cond(n_ort > 0, solve_ort, lambda: result)
    
    def solve_soc1():
        v_soc = lax.dynamic_slice(v, [n_ort], [n_soc1])
        soc_result = jnp.linalg.solve(W_soc1, v_soc)
        return lax.dynamic_update_slice(result, soc_result, [n_ort])
    
    result = lax.cond(n_soc1 > 0, solve_soc1, lambda: result)
    
    def solve_soc2():
        idx_start = n_ort + n_soc1
        v_soc = lax.dynamic_slice(v, [idx_start], [n_soc2])
        soc_result = jnp.linalg.solve(W_soc2, v_soc)
        return lax.dynamic_update_slice(result, soc_result, [idx_start])
    
    result = lax.cond(n_soc2 > 0, solve_soc2, lambda: result)
    
    return result

@partial(jax.jit, static_argnums=(1, 2, 3))
def _bring_to_cone_static(r, n_ort, n_soc1, n_soc2):
    """Project point to cone interior - matches Julia logic exactly"""
    alpha = -1.0
    
    def check_ort():
        r_ort = lax.dynamic_slice(r, [0], [n_ort])
        # Check if any(r_ort .<= 0)
        has_violation = jnp.any(r_ort <= 0)
        min_val = jnp.min(r_ort, initial=jnp.inf)
        return lax.cond(has_violation, 
                       lambda: jnp.maximum(alpha, -min_val), 
                       lambda: alpha)
    
    alpha = lax.cond(n_ort > 0, check_ort, lambda: alpha)
    
    def check_soc1():
        r_soc = lax.dynamic_slice(r, [n_ort], [n_soc1])
        r0 = r_soc[0]
        r_tail = r_soc[1:]
        res = r0 - jnp.linalg.norm(r_tail)
        return lax.cond(res <= 0, 
                       lambda: jnp.maximum(alpha, -res), 
                       lambda: alpha)
    
    alpha = lax.cond(n_soc1 > 0, check_soc1, lambda: alpha)
    
    def check_soc2():
        idx_start = n_ort + n_soc1
        r_soc = lax.dynamic_slice(r, [idx_start], [n_soc2])
        r0 = r_soc[0]
        r_tail = r_soc[1:]
        res = r0 - jnp.linalg.norm(r_tail)
        return lax.cond(res <= 0, 
                       lambda: jnp.maximum(alpha, -res), 
                       lambda: alpha)
    
    alpha = lax.cond(n_soc2 > 0, check_soc2, lambda: alpha)
    
    def project():
        n = n_ort + n_soc1 + n_soc2
        e = _gen_e(n, n_ort, n_soc1, n_soc2)
        return r + (1.0 + alpha) * e
    
    return lax.cond(alpha < 0, lambda: r, lambda: project())

@partial(jax.jit, static_argnums=(2, 3, 4))
def _compute_W_scalings(s, z, n_ort, n_soc1, n_soc2):
    """Compute all NT scaling matrices"""
    W_ort = jnp.zeros(n_ort)
    W_soc1 = jnp.eye(max(1, n_soc1))
    W_soc2 = jnp.eye(max(1, n_soc2))
    
    def compute_ort():
        s_ort = lax.dynamic_slice(s, [0], [n_ort])
        z_ort = lax.dynamic_slice(z, [0], [n_ort])
        return jnp.sqrt(s_ort / z_ort)
    
    W_ort = lax.cond(n_ort > 0, compute_ort, lambda: W_ort)
    
    def compute_soc1():
        s_soc = lax.dynamic_slice(s, [n_ort], [n_soc1])
        z_soc = lax.dynamic_slice(z, [n_ort], [n_soc1])
        return _soc_NT_scaling(s_soc, z_soc)
    
    W_soc1 = lax.cond(n_soc1 > 0, compute_soc1, lambda: W_soc1)
    
    def compute_soc2():
        idx_start = n_ort + n_soc1
        s_soc = lax.dynamic_slice(s, [idx_start], [n_soc2])
        z_soc = lax.dynamic_slice(z, [idx_start], [n_soc2])
        return _soc_NT_scaling(s_soc, z_soc)
    
    W_soc2 = lax.cond(n_soc2 > 0, compute_soc2, lambda: W_soc2)
    
    return W_ort, W_soc1, W_soc2

@partial(jax.jit, static_argnums=(6, 7))
def solve_socp(c, G, h, idx_ort, idx_soc1, idx_soc2, tolerance=1e-6, max_iterations=50):
    """
    Solve SOCP using primal-dual interior point method
    
    Constraints: s = h - G*x, s ∈ K (cone)
                 G'*z = -c, z ∈ K* (dual cone)
    """
    n_ort = len(idx_ort)
    n_soc1 = len(idx_soc1)
    n_soc2 = len(idx_soc2)
    
    cone_degree = n_ort + jnp.where(n_soc1 > 0, 1, 0) + jnp.where(n_soc2 > 0, 1, 0)
    
    # Initialize - CORRECTED TO MATCH JULIA
    GTG = G.T @ G
    
    # Primal initialization
    x_hat = jnp.linalg.solve(GTG, G.T @ h)
    s_tilde = G @ x_hat - h  # FIXED: was h - G @ x_hat
    s_hat = _bring_to_cone_static(s_tilde, n_ort, n_soc1, n_soc2)
    
    # Dual initialization  
    x_dual = jnp.linalg.solve(GTG, -c)
    z_tilde = G @ x_dual
    z_hat = _bring_to_cone_static(z_tilde, n_ort, n_soc1, n_soc2)
    
    # Use x_hat for primal
    x = x_hat
    s = s_hat
    z = z_hat
    
    n_total = n_ort + n_soc1 + n_soc2
    e = _gen_e(n_total, n_ort, n_soc1, n_soc2)
    
    def body_fn(i, state):
        x, s, z = state
        
        W_ort, W_soc1, W_soc2 = _compute_W_scalings(s, z, n_ort, n_soc1, n_soc2)
        
        lambda_var = _W_mult_static(W_ort, W_soc1, W_soc2, z, n_ort, n_soc1, n_soc2)
        lambda_lambda = _cone_product_static(lambda_var, lambda_var, n_ort, n_soc1, n_soc2)
        
        rx = G.T @ z + c
        rz = s + G @ x - h
        mu = jnp.dot(s, z) / cone_degree
        
        converged = mu < tolerance
        
        def compute_step():
            bx = -rx
            lambda_ds = _inverse_cone_product_static(lambda_var, -lambda_lambda, n_ort, n_soc1, n_soc2)
            
            bz_tilde = _W_solve_static(W_ort, W_soc1, W_soc2,
                                      -rz - _W_mult_static(W_ort, W_soc1, W_soc2, lambda_ds, 
                                                          n_ort, n_soc1, n_soc2),
                                      n_ort, n_soc1, n_soc2)
            
            def solve_column(col):
                return _W_solve_static(W_ort, W_soc1, W_soc2, col, n_ort, n_soc1, n_soc2)
            
            G_tilde = jax.vmap(solve_column, in_axes=1, out_axes=1)(G)
            
            GTG_scaled = G_tilde.T @ G_tilde
            dx_aff = jnp.linalg.solve(GTG_scaled, bx + G_tilde.T @ bz_tilde)
            dz_aff = _W_solve_static(W_ort, W_soc1, W_soc2, G_tilde @ dx_aff - bz_tilde,
                                    n_ort, n_soc1, n_soc2)
            ds_aff = _W_mult_static(W_ort, W_soc1, W_soc2,
                                   lambda_ds - _W_mult_static(W_ort, W_soc1, W_soc2, dz_aff,
                                                             n_ort, n_soc1, n_soc2),
                                   n_ort, n_soc1, n_soc2)
            
            alpha_aff = jnp.minimum(
                _linesearch_static(s, ds_aff, n_ort, n_soc1, n_soc2),
                _linesearch_static(z, dz_aff, n_ort, n_soc1, n_soc2)
            )
            
            rho = jnp.dot(s + alpha_aff * ds_aff, z + alpha_aff * dz_aff) / jnp.dot(s, z)
            sigma = jnp.clip(rho, 0.0, 1.0) ** 3
            
            W_ds_aff = _W_solve_static(W_ort, W_soc1, W_soc2, ds_aff, n_ort, n_soc1, n_soc2)
            W_dz_aff = _W_mult_static(W_ort, W_soc1, W_soc2, dz_aff, n_ort, n_soc1, n_soc2)
            ds = -lambda_lambda - _cone_product_static(W_ds_aff, W_dz_aff, n_ort, n_soc1, n_soc2) + sigma * mu * e
            
            lambda_ds = _inverse_cone_product_static(lambda_var, ds, n_ort, n_soc1, n_soc2)
            bz_tilde = _W_solve_static(W_ort, W_soc1, W_soc2,
                                      -rz - _W_mult_static(W_ort, W_soc1, W_soc2, lambda_ds,
                                                          n_ort, n_soc1, n_soc2),
                                      n_ort, n_soc1, n_soc2)
            
            dx = jnp.linalg.solve(GTG_scaled, bx + G_tilde.T @ bz_tilde)
            dz = _W_solve_static(W_ort, W_soc1, W_soc2, G_tilde @ dx - bz_tilde,
                                n_ort, n_soc1, n_soc2)
            ds = _W_mult_static(W_ort, W_soc1, W_soc2,
                               lambda_ds - _W_mult_static(W_ort, W_soc1, W_soc2, dz,
                                                         n_ort, n_soc1, n_soc2),
                               n_ort, n_soc1, n_soc2)
            
            alpha = jnp.minimum(1.0, 0.99 * jnp.minimum(
                _linesearch_static(s, ds, n_ort, n_soc1, n_soc2),
                _linesearch_static(z, dz, n_ort, n_soc1, n_soc2)
            ))
            
            return (x + alpha * dx, s + alpha * ds, z + alpha * dz)
        
        return lax.cond(converged, lambda: (x, s, z), lambda: compute_step())
    
    init_state = (x, s, z)
    final_state = lax.fori_loop(0, max_iterations, body_fn, init_state)
    
    return final_state