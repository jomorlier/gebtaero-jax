"""Loads at the nodes and pin-ended bars to fixed points, against beam theory.

Formulas: Megson, Aircraft Structures for Engineering Students, 4th ed.: bending curvature (Eq. 16.32), cantilever
with an end load (Example 16.5), cantilever with a uniform load (Example 16.6), twist rate T = GJ dtheta/dz (Eq. 3.12),
bar stiffness AE/L (Eq. 6.20), one redundant support by the flexibility method (Sec. 5.6). The elements have a
constant curvature, so a deflection under a point load carries a relative error of 1 / (4 n^2) with n elements
inboard of the load.
"""

import jax
import jax.numpy as jnp
import numpy as np

import gebtaero_jax as gx

EI, GJ, SPAN = 2.0e4, 1.0e4, 16.0  # N m^2, N m^2, m


def beam(n, ei=EI):
    cs = gx.CrossSection.from_isotropic(ei, 0.0, GJ).with_mass(0.75, 1e-4, 0.1)
    return gx.straight_wing(cs, SPAN, 1.0, 0.0, n, aero=gx.Aero.NONE)


def at_node(n, node, vector):
    return jnp.zeros((n, 3)).at[node - 1].set(jnp.asarray(vector))


def test_force_at_a_node():
    """Small load W (z_a points down): end load on the length a, then a straight outboard part (Example 16.5)."""
    W = 0.1
    err = []
    for n, node in ((8, 5), (80, 50)):
        m, a = beam(n), node * SPAN / n
        x = gx.solve_static(m, gx.FlightCondition(node_force=at_node(n, node, [0.0, 0.0, W])))
        u, _ = gx.node_displacements(m, x)
        v_a, slope = W * a**3 / (3 * EI), W * a**2 / (2 * EI)
        err.append(1 - float(u[node, 2]) / v_a)
        np.testing.assert_allclose(u[-1, 2] - u[node, 2], slope * (SPAN - a), rtol=1e-6)
        F, M = gx.root_loads(m, x)  # the force and the moment carried at the root
        np.testing.assert_allclose(np.abs(F[2]), W, rtol=1e-9)
        np.testing.assert_allclose(np.abs(M[0]), W * a, rtol=1e-6)
    np.testing.assert_allclose(err, [1 / (4 * 5**2), 1 / (4 * 50**2)], rtol=1e-3)


def test_moment_at_a_node():
    """Small torque about the beam axis (Eq. 3.12) and small bending moment (Eq. 16.32) at a node."""
    n, node, T = 8, 5, 0.1
    m, a = beam(n), 5 * SPAN / 8
    x = gx.solve_static(m, gx.FlightCondition(node_moment=at_node(n, node, [0.0, T, 0.0])))
    np.testing.assert_allclose(np.abs(gx.tip_twist(m, x)), T * a / GJ, rtol=1e-6)  # no twist outboard of the node
    np.testing.assert_allclose(np.abs(gx.root_loads(m, x)[1][1]), T, rtol=1e-9)
    x = gx.solve_static(m, gx.FlightCondition(node_moment=at_node(n, node, [T, 0.0, 0.0])))
    u, _ = gx.node_displacements(m, x)
    np.testing.assert_allclose(np.abs(u[node, 2]), T * a**2 / (2 * EI), rtol=1e-6)
    np.testing.assert_allclose(np.abs(u[-1, 2] - u[node, 2]), T * a / EI * (SPAN - a), rtol=1e-6)


def test_tip_row_is_the_tip_load():
    m, load = beam(8), jnp.array([0.0, 0.0, -3.0])
    x_tip = gx.solve_static(m, gx.FlightCondition(tip_force=load), n_load_steps=3)
    x_row = gx.solve_static(m, gx.FlightCondition(node_force=at_node(8, 8, load)), n_load_steps=3)
    np.testing.assert_allclose(x_row, x_tip, atol=1e-10)


def test_bar_as_a_vertical_spring():
    """Uniform load w on a cantilever propped by a vertical bar of stiffness k at a (Sec. 5.6 with Examples 16.5, 16.6)."""
    n, node, w, k, depth = 80, 50, 0.02, 40.0, 1.0e3  # -, -, N/m, N/m, m (a long bar keeps its line vertical)
    a = node * SPAN / n
    m = beam(n).with_bar(node, [0.0, a, depth], k)
    x = gx.solve_static(m, gx.FlightCondition(dist_force=jnp.array([0.0, 0.0, -w])))  # up: the bar is in tension
    v_free = w * (6 * SPAN**2 * a**2 - 4 * SPAN * a**3 + a**4) / (24 * EI)  # at a without the bar (Example 16.6)
    reaction = v_free / (a**3 / (3 * EI) + 1 / k)
    force, moment, tension = gx.bar_forces(m, x)
    u, _ = gx.node_displacements(m, x)
    np.testing.assert_allclose(tension[0], reaction, rtol=3e-4)
    np.testing.assert_allclose(-u[node, 2], reaction / k, rtol=3e-4)
    np.testing.assert_allclose(force[0, 2], tension[0], rtol=1e-6)  # pulls the node down
    np.testing.assert_allclose(moment, 0.0, atol=1e-12)  # carried at the node itself


def test_two_bars_one_off_the_axis():
    """Large deflection with two inclined bars, one attached ahead of the beam axis: the root and the bars carry the
    whole load, and the same state follows from the bar loads applied as node forces and moments."""
    n, w = 8, 5.0
    flight = gx.FlightCondition(dist_force=jnp.array([0.0, 0.0, -w]))
    m0 = beam(n)
    m = m0.with_bar(5, [0.0, 0.0, 0.8], 2.0e4).with_bar(3, [0.3, 0.0, 0.8], 5.0e3, attach=[0.4, 3 * SPAN / n, 0.0])
    x = gx.solve_static(m, flight, n_load_steps=4)
    assert -gx.tip_displacement(m, x)[2] > 0.5  # metres, not a small deflection
    force, moment, tension = gx.bar_forces(m, x)
    assert np.all(np.asarray(tension) > 0) and np.linalg.norm(moment[1]) > 1.0 and np.linalg.norm(moment[0]) < 1e-12
    F, _ = gx.root_loads(m, x)
    np.testing.assert_allclose(np.abs(F), np.abs(jnp.array([0.0, 0.0, -w * SPAN]) + force.sum(0)), rtol=1e-8, atol=1e-8)
    loads = flight.replace(node_force=at_node(n, 5, force[0]) + at_node(n, 3, force[1]),
                           node_moment=at_node(n, 5, moment[0]) + at_node(n, 3, moment[1]))
    np.testing.assert_allclose(gx.solve_static(m0, loads, x0=x), x, atol=1e-8)
    assert jnp.linalg.norm(gx.residual(x, 0 * x, m0, loads)) < 1e-8


def test_bar_gradient():
    """Derivatives through the equilibrium with a bar against central differences."""
    n, node, w = 8, 5, 5.0

    def tip(p):
        m = beam(n, p["EI"]).with_bar(node, jnp.array([0.0, 0.0, p["depth"]]), p["k"])
        x = gx.solve_static(m, gx.FlightCondition(dist_force=jnp.array([0.0, 0.0, -w])), n_load_steps=4)
        return gx.tip_displacement(m, x)[2]

    p = {"EI": EI, "k": 2.0e4, "depth": 0.8}
    g = jax.grad(tip)(p)
    for key, h in (("EI", 1.0), ("k", 1.0), ("depth", 1e-5)):
        pp, pm = dict(p), dict(p)
        pp[key] += h
        pm[key] -= h
        np.testing.assert_allclose(g[key], (tip(pp) - tip(pm)) / (2 * h), rtol=1e-6)


def test_gravity_axis():
    """Weight along a unit direction of frame a: the root carries mass x g along it; the default is z_a."""
    m, g, axis = beam(8), 0.5, jnp.array([0.6, 0.0, 0.8])
    x = gx.solve_static(m, gx.FlightCondition(gravity=g, gravity_axis=axis), n_load_steps=2)
    np.testing.assert_allclose(np.abs(gx.root_loads(m, x)[0]), 0.75 * SPAN * g * np.abs(axis), rtol=1e-9, atol=1e-9)
    down = gx.solve_static(m, gx.FlightCondition(gravity=g, gravity_axis=jnp.array([0.0, 0.0, 1.0])))
    np.testing.assert_allclose(gx.solve_static(m, gx.FlightCondition(gravity=g)), down, atol=1e-12)


def test_strip_along_the_flow():
    """A strip whose axis lies along the flow has no lift direction: no aerodynamic load and a finite Jacobian."""
    cs = gx.CrossSection.from_isotropic(EI, 0.0, GJ).with_mass(0.75, 1e-4, 0.1)
    aft = gx.Frame(jnp.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))  # x_b aft, y_b down, z_b right
    m = gx.Wing.from_sections([gx.WingSection(1.0, 0.0, 4.0, cs, aft, 4)]).discretize(gx.Aero.STEADY)
    flow, still = (gx.FlightCondition(velocity=30.0, rho=rho, gravity=0.5) for rho in (1.225, 0.0))
    x = gx.solve_static(m, flow)
    assert bool(jnp.all(jnp.isfinite(jax.jacfwd(gx.residual)(x, 0 * x, m, flow))))
    np.testing.assert_allclose(x, gx.solve_static(m, still), atol=1e-10)
