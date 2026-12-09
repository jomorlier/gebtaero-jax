"""Beams joined at nodes (rigid joints and hinges), bars between nodes and point masses at their position.

Formulas: Megson, Aircraft Structures for Engineering Students, 4th ed.: bent rod of three arms (Example 5.7), end
load on a cantilever (Example 16.5), an elastic hinge ("bending moment applied by spring = K x change in slope",
Problem P.8.1).
"""

import jax
import jax.numpy as jnp
import numpy as np

import gebtaero_jax as gx

EI, GJ = 2.0e4, 1.0e4  # N m^2
Y, AFT, DOWN = np.diag([1.0, 1.0, -1.0])[[1, 0, 2]], np.diag([-1.0, -1.0, 1.0]), np.eye(3)[[2, 0, 1]]  # rows: x_b, y_b, z_b (right-handed)


def rod(n, length, frame=Y, ei=EI, aero=gx.Aero.NONE):
    """Uniform beam of n elements along the first row of frame (rows: the section axes in frame a), same EI both ways."""
    cs = gx.CrossSection.from_isotropic(ei, ei, GJ).with_mass(0.75, 1e-4, 0.1)
    sec = gx.WingSection(1.0, 0.0, length, cs, gx.Frame(jnp.asarray(frame, dtype=float).T), n)
    return gx.Wing.from_sections([sec]).discretize(aero)


def at_node(n, node, vector):
    return jnp.zeros((n, 3)).at[node - 1].set(jnp.asarray(vector))


def test_branch_at_the_tip_is_the_chain():
    """A beam continued by a branch at its tip is the single beam: same equations and same solution."""
    chain = rod(8, 16.0, aero=gx.Aero.PETERS)
    joined = rod(5, 10.0, aero=gx.Aero.PETERS).with_branch(rod(3, 6.0, aero=gx.Aero.PETERS), 5)
    assert joined.n_dof == chain.n_dof and joined.free_nodes == (8,)
    fl = gx.FlightCondition(velocity=12.0, rho=0.0889, alpha=0.05, gravity=9.81, tip_force=jnp.array([0.0, 0.0, -2.0]),
                            node_force=at_node(8, 3, [0.0, 1.0, -4.0]))
    x, xd = (1e-2 * jnp.asarray(np.random.default_rng(k).standard_normal(chain.n_dof)) for k in (0, 1))
    np.testing.assert_allclose(gx.residual(x, xd, joined, fl), gx.residual(x, xd, chain, fl), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gx.solve_static(joined, fl, n_load_steps=3), gx.solve_static(chain, fl, n_load_steps=3), atol=1e-9)


def test_bent_rod_of_three_arms():
    """Megson Example 5.7: arms of length l along y, then aft, then down, clamped at the start, a uniform load w
    (down) on the middle arm; displacement of the free end (bending and torsion, no axial strain)."""
    n, l, w = 16, 2.0, 1.0e-2
    m = rod(n, l).with_branch(rod(n, l, AFT), n).with_branch(rod(n, l, DOWN), 2 * n)
    assert m.free_nodes == (3 * n,)
    lump = np.r_[0.5, np.ones(n - 1), 0.5] * w * l / n  # the load on the middle arm at its nodes (N)
    load = jnp.zeros((3 * n, 3)).at[n - 1 : 2 * n, 2].set(jnp.asarray(lump))
    x = gx.solve_static(m, gx.FlightCondition(node_force=load))
    u = gx.free_ends(m, x)[0, :3]
    expected = w * l**4 * np.array([1 / (6 * EI) + 1 / (2 * GJ), -1 / (2 * EI), 11 / (24 * EI) + 1 / (2 * GJ)])
    np.testing.assert_allclose(u, expected, rtol=2e-3)
    np.testing.assert_allclose(gx.node_positions(m)[-1], [-l, l, l], atol=1e-12)


def test_bar_between_two_nodes():
    """A post under a beam, braced by a bar from its foot to a node further out: the bar is internal, so the root
    carries the whole load, and the same state follows from the bar forces applied at the two nodes."""
    n, w = 8, 5.0
    m0 = rod(n, 16.0).with_branch(rod(2, 1.0, DOWN), 3)  # post at node 3, its foot is node n + 2
    m = m0.with_bar(7, None, 2.0e5, to_node=n + 2)
    fl = gx.FlightCondition(node_force=jnp.zeros((n + 2, 3)).at[:n, 2].set(-w * 2.0))
    x = gx.solve_static(m, fl, n_load_steps=4)
    force, moment, tension = gx.bar_forces(m, x)
    assert abs(float(tension[0])) > 10.0 and -gx.node_displacements(m, x)[0][n, 2] > 0.3
    np.testing.assert_allclose(np.abs(gx.root_loads(m, x)[0]), [0.0, 0.0, w * 2.0 * n], atol=1e-7)
    loads = fl.replace(node_force=fl.node_force + at_node(n + 2, 7, force[0]) - at_node(n + 2, n + 2, force[0]))
    assert jnp.linalg.norm(gx.residual(x, 0 * x, m0, loads)) < 1e-8


def test_hinge_with_a_spring():
    """A beam continued by a hinged beam (hinge axis along x, spring K): a stiff spring gives the rigid joint, and a
    small end load W turns the hinge by W b / K, which adds W b^2 / K at the end (Megson P.8.1, Example 16.5)."""
    n1, n2, a, b, W = 10, 6, 10.0, 6.0, 0.1
    fl = gx.FlightCondition(tip_force=jnp.array([0.0, 0.0, W]))
    rigid = rod(n1, a).with_branch(rod(n2, b), n1)
    x0 = gx.solve_static(rigid, fl)
    stiff = rod(n1, a).with_branch(rod(n2, b), n1, hinge_axis=[1.0, 0.0, 0.0], hinge_k=1e12)
    np.testing.assert_allclose(gx.solve_static(stiff, fl), x0, atol=1e-9)
    K = 500.0
    soft = rod(n1, a).with_branch(rod(n2, b), n1, hinge_axis=[1.0, 0.0, 0.0], hinge_k=K)
    x = gx.solve_static(soft, fl)
    np.testing.assert_allclose(np.abs(gx.hinge_angles(soft, x)[0]), W * b / K, rtol=1e-5)
    np.testing.assert_allclose(gx.tip_displacement(soft, x)[2] - gx.tip_displacement(rigid, x0)[2], W * b**2 / K, rtol=1e-5)


def test_free_hinge_held_by_a_bar():
    """A free hinge: the hinged beam is held by a vertical bar at its end and loaded at its middle, so the bar carries
    half the load (moments about the hinge) and no moment crosses the hinge."""
    n1, n2, W = 6, 4, 0.2
    m = rod(n1, 6.0).with_branch(rod(n2, 4.0), n1, hinge_axis=[1.0, 0.0, 0.0])
    m = m.with_bar(n1 + n2, [0.0, 10.0, -1.0e3], 1.0e3)
    x = gx.solve_static(m, gx.FlightCondition(node_force=at_node(n1 + n2, n1 + n2 // 2, [0.0, 0.0, W])))
    np.testing.assert_allclose(gx.bar_forces(m, x)[2][0], W / 2, rtol=1e-5)
    np.testing.assert_allclose(np.abs(gx.root_loads(m, x)[1][0]), W / 2 * 6.0, rtol=1e-5)  # the beam carries W / 2 at the hinge


def test_branch_and_hinge_gradients():
    """Derivatives through the equilibrium of a branched, hinged model against central differences."""
    def tip(p):
        m = rod(6, 6.0, ei=p["EI"]).with_branch(rod(4, 4.0, AFT), 4).with_branch(rod(3, 3.0), 6, hinge_axis=[1.0, 0.0, 0.0], hinge_k=p["K"])
        x = gx.solve_static(m, gx.FlightCondition(gravity=9.81, node_force=at_node(13, 10, [0.0, 0.0, -30.0])), n_load_steps=3)
        return jnp.sum(gx.free_ends(m, x)[:, 2])

    p = {"EI": EI, "K": 2.0e3}
    g = jax.grad(tip)(p)
    for key, h in (("EI", 1.0), ("K", 0.1)):
        pp, pm = dict(p), dict(p)
        pp[key] += h
        pm[key] -= h
        np.testing.assert_allclose(g[key], (tip(pp) - tip(pm)) / (2 * h), rtol=1e-6)


def test_point_mass_at_its_position():
    """exact=True keeps the centre of gravity of a point mass at its arclength on any mesh."""
    s, mass = 6.3, 4.0
    for n in (7, 8, 10):
        base = rod(n, 16.0)
        added = (base.with_point_mass(s, mass, exact=True).mass[:, 0, 0] - base.mass[:, 0, 0]) * base.dL  # kg per element
        mid = np.cumsum(np.asarray(base.dL)) - 0.5 * np.asarray(base.dL)
        np.testing.assert_allclose([added.sum(), added @ mid / mass], [mass, s], rtol=1e-12)
