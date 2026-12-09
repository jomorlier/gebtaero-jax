"""Loads at both ends of every element against statics.

Statics of the loads beyond a section (Megson, Aircraft Structures for Engineering Students, 4th ed., Example 16.5 for a
tip load, Example 16.6 for a uniform load, Example 5.7 for a rod of three arms). Small loads, so the deformed shape is
close to the undeformed one.
"""

import jax.numpy as jnp
import numpy as np

import gebtaero_jax as gx
from gebtaero_jax.beam import split_state
from gebtaero_jax.rotations import rotation_rodrigues

EI, GJ, SPAN, N = 2.0e4, 1.0e4, 16.0, 8                            # N m^2, N m^2, m, elements
Y, AFT, DOWN = np.diag([1.0, 1.0, -1.0])[[1, 0, 2]], np.diag([-1.0, -1.0, 1.0]), np.eye(3)[[2, 0, 1]]   # section axes (rows)


def rod(n, length, frame=Y):
    cs = gx.CrossSection.from_isotropic(EI, EI, GJ).with_mass(0.75, 1e-4, 0.1)
    section = gx.WingSection(1.0, 0.0, length, cs, gx.Frame(jnp.asarray(frame, dtype=float).T), n)
    return gx.Wing.from_sections([section]).discretize(gx.Aero.NONE)


def ends(n, length):
    s = np.arange(n) * length / n
    return s, s + length / n                                       # arclength of the start and the end of each element


def test_tip_load():
    """End load W: shear W and bending W (L - s) at both ends of every element."""
    W, m = 1e-3, rod(N, SPAN)
    fl = gx.FlightCondition(tip_force=jnp.array([0.0, 0.0, W]))
    x = gx.solve_static(m, fl)
    start, end = (np.asarray(v) for v in gx.element_end_loads(m, x, fl))
    for loads, s in zip((start, end), ends(N, SPAN)):
        np.testing.assert_allclose(np.abs(loads[:, 2]), W, rtol=1e-6)
        np.testing.assert_allclose(np.abs(loads[:, 4]), W * (SPAN - s), rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(loads[:, [0, 1, 3, 5]], 0.0, atol=1e-8)


def test_uniform_load():
    """Uniform load w: bending w (L - s)^2 / 2 at both ends of every element."""
    w, m = 1e-3, rod(N, SPAN)
    fl = gx.FlightCondition(dist_force=jnp.array([0.0, 0.0, w]))
    x = gx.solve_static(m, fl)
    start, end = (np.asarray(v) for v in gx.element_end_loads(m, x, fl))
    for loads, s in zip((start, end), ends(N, SPAN)):
        np.testing.assert_allclose(np.abs(loads[:, 4]), w * (SPAN - s) ** 2 / 2, rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(np.abs(loads[:, 2]), w * (SPAN - s), rtol=1e-5, atol=1e-12)


def test_balance_at_every_node():
    """Large deflection with node loads and a bar: at every node the incoming end equals the outgoing start plus the
    node load (frame a), and the first start equals the root reaction."""
    m = rod(N, SPAN).with_bar(5, [0.0, 0.0, 0.8], 2.0e4)
    load = jnp.zeros((N, 3)).at[2, 2].set(-30.0).at[6, 0].set(5.0)
    fl = gx.FlightCondition(dist_force=jnp.array([0.0, 0.0, -5.0]), node_force=load, node_moment=jnp.zeros((N, 3)).at[3, 1].set(20.0))
    x = gx.solve_static(m, fl, n_load_steps=4)
    assert -gx.tip_displacement(m, x)[2] > 0.5                       # metres, not a small deflection
    E = split_state(m, x)[1]
    C = np.array([np.asarray(rotation_rodrigues(e[3:6]) @ cab) for e, cab in zip(E, m.Cab)])
    start, end = (np.asarray(v) for v in gx.element_end_loads(m, x, fl))
    glob = lambda c, v: np.r_[c @ v[:3], c @ v[3:]]                  # noqa: E731
    bar = np.zeros((N, 6))
    force, moment, _ = gx.bar_forces(m, x)
    bar[4] = np.r_[force[0], moment[0]]
    node = np.c_[np.asarray(load), np.asarray(fl.node_moment)] + bar  # loads on nodes 1 .. N
    for e in range(N - 1):
        np.testing.assert_allclose(glob(C[e], end[e]), glob(C[e + 1], start[e + 1]) + node[e], atol=1e-8)
    F, M = (np.asarray(v) for v in gx.root_loads(m, x))
    np.testing.assert_allclose(np.abs(glob(C[0], start[0])), np.abs(np.r_[F, M]), rtol=1e-9, atol=1e-9)


def test_rod_of_three_arms():
    """Megson Example 5.7 geometry (arms along y, then aft, then down, length l), a small load P down at the free end:
    the first arm carries torsion P l and bending P (l - s); the second, bending P (l - s) and no torsion; the third,
    axial P and no moment."""
    n, l, P = 6, 2.0, 1e-3
    m = rod(n, l).with_branch(rod(n, l, AFT), n).with_branch(rod(n, l, DOWN), 2 * n)
    fl = gx.FlightCondition(node_force=jnp.zeros((3 * n, 3)).at[-1, 2].set(P))
    x = gx.solve_static(m, fl)
    start, end = (np.asarray(v) for v in gx.element_end_loads(m, x, fl))
    for loads, s in zip((start, end), ends(n, l)):
        ab, bc, cd = loads[:n], loads[n:2 * n], loads[2 * n:]
        np.testing.assert_allclose(np.abs(ab[:, 3]), P * l, rtol=1e-4)
        np.testing.assert_allclose(np.hypot(ab[:, 4], ab[:, 5]), P * (l - s), rtol=1e-4, atol=1e-8)
        np.testing.assert_allclose(np.abs(bc[:, 3]), 0.0, atol=1e-8)
        np.testing.assert_allclose(np.hypot(bc[:, 4], bc[:, 5]), P * (l - s), rtol=1e-4, atol=1e-8)
        np.testing.assert_allclose(np.abs(cd[:, 0]), P, rtol=1e-4)
        np.testing.assert_allclose(cd[:, 3:], 0.0, atol=1e-8)
