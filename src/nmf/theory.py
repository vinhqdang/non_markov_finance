"""Closed-form quantities for the common-shock staleness model.

Everything here is derived in the paper; nothing is fitted.  Each routine is
written so that it can be checked against the exact Monte Carlo simulator in
`nmf.clocks`.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate
from scipy.special import gamma as _gamma, hyp1f1
from scipy.stats import beta as beta_dist


# ---------------------------------------------------------------------------
# Marginal undershoot law and its transform
# ---------------------------------------------------------------------------


def undershoot_law(alpha: float):
    """Law of H(t)/t for a standard alpha-stable clock: Beta(alpha, 1-alpha)."""
    return beta_dist(alpha, 1.0 - alpha)


def undershoot_laplace(c, t, alpha):
    """E[exp(-c H(t))] = 1F1(alpha; 1; -c t)."""
    return hyp1f1(alpha, 1.0, -np.asarray(c, dtype=float) * t)


def undershoot_laplace_quad(c, t, alpha):
    """Same quantity by direct quadrature of the Beta integral (independent check)."""
    f = lambda s: np.exp(-c * t * s) * beta_dist(alpha, 1.0 - alpha).pdf(s)
    val, err = integrate.quad(f, 0.0, 1.0, points=[0.0, 1.0], limit=400)
    return val, err


def levy_tail(z, alpha):
    """Tail Pibar(z) of the standard alpha-stable Levy measure."""
    return np.asarray(z, dtype=float) ** (-alpha) / _gamma(1.0 - alpha)


# ---------------------------------------------------------------------------
# Bivariate potential density at alpha = 1/2  (Theorem: closed form)
# ---------------------------------------------------------------------------


def _potential_integrand(z, s1, s2, a):
    x1 = s1 - a * z
    x2 = s2 - a * z
    den = x1 * x2 + z * (x1 + x2)
    return np.sqrt(np.maximum(z * x1 * x2, 0.0)) / den ** 2


def potential_density_half(s1, s2, a=1.0, n_gl=400):
    """u(s1, s2) for alpha = 1/2, common-shock clocks S_j = X_j + a Z.

        u = pi^{-3/2} int_0^{min(s1,s2)/a} sqrt(z x1 x2) / (x1 x2 + z(x1+x2))^2 dz

    The substitution z = (m/a)(1 - w^2) absorbs the square-root vanishing at the
    upper endpoint, after which fixed-order Gauss-Legendre is accurate.
    """
    m = min(s1, s2) / a
    w, wt = np.polynomial.legendre.leggauss(n_gl)
    w = 0.5 * (w + 1.0)                      # w in (0,1)
    wt = 0.5 * wt
    z = m * (1.0 - w ** 2)
    jac = m * 2.0 * w
    vals = _potential_integrand(z, s1, s2, a) * jac
    return float(np.pi ** -1.5 * np.sum(wt * vals))


def potential_density_half_quad(s1, s2, a=1.0):
    """Same quantity via adaptive quadrature, for cross-checking `potential_density_half`."""
    m = min(s1, s2) / a
    f = lambda z: _potential_integrand(z, s1, s2, a)
    val, err = integrate.quad(f, 0.0, m, limit=500, points=[0.0, m])
    return np.pi ** -1.5 * val, np.pi ** -1.5 * err


def potential_density_half_grid(S1, S2, a=1.0, n_gl=200):
    """Vectorized evaluation of `potential_density_half` on broadcastable arrays."""
    S1 = np.asarray(S1, dtype=float)
    S2 = np.asarray(S2, dtype=float)
    m = np.minimum(S1, S2) / a
    w, wt = np.polynomial.legendre.leggauss(n_gl)
    w = 0.5 * (w + 1.0)
    wt = 0.5 * wt
    shape = np.broadcast(S1, S2).shape
    z = m[..., None] * (1.0 - w ** 2)
    jac = m[..., None] * 2.0 * w
    x1 = S1[..., None] - a * z
    x2 = S2[..., None] - a * z
    den = x1 * x2 + z * (x1 + x2)
    vals = np.sqrt(np.maximum(z * x1 * x2, 0.0)) / den ** 2 * jac
    out = np.pi ** -1.5 * np.sum(wt * vals, axis=-1)
    return out.reshape(shape)


def potential_density_marginal_half(s, a_unused=None):
    """One-dimensional potential density of a standard 1/2-stable subordinator."""
    return 1.0 / np.sqrt(np.pi * np.asarray(s, dtype=float))


# ---------------------------------------------------------------------------
# Simultaneous-staleness atom via the compensation formula
# ---------------------------------------------------------------------------


def atom_compensation_half(t=1.0, a=1.0, n_outer=400, n_inner=400):
    """P[L_1(t) = L_2(t)] from the compensation-formula representation

        pi = int_{[0,t]^2} Pibar_{alpha_c}( (t-s1)/a1 v (t-s2)/a2 ) U(ds1, ds2),

    specialized to alpha = alpha_c = 1/2 and a1 = a2 = a, where the closed-form
    bivariate potential density of the theorem is available.

    By symmetry the integral is twice the contribution of {s1 < s2}, on which
    min(s1, s2) = s1 and the Levy tail factor is sqrt(a / (pi (t - s1))).
    The diagonal is approached from one side only, which is exactly the
    quadrature split the paper's appendix identifies as necessary.
    """
    # outer variable: s1 = t(1 - v^2) absorbs the (t - s1)^{-1/2} endpoint
    v, wv = np.polynomial.legendre.leggauss(n_outer)
    v = 0.5 * (v + 1.0)
    wv = 0.5 * wv
    s1 = t * (1.0 - v ** 2)
    jac1 = t * 2.0 * v
    weight = np.sqrt(a / np.pi) / np.sqrt(np.maximum(t - s1, 1e-300))

    # inner variable: s2 in (s1, t); the log singularity at s2 = s1 is absorbed
    # by s2 = s1 + (t - s1) * y^2 (clustering nodes at the diagonal).
    y, wy = np.polynomial.legendre.leggauss(n_inner)
    y = 0.5 * (y + 1.0)
    wy = 0.5 * wy

    s2 = s1[:, None] + (t - s1)[:, None] * y ** 2
    jac2 = (t - s1)[:, None] * 2.0 * y
    u = potential_density_half_grid(np.broadcast_to(s1[:, None], s2.shape), s2, a=a)
    inner = np.sum(wy * u * jac2, axis=1)

    return float(2.0 * np.sum(wv * weight * inner * jac1))


# ---------------------------------------------------------------------------
# Short-horizon correlation (Proposition)
# ---------------------------------------------------------------------------


def rho_zero(a_i, a_h, sigma_i, sigma_h, alpha_i, alpha_h, alpha_c):
    """rho_{ih}(0+) = a_i a_h alpha_c / sqrt((s_i^2 al_i + a_i^2 al_c)(s_h^2 al_h + a_h^2 al_c))."""
    num = a_i * a_h * alpha_c
    den = np.sqrt(
        (sigma_i ** 2 * alpha_i + a_i ** 2 * alpha_c)
        * (sigma_h ** 2 * alpha_h + a_h ** 2 * alpha_c)
    )
    return num / den


# ---------------------------------------------------------------------------
# Asynchronous sampling: staleness attenuation (alpha = 1/2)
# ---------------------------------------------------------------------------
#
# With H_j = H_j(1) the undershoot of clock j at level 1 (H_j(0) = 0), the
# long-horizon attenuation is eta_inf = E[min(H_1, H_2)] / alpha.  Since
# P(H_j <= s) = F(s) for every j, with F the Beta(alpha, 1-alpha) cdf,
#
#     eta_inf = (2 alpha - 1 + int_0^1 G(s) ds) / alpha,   G(s) = P[H_1 <= s, H_2 <= s].


def _gl_unit(n):
    """Gauss-Legendre nodes and weights on (0, 1)."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _arcsine_cdf(z):
    """cdf of Beta(1/2, 1/2): the marginal law of H_j(1) at alpha = 1/2."""
    return beta_dist(0.5, 0.5).cdf(np.clip(z, 0.0, 1.0))


def independent_undershoot_cdf_half(s):
    """G(s) = F(s)^2: the joint cdf for independent clocks (a = 0)."""
    return _arcsine_cdf(s) ** 2


def independent_eta_inf(alpha):
    """(2 alpha - 1 + int_0^1 F(s)^2 ds)/alpha for independent clocks, by quadrature."""
    F = beta_dist(alpha, 1.0 - alpha).cdf
    val, _ = integrate.quad(lambda s: F(s) ** 2, 0.0, 1.0, limit=400)
    return (2.0 * alpha - 1.0 + val) / alpha


def joint_undershoot_cdf_half(s, a, n_outer=120, n_inner=120, n_z=60, n_pot=80):
    """G(s) = P[H_1(1) <= s, H_2(1) <= s] for S_j = X_j + a Z at alpha = 1/2, a > 0.

        G(s) = int int_{[0,s]^2} u(x,y) [ Pibar((1-min(x,y))/a) + lead(x,y) + lead(y,x) ] dx dy,

        lead(x,y) = Pibar(1-x) F((s-y)/(1-y))
                    + int_{(1-x)/a}^{(s-y)/a} pi(z) F((s-y-a z)/(1-y-a z)) dz,

    where u is the bivariate potential density (`potential_density_half_grid`),
    Pibar(z) = z^{-1/2}/sqrt(pi), pi(z) = (1/2)/sqrt(pi) z^{-3/2}, and F is the
    arcsine cdf.  The square [0,s]^2 is split into {x < y} and its mirror image;
    on each, y = s v^2 and x = y (1 - w^2) absorb the endpoint singularities.
    The z-integral of lead() is empty (zero) whenever (s-y)/a <= (1-x)/a.
    """
    if a <= 0:
        raise ValueError("a must be positive; use independent_undershoot_cdf_half for a = 0")
    s = float(s)
    if s <= 0.0:
        return 0.0
    if s >= 1.0:
        return 1.0

    v, wv = _gl_unit(n_outer)
    w, ww = _gl_unit(n_inner)
    q, wq = _gl_unit(n_z)

    y1 = s * v ** 2                                    # y in (0, s)
    y = np.broadcast_to(y1[:, None], (n_outer, n_inner))
    x = y * (1.0 - w[None, :] ** 2)                    # x in (0, y)
    weight = (2.0 * s * v * wv)[:, None] * y * (2.0 * w * ww)[None, :]

    def pibar(z):
        return levy_tail(z, 0.5)

    def pi_density(z):
        return 0.5 / np.sqrt(np.pi) * z ** -1.5

    def lead(xa, yb):
        # clock 1 is stale at xa and crosses level 1 without a common jump; the
        # other clock (at yb) must then avoid (s, 1] ...
        t1 = pibar(1.0 - xa) * _arcsine_cdf((s - yb) / (1.0 - yb))
        lo = (1.0 - xa) / a
        length = np.maximum((s - yb) / a - lo, 0.0)
        z = lo[..., None] + length[..., None] * q
        yp = yb[..., None] + a * z
        den = 1.0 - yp
        den = np.where(den > 0.0, den, 1.0)           # only reached with length == 0
        inner = _arcsine_cdf((s - yp) / den)
        t2 = np.sum(wq * pi_density(z) * inner, axis=-1) * length
        return t1 + t2

    total = 0.0
    for xi, yh in ((x, y), (y, x)):
        u = potential_density_half_grid(xi, yh, a=a, n_gl=n_pot)
        same = pibar((1.0 - np.minimum(xi, yh)) / a)
        total += float(np.sum(weight * u * (same + lead(xi, yh) + lead(yh, xi))))
    return total


def eta_inf_half(a, n_s=200, **kw):
    """eta_inf for S_j = X_j + a Z at alpha = 1/2 (a = 0 gives 1 - 4/pi^2).

    Integrates G over s = 1 - v^2, which removes the sqrt(1-s) endpoint behaviour.
    """
    alpha = 0.5
    if a == 0:
        return independent_eta_inf(alpha)
    v, wv = _gl_unit(n_s)
    s = 1.0 - v ** 2
    jac = 2.0 * v * wv
    G = np.array([joint_undershoot_cdf_half(si, a, **kw) for si in s])
    return float((2.0 * alpha - 1.0 + np.sum(jac * G)) / alpha)
