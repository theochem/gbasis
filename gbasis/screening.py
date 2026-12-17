"""1 and 2-index screening functions"""

from functools import lru_cache
import numpy as np
from scipy.special import lambertw
from gbasis.utils import factorial2


def _max_cartesian_norm_factor(alpha, angm):
    r"""Return the maximum 3D Cartesian primitive normalization constant for angular momentum ``angm``.

    For a Cartesian primitive with exponent :math:`\alpha` and angular momentum components
    :math:`(a_x, a_y, a_z)` summing to :math:`\ell`, the 3D normalization constant is

    .. math::

        N(\alpha, \mathbf{a}) = \left(\frac{2\alpha}{\pi}\right)^{\frac{3}{4}}
            \frac{(4\alpha)^{\frac{\ell}{2}}}{\sqrt{(2a_x - 1)!! (2a_y - 1)!! (2a_z - 1)!!}}.

    The denominator is minimized when :math:`a_x, a_y, a_z` are distributed as evenly as possible.
    """
    q, r = divmod(angm, 3)
    denom = (factorial2(2 * q - 1) ** (3 - r)) * (factorial2(2 * q + 1) ** r)
    return (2 * alpha / np.pi) ** 0.75 * (4 * alpha) ** (angm / 2) / np.sqrt(denom)


def _deriv_poly_coeffs_1d(angm_1d, deriv_1d):
    """Return polynomial coefficients ``Q`` (increasing powers) for ``d^p/du^p (u^a exp(-u^2))``."""
    coeffs = np.zeros(angm_1d + 1, dtype=float)
    coeffs[angm_1d] = 1.0
    for _ in range(deriv_1d):
        next_coeffs = np.zeros(len(coeffs) + 1, dtype=float)
        if len(coeffs) > 1:
            next_coeffs[:-2] += coeffs[1:] * np.arange(1, len(coeffs), dtype=float)
        next_coeffs[1:] += -2.0 * coeffs
        coeffs = next_coeffs
    return coeffs


def _max_deriv_factor_1d(angm_1d, deriv_1d):
    """Return ``sup_u |d^p/du^p (u^a exp(-u^2))|``."""
    q = _deriv_poly_coeffs_1d(angm_1d, deriv_1d)
    q_deriv = _deriv_poly_coeffs_1d(angm_1d, deriv_1d + 1)
    roots = np.polynomial.polynomial.polyroots(q_deriv)
    real_roots = roots[np.abs(roots.imag) < 1e-12].real
    pts = np.concatenate(([0.0], real_roots))
    vals = np.abs(np.polynomial.polynomial.polyval(pts, q)) * np.exp(-(pts**2))
    return float(np.max(vals))


def _compositions_3d(total):
    """Yield all 3-tuples of non-negative integers summing to ``total``."""
    for x in range(total + 1):
        for y in range(total - x + 1):
            yield (x, y, total - x - y)


@lru_cache(maxsize=None)
def _max_deriv_factor_3d(angm, deriv_order):
    """Return ``max_{a, d} prod_i sup_u |d^{d_i}/du^{d_i} (u^{a_i} exp(-u^2))|``."""
    max_1d = {
        (a, d): _max_deriv_factor_1d(a, d)
        for a in range(angm + 1)
        for d in range(deriv_order + 1)
    }
    best = 0.0
    for ax, ay, az in _compositions_3d(angm):
        for dx, dy, dz in _compositions_3d(deriv_order):
            val = max_1d[(ax, dx)] * max_1d[(ay, dy)] * max_1d[(az, dz)]
            if val > best:
                best = val
    return best


@lru_cache(maxsize=None)
def _poly_abs_bound_3d(angm, deriv_order):
    """Return the coefficient sum bound for ``|d^k (x^ax y^ay z^az exp(-r^2))|`` for ``r >= 1``."""
    if deriv_order == 0:
        return 1.0
    abs_sum_1d = {
        (a, d): float(np.sum(np.abs(_deriv_poly_coeffs_1d(a, d))))
        for a in range(angm + 1)
        for d in range(deriv_order + 1)
    }
    best = 0.0
    for ax, ay, az in _compositions_3d(angm):
        for dx, dy, dz in _compositions_3d(deriv_order):
            val = abs_sum_1d[(ax, dx)] * abs_sum_1d[(ay, dy)] * abs_sum_1d[(az, dz)]
            if val > best:
                best = val
    return best


def is_two_index_overlap_screened(contractions_one, contractions_two, tol_screen):
    r"""Return True if the integral should be screened.

    .. math::
           d_{A_s;B_t} > \sqrt{-\frac{\alpha_{ min(\alpha_{s,A})} +
           \alpha_{ min(\alpha_{t,B})} }{ \alpha_{ min(\alpha_{s,A})}
            \alpha_{ min(\alpha_{t,B})} } \ln \varepsilon }

    where :math:`d` is the cut-off distance at which shells do not interact with each other.
    :math:`A` and `B` are the atoms each contraction are respectively centered on.
    :math: `\alpha` is the gaussian exponent
    :math: `s` and `t` index primitive Gaussian shells centered on atom `A` and `B` respectively.

    Parameters
    ----------
    contractions_one : GeneralizedContractionShell
        Contracted Cartesian Gaussians (of the same shell) associated with the first index of
        the integral.
    contractions_two : GeneralizedContractionShell
        Contracted Cartesian Gaussians (of the same shell) associated with the second index of
        the integral.
    tol_screen : float, optional
        The tolerance used for screening two-index integrals. The `tol_screen` is combined with the
        minimum contraction exponents to compute a cutoff which is compared to the distance between
        the contraction centers to decide whether the integral should be set to zero.

    Returns
    -------
    value : `bool`
        If integral should be screened, return `True`
    """

    # calculate distance cutoff
    alpha_a = min(contractions_one.exps)
    alpha_b = min(contractions_two.exps)
    r_12 = contractions_two.coord - contractions_one.coord
    cutoff = np.sqrt(-(alpha_a + alpha_b) / (alpha_a * alpha_b) * np.log(tol_screen))
    # integrals are screened if centers are further apart than the cutoff
    return np.linalg.norm(r_12) > cutoff


def get_points_mask_for_contraction(contractions, points, deriv_order, tol_screen):
    r"""Return a boolean mask indicating which points should be screened for a contraction shell

    A point is considered screened if it lies farther from the contraction center than a cutoff
    radius computed from the contraction parameters and the screening tolerance
    (see :func:`compute_primitive_cutoff_radius`).

    Parameters
    ----------
    contractions : GeneralizedContractionShell
        Contracted Cartesian Gaussians (of the same shell) for which the mask is computed.
    points : np.ndarray of shape (N, 3)
        Cartesian coordinates of the points in space (in atomic units) where the
        basis functions are evaluated. Rows correspond to points; columns
        correspond to the :math:`x`, :math:`y`, and :math:`z` components.
    deriv_order : int
        Total order of the Cartesian derivative to consider (0 for the function itself).
    tol_screen : float
        Screening tolerance for excluding points. This value, together with the
        minimum contraction parameters, determines a cutoff distance. Points
        farther than the cutoff are excluded from contraction evaluation.

    Returns
    -------
    np.ndarray of bool, shape (N,)
        Boolean mask where `False` marks points to be screened out.
    """
    angm = contractions.angmom
    # reshape exponents for broadcasting
    exps = contractions.exps[:, np.newaxis]  # shape (K, 1)
    # use absolute value (indicating magnitude) of primitive contributions
    coeffs = np.abs(contractions.coeffs)  # shape (K, M)

    # compute cutoff radius for all primitives in all contractions
    r_cuts = compute_primitive_cutoff_radius(coeffs, exps, angm, deriv_order, tol_screen)

    # pick the maximum radius over all primitives and contractions
    cutoff_radius = np.max(r_cuts)

    # screen out points beyond the cutoff radius
    points_r = np.linalg.norm(points - contractions.coord, axis=1)
    return points_r <= cutoff_radius


def compute_primitive_cutoff_radius(c, alpha, angm, deriv_order, tol_screen):
    r"""Compute the cutoff radius for a primitive Gaussian or its derivatives.

    The cutoff radius is the maximum distance from the center of the primitive Gaussian at which
    the radial bound of the function or its Cartesian derivative remains above a given tolerance
    :math:`\epsilon`. This radius is computed by solving the equation:

    .. math::

        r^{2(\ell + k)} \chi(r)^2 = \epsilon^2

    where :math:`\chi(r)` is the radial part of the primitive Gaussian, defined as:

    .. math::

        \chi(r) = c \, n \, e^{-\alpha r^2}

    Here, :math:`c` is the coefficient of the primitive Gaussian, :math:`\alpha` is its exponent,
    :math:`\ell` is the angular momentum quantum number, :math:`k` is the total order of the
    derivative (0 for the function itself), and :math:`n` is the normalization factor given by:

    .. math::

        n = \left( \frac{2 \alpha}{\pi} \right)^{\frac{1}{4}}
            \frac{(4 \alpha)^{\frac{\ell}{2}}}{\sqrt{(2\ell + 1)!!}}

    The radial bound accounts for the 3D Cartesian normalization and polynomial factors
    arising from derivatives:

    .. math::

        n = \left( \frac{2 \alpha}{\pi} \right)^{\frac{3}{4}}
            \frac{(4 \alpha)^{\frac{\ell}{2}}}{\sqrt{(2q - 1)!!^{3-r} (2q + 1)!!^r}},
        \quad \ell = 3q + r, \; 0 \le r < 3

    Parameters
    ----------
    c : float or np.ndarray
        Coefficient of the primitive Gaussian.
    alpha : float or np.ndarray
        Exponent :math:`\alpha` of the primitive Gaussian.
    angm : int
        Angular momentum quantum number :math:`\ell` of the primitive Gaussian.
    deriv_order : int
        Total order :math:`k` of the Cartesian derivative to consider (0 for the function itself).
    tol_screen : float
        Radial bound tolerance :math:`\epsilon` for computing the cutoff radius.

    Returns
    -------
    float or np.ndarray
        The cutoff radius at which the radial bound of the Gaussian (or its derivative) drops below
        the specified tolerance.
    """
    upper_bound = compute_primitive_upper_bound(c, alpha, angm, deriv_order)
    n = _max_cartesian_norm_factor(alpha, angm)
    poly_bound = _poly_abs_bound_3d(angm, deriv_order)
    amp = np.abs(c) * n * (alpha ** ((deriv_order - angm) / 2)) * poly_bound

    eff_angm = angm + deriv_order
    # Avoid division by zero or invalid logs when the primitive is already below tol_screen
    safe_amp = np.where(upper_bound > tol_screen, amp, 1.0)

    if eff_angm == 0:
        rho = np.where(
            upper_bound > tol_screen,
            np.sqrt(np.maximum(0.0, -np.log(tol_screen / safe_amp))),
            0.0,
        )
    else:
        lambert_input = -(2.0 / eff_angm) * (tol_screen / safe_amp) ** (2.0 / eff_angm)
        # Clamp input to [-1/e, 0) in case tol_screen is near the polynomial-bound peak
        lambert_input = np.maximum(lambert_input, -np.exp(-1.0))
        rho = np.sqrt(-(eff_angm / 2.0) * lambertw(lambert_input, k=-1).real)
        if deriv_order > 0:
            # Polynomial-sum bound applies for rho = sqrt(alpha) * r >= 1
            rho = np.maximum(rho, 1.0)
        rho = np.where(upper_bound > tol_screen, rho, 0.0)

    r_cut = rho / np.sqrt(alpha)
    if np.ndim(c) == 0 and np.ndim(alpha) == 0:
        return float(r_cut)
    return r_cut


def compute_contraction_upper_bound(contractions, deriv_order):
    r"""Compute an upper bound for a contraction or its derivatives for any point.

    The upper bound for a contraction or its Cartesian derivative at any point is given by the
    sum of the upper bounds of its constituent primitive Gaussians or their derivatives (see
    :func:`compute_primitive_upper_bound`).

    Parameters
    ----------
    contractions : GeneralizedContractionShell
        Contracted Cartesian Gaussians (of the same shell) for which the upper bound is computed.
    deriv_order : int
        Total order of the Cartesian derivative to consider (0 for the function itself).

    Returns
    -------
    float
        An upper bound for the absolute value of the contraction or its derivative at any point.
    """
    angm = contractions.angmom
    # reshape exponents for broadcasting
    exps = contractions.exps[:, np.newaxis]  # shape (K, 1)
    # use absolute value (indicating magnitude) of primitive contributions
    coeffs = np.abs(contractions.coeffs)  # shape (K, M)

    upper_bounds = compute_primitive_upper_bound(coeffs, exps, angm, deriv_order)

    return float(np.sum(upper_bounds))


# Backwards-compatible alias for the original misspelled name
compute_contraction_upper_bond = compute_contraction_upper_bound


def compute_primitive_upper_bound(c, alpha, angm, deriv_order):
    r"""Compute an upper bound for a 3D Cartesian primitive Gaussian or its derivatives at any point.

    For a 3D Cartesian primitive with exponent :math:`\alpha`, angular momentum :math:`\ell`, and
    Cartesian derivative order :math:`k`, the exact supremum over :math:`\mathbb{R}^3` scales as

    .. math::

        \sup_{\mathbf{r} \in \mathbb{R}^3} |c \, \partial^{\mathbf{d}} \phi_{\mathbf{a}}(\mathbf{r})|
        \le |c| \, n \, \alpha^{\frac{k - \ell}{2}} \, M(\ell, k),

    where :math:`n` is the maximum 3D Cartesian normalization constant in the shell and
    :math:`M(\ell, k)` is the maximum dimensionless 3D derivative factor.

    Parameters
    ----------
    c : float or np.ndarray
        Coefficient of the primitive Gaussian.
    alpha : float or np.ndarray
        Exponent :math:`\alpha` of the primitive Gaussian.
    angm : int
        Angular momentum quantum number :math:`\ell` of the primitive Gaussian.
    deriv_order : int
        Total order :math:`k` of the Cartesian derivative to consider (0 for the function itself).

    Returns
    -------
    float or np.ndarray
        An upper bound for the absolute value of the primitive Gaussian or its derivative at any
        point.
    """
    n = _max_cartesian_norm_factor(alpha, angm)
    factor = _max_deriv_factor_3d(angm, deriv_order)
    # Guard against 1-ULP floating-point rounding below the exact supremum
    bound = np.abs(c) * n * (alpha ** ((deriv_order - angm) / 2)) * factor * (1.0 + 1e-14)
    if np.ndim(c) == 0 and np.ndim(alpha) == 0:
        return float(bound)
    return bound
