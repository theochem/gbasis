"""Test gbasis.screening"""

import numpy as np
import pytest
from gbasis.contractions import GeneralizedContractionShell
from gbasis.parsers import make_contractions, parse_nwchem
from gbasis.screening import (
    compute_contraction_upper_bond,
    compute_contraction_upper_bound,
    compute_primitive_cutoff_radius,
    compute_primitive_upper_bound,
    is_two_index_overlap_screened,
)
from gbasis.evals.eval_deriv import _eval_deriv_contractions
from utils import find_datafile


def get_atom_contractions_data(atsym, atcoords):
    """Get the STO-6G contractions for a given atom symbol and coordinates."""
    basis_dict = parse_nwchem(find_datafile("data_sto6g.nwchem"))
    basis = make_contractions(basis_dict, [atsym], atcoords, "cartesian")
    return basis


@pytest.mark.parametrize("bond_length", [0, 0.999, 2.0, 4.0, 8.0, 50.0, 100.0])
@pytest.mark.parametrize("tol_screen", [1e-4, 1e-8, 1e-12])
def test_is_two_index_overlap_screened(bond_length, tol_screen):
    contractions_one = get_atom_contractions_data("H", np.array([[0, 0, 0]]))
    contractions_two = get_atom_contractions_data("O", np.array([[0, 0, bond_length]]))
    screen_pairs_list = []
    screening_cutoffs = []
    for h_shell in contractions_one:
        for o_shell in contractions_two:
            screen_pairs_list.append(is_two_index_overlap_screened(h_shell, o_shell, tol_screen))
            alpha_a = min(h_shell.exps)
            alpha_b = min(o_shell.exps)
            cutoff = np.sqrt(-(alpha_a + alpha_b) / (alpha_a * alpha_b) * np.log(tol_screen))
            screening_cutoffs.append(cutoff)

    # bonds too close, not any pairs should be screened
    if bond_length < 1.0:
        assert not any(screen_pairs_list)
    # bonds too far, all pairs should be screened
    elif bond_length > 30.0:
        assert all(screen_pairs_list)
    # intermediate bond lengths, some pairs should be screened
    else:
        ref_screened = np.array(screening_cutoffs) < bond_length
        assert np.all(
            np.array(screen_pairs_list) == ref_screened
        ), "Screening results do not match the expected values based on cutoff distances."


@pytest.mark.parametrize("angm", [0, 1, 2, 3])
@pytest.mark.parametrize("alpha", [0.5, 2.0])
@pytest.mark.parametrize("coeff", [0.1, 0.8])
@pytest.mark.parametrize("deriv_order", [0, 2, 4])
@pytest.mark.parametrize("tol_screen", [1e-4, 1e-8])
def test_compute_primitive_cutoff_radius(angm, alpha, coeff, deriv_order, tol_screen):
    """Test that actual 3D Cartesian primitives stay below tol_screen past the cutoff radius."""
    cutoff_r = compute_primitive_cutoff_radius(
        coeff, alpha, angm, deriv_order=deriv_order, tol_screen=tol_screen
    )
    shell = GeneralizedContractionShell(
        angm,
        np.array([0.0, 0.0, 0.0]),
        np.array([[coeff]]),
        np.array([alpha]),
        "cartesian",
    )
    # Sample directions on axes and diagonals just outside cutoff_r
    dirs = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0] / np.sqrt(3.0)]
    )
    points = (cutoff_r + 1e-3) * dirs
    orders = np.array([deriv_order, 0, 0])
    vals = _eval_deriv_contractions(
        points,
        orders,
        shell.coord,
        shell.angmom_components_cart,
        shell.exps,
        shell.coeffs,
        shell.norm_prim_cart,
    )
    max_val = np.max(np.abs(vals))
    assert (
        max_val < tol_screen
    ), f"Value {max_val} at r={cutoff_r + 1e-3} is not below the tolerance {tol_screen}"


def test_compute_primitive_cutoff_radius_below_tolerance():
    """Cutoff radius should be 0.0 (not NaN) when the primitive peak is already <= tol_screen."""
    assert compute_primitive_cutoff_radius(0.1, 0.5, 0, deriv_order=0, tol_screen=10.0) == 0.0
    assert compute_primitive_cutoff_radius(0.0, 0.5, 2, deriv_order=1, tol_screen=1e-6) == 0.0


@pytest.mark.parametrize("angm", [0, 1, 2, 3])
@pytest.mark.parametrize("deriv_order", [0, 1, 2, 3])
def test_compute_primitive_upper_bound(angm, deriv_order):
    """Test that compute_primitive_upper_bound bounds actual 3D Cartesian primitives."""
    alpha = 0.5
    coeff = 0.8
    shell = GeneralizedContractionShell(
        angm,
        np.array([0.0, 0.0, 0.0]),
        np.array([[coeff]]),
        np.array([alpha]),
        "cartesian",
    )
    r = np.linspace(0.0, 10.0, 200)
    points = np.column_stack([r, 0.5 * r, 0.25 * r])
    upper_bound = compute_primitive_upper_bound(coeff, alpha, angm, deriv_order)
    for dx in range(deriv_order + 1):
        for dy in range(deriv_order - dx + 1):
            dz = deriv_order - dx - dy
            vals = _eval_deriv_contractions(
                points,
                np.array([dx, dy, dz]),
                shell.coord,
                shell.angmom_components_cart,
                shell.exps,
                shell.coeffs,
                shell.norm_prim_cart,
            )
            assert np.all(np.abs(vals) <= upper_bound)


@pytest.mark.parametrize("deriv_order", [0, 1, 2, 3])
def test_compute_contraction_upper_bound(deriv_order):
    """Test the computation of the contraction upper bound."""
    assert compute_contraction_upper_bond is compute_contraction_upper_bound

    atcoord = np.array([[0.0, 0.0, 0.0]])
    # Create a line of points along z axis
    max_length = 80.0
    npoints = 600
    points = np.array([[0.0, 0.0, 1.0]]) * np.linspace(1e-8, max_length, npoints)[:, None]
    orders = np.array([0, 0, deriv_order])

    basis = get_atom_contractions_data("O", atcoord)
    for contractions in basis:
        computed_upper_bound = compute_contraction_upper_bound(contractions, deriv_order=deriv_order)
        alphas = contractions.exps
        prim_coeffs = contractions.coeffs
        angmom_comps = contractions.angmom_components_cart
        center = contractions.coord
        norm_prim_cart = contractions.norm_prim_cart

        contraction_values = _eval_deriv_contractions(
            points, orders, center, angmom_comps, alphas, prim_coeffs, norm_prim_cart
        )
        max_contraction_values = np.max(np.abs(contraction_values))
        assert max_contraction_values <= computed_upper_bound, (
            f"Contraction values exceed the computed upper bound: "
            f"{max_contraction_values} > {computed_upper_bound}"
        )
