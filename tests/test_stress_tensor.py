"""Test gbasis.evals.stress_tensor."""
from gbasis.contractions import GeneralizedContractionShell
from gbasis.evals.density import (
    evaluate_density_laplacian,
    evaluate_deriv_density,
    evaluate_deriv_reduced_density_matrix,
)
from gbasis.evals.stress_tensor import (
    evaluate_ehrenfest_force,
    evaluate_ehrenfest_hessian,
    evaluate_stress_tensor,
)
from gbasis.parsers import make_contractions, parse_nwchem
import numpy as np
import pytest
from utils import find_datafile, HortonContractions


def test_evaluate_stress_tensor():
    """Test gbasis.evals.stress_tensor.evaluate_stress_tensor."""
    basis_dict = parse_nwchem(find_datafile("data_anorcc.nwchem"))
    coords = np.array([[0, 0, 0]])
    basis = make_contractions(basis_dict, ["H"], coords, "spherical")
    points = np.random.rand(10, 3)

    with pytest.raises(TypeError):
        evaluate_stress_tensor(np.identity(40), basis, points, np.array(0), 0, np.identity(40))
    with pytest.raises(TypeError):
        evaluate_stress_tensor(np.identity(40), basis, points, 1, None, np.identity(40))
    with pytest.raises(TypeError):
        evaluate_stress_tensor(np.identity(40), basis, points, 1, 0j, np.identity(40))

    test_a = evaluate_stress_tensor(np.identity(40), basis, points, 0, 0, np.identity(40))
    test_b = evaluate_stress_tensor(np.identity(40), basis, points, 1, 0, np.identity(40))
    test_c = evaluate_stress_tensor(np.identity(40), basis, points, 1, 2, np.identity(40))
    test_d = evaluate_stress_tensor(np.identity(40), basis, points, 0.5, 2, np.identity(40))
    for i in range(3):
        for j in range(3):
            orders_i = np.array([0, 0, 0])
            orders_i[i] += 1
            orders_j = np.array([0, 0, 0])
            orders_j[j] += 1

            temp1 = evaluate_deriv_reduced_density_matrix(
                orders_i, orders_j, np.identity(40), basis, points, np.identity(40)
            )
            temp2 = evaluate_deriv_reduced_density_matrix(
                orders_j, orders_i, np.identity(40), basis, points, np.identity(40)
            )
            temp3 = evaluate_deriv_reduced_density_matrix(
                orders_i + orders_j,
                np.array([0, 0, 0]),
                np.identity(40),
                basis,
                points,
                np.identity(40),
            )
            temp4 = evaluate_deriv_reduced_density_matrix(
                orders_i + orders_j,
                np.array([0, 0, 0]),
                np.identity(40),
                basis,
                points,
                np.identity(40),
            )
            if i == j:
                temp5 = evaluate_density_laplacian(np.identity(40), basis, points, np.identity(40))
            else:
                temp5 = 0
            assert np.allclose(test_a[:, i, j], 0.5 * temp3 + 0.5 * temp4)
            assert np.allclose(test_b[:, i, j], -0.5 * temp1 - 0.5 * temp2)
            assert np.allclose(test_c[:, i, j], -0.5 * temp1 - 0.5 * temp2 - temp5)
            assert np.allclose(
                test_d[:, i, j], -0.25 * temp1 - 0.25 * temp2 + 0.25 * temp3 + 0.25 * temp4 - temp5
            )


def test_evaluate_ehrenfest_force():
    """Test gbasis.evals.stress_tensor.evaluate_ehrenfest_force."""
    basis_dict = parse_nwchem(find_datafile("data_anorcc.nwchem"))
    coords = np.array([[0, 0, 0]])
    basis = make_contractions(basis_dict, ["H"], coords, "spherical")
    points = np.random.rand(10, 3)

    with pytest.raises(TypeError):
        evaluate_ehrenfest_force(np.identity(40), basis, points, np.array(0), 0, np.identity(40))
    with pytest.raises(TypeError):
        evaluate_ehrenfest_force(np.identity(40), basis, points, 1, None, np.identity(40))
    with pytest.raises(TypeError):
        evaluate_ehrenfest_force(np.identity(40), basis, points, 1, 0j, np.identity(40))

    test_a = evaluate_ehrenfest_force(np.identity(40), basis, points, 0, 0, np.identity(40))
    test_b = evaluate_ehrenfest_force(np.identity(40), basis, points, 1, 0, np.identity(40))
    test_c = evaluate_ehrenfest_force(np.identity(40), basis, points, 0.5, 0, np.identity(40))
    test_d = evaluate_ehrenfest_force(np.identity(40), basis, points, 0, 2, np.identity(40))
    for j in range(3):
        ref_a = np.zeros(points.shape[0])
        ref_b = np.zeros(points.shape[0])
        ref_c = np.zeros(points.shape[0])
        ref_d = np.zeros(points.shape[0])

        orders_j = np.array([0, 0, 0])
        orders_j[j] += 1
        for i in range(3):
            orders_i = np.array([0, 0, 0])
            orders_i[i] += 1

            temp1 = evaluate_deriv_reduced_density_matrix(
                2 * orders_i, orders_j, np.identity(40), basis, points, np.identity(40)
            )
            temp2 = evaluate_deriv_reduced_density_matrix(
                orders_i, orders_i + orders_j, np.identity(40), basis, points, np.identity(40)
            )
            temp3 = evaluate_deriv_reduced_density_matrix(
                2 * orders_i + orders_j,
                np.array([0, 0, 0]),
                np.identity(40),
                basis,
                points,
                np.identity(40),
            )
            temp4 = evaluate_deriv_reduced_density_matrix(
                orders_i + orders_j, orders_i, np.identity(40), basis, points, np.identity(40)
            )
            temp5 = evaluate_deriv_density(
                2 * orders_i + orders_j, np.identity(40), basis, points, np.identity(40)
            )

            ref_a += temp3 + temp4
            ref_b += -temp1 - temp2
            ref_c += -0.5 * temp1 - 0.5 * temp2 + 0.5 * temp3 + 0.5 * temp4
            ref_d += temp3 + temp4 - temp5
        assert np.allclose(test_a[:, j], -ref_a)
        assert np.allclose(test_b[:, j], -ref_b)
        assert np.allclose(test_c[:, j], -ref_c)
        assert np.allclose(test_d[:, j], -ref_d)


def test_evaluate_ehrenfest_hessian():
    """Test gbasis.evals.stress_tensor.evaluate_ehrenfest_hessian."""
    basis_dict = parse_nwchem(find_datafile("data_anorcc.nwchem"))
    coords = np.array([[0, 0, 0]])
    basis = make_contractions(basis_dict, ["H"], coords, "spherical")
    basis = [HortonContractions(i.angmom, i.coord, i.coeffs, i.exps, i.coord_type) for i in basis]

    points = np.random.rand(10, 3)

    with pytest.raises(TypeError):
        evaluate_ehrenfest_hessian(np.identity(40), basis, points, np.array(0), 0, np.identity(40))
    with pytest.raises(TypeError):
        evaluate_ehrenfest_hessian(np.identity(40), basis, points, 1, None, np.identity(40))
    with pytest.raises(TypeError):
        evaluate_ehrenfest_hessian(np.identity(40), basis, points, 1, 0j, np.identity(40))

    test_a = evaluate_ehrenfest_hessian(np.identity(40), basis, points, 0, 0, np.identity(40))
    test_b = evaluate_ehrenfest_hessian(np.identity(40), basis, points, 1, 0, np.identity(40))
    test_c = evaluate_ehrenfest_hessian(np.identity(40), basis, points, 0.5, 0, np.identity(40))
    test_d = evaluate_ehrenfest_hessian(np.identity(40), basis, points, 0, 2, np.identity(40))
    for j in range(3):
        for k in range(3):
            ref_a = np.zeros(points.shape[0])
            ref_b = np.zeros(points.shape[0])
            ref_c = np.zeros(points.shape[0])
            ref_d = np.zeros(points.shape[0])

            orders_j = np.array([0, 0, 0])
            orders_j[j] += 1
            orders_k = np.array([0, 0, 0])
            orders_k[k] += 1
            for i in range(3):
                orders_i = np.array([0, 0, 0])
                orders_i[i] += 1

                temp1 = evaluate_deriv_reduced_density_matrix(
                    2 * orders_i + orders_k,
                    orders_j,
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )
                temp2 = evaluate_deriv_reduced_density_matrix(
                    2 * orders_i,
                    orders_j + orders_k,
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )
                temp3 = evaluate_deriv_reduced_density_matrix(
                    orders_i + orders_k,
                    orders_i + orders_j,
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )
                temp4 = evaluate_deriv_reduced_density_matrix(
                    orders_i,
                    orders_i + orders_j + orders_k,
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )
                temp5 = evaluate_deriv_reduced_density_matrix(
                    2 * orders_i + orders_j + orders_k,
                    np.array([0, 0, 0]),
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )
                temp6 = evaluate_deriv_reduced_density_matrix(
                    2 * orders_i + orders_j,
                    orders_k,
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )
                temp7 = evaluate_deriv_reduced_density_matrix(
                    orders_i + orders_j + orders_k,
                    orders_i,
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )
                temp8 = evaluate_deriv_reduced_density_matrix(
                    orders_i + orders_j,
                    orders_i + orders_k,
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )
                temp9 = evaluate_deriv_density(
                    2 * orders_i + orders_j + orders_k,
                    np.identity(40),
                    basis,
                    points,
                    np.identity(40),
                )

                ref_a += temp5 + temp6 + temp7 + temp8
                ref_b += -temp1 - temp2 - temp3 - temp4
                ref_c += (
                    -0.5 * temp1
                    - 0.5 * temp2
                    - 0.5 * temp3
                    - 0.5 * temp4
                    + 0.5 * temp5
                    + 0.5 * temp6
                    + 0.5 * temp7
                    + 0.5 * temp8
                )
                ref_d += temp3 + temp4 + temp5 + temp6 - temp9
            assert np.allclose(test_a[:, j, k], ref_a)
            assert np.allclose(test_b[:, j, k], ref_b)
            assert np.allclose(test_c[:, j, k], ref_c)
            assert np.allclose(test_d[:, j, k], ref_d)
    assert np.allclose(
        evaluate_ehrenfest_hessian(
            np.identity(40), basis, points, 0, 0, np.identity(40), symmetric=True
        ),
        (
            evaluate_ehrenfest_hessian(np.identity(40), basis, points, 0, 0, np.identity(40))
            + np.swapaxes(
                evaluate_ehrenfest_hessian(np.identity(40), basis, points, 0, 0, np.identity(40)),
                1,
                2,
            )
        )
        / 2,
    )


@pytest.mark.parametrize("alpha, beta", [(1, 0), (0, 0), (0.5, 0.3), (0.2, 0.7)])
def test_evaluate_ehrenfest_hessian_finite_difference(alpha, beta):
    """Test that evaluate_ehrenfest_hessian equals -dF_j/dr_k by finite differences."""
    rng = np.random.default_rng(0)
    s1 = GeneralizedContractionShell(
        1, np.array([0.1, -0.2, 0.3]), np.array([1.0, 0.5]), np.array([0.8, 0.3]), "cartesian"
    )
    s2 = GeneralizedContractionShell(
        2, np.array([-0.4, 0.5, -0.1]), np.array([1.2]), np.array([0.6]), "cartesian"
    )
    basis = [s1, s2]
    n_basis = sum(len(shell.norm_prim_cart) for shell in basis)
    coeffs = rng.normal(size=(n_basis, n_basis))
    rdm = coeffs @ coeffs.T

    points = np.array([[0.25, -0.35, 0.45]])
    hess = evaluate_ehrenfest_hessian(rdm, basis, points, alpha=alpha, beta=beta)[0]

    eps = 1e-5
    grad_force = np.zeros((3, 3))
    for k in range(3):
        shift = np.zeros(3)
        shift[k] = eps
        f_plus = evaluate_ehrenfest_force(rdm, basis, points + shift, alpha=alpha, beta=beta)[0]
        f_minus = evaluate_ehrenfest_force(rdm, basis, points - shift, alpha=alpha, beta=beta)[0]
        grad_force[:, k] = (f_plus - f_minus) / (2 * eps)

    assert np.allclose(hess, -grad_force, atol=1e-6)
