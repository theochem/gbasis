"""Tests for gbasis.evals.electrostatic_potential."""
from gbasis.evals.electrostatic_potential import electrostatic_potential
from gbasis.parsers import make_contractions, parse_nwchem
import numpy as np
import pytest
from utils import find_datafile, HortonContractions


def test_electrostatic_potential():
    """Test gbasis.evals.electrostatic_potential.electorstatic_potential.

    Tested by using point_charge.point_charge_cartesian.

    """
    basis_dict = parse_nwchem(find_datafile("data_anorcc.nwchem"))
    coords = np.array([[0, 0, 0], [0.8 * 1.0 / 0.5291772083, 0, 0]])
    cartesian_basis = make_contractions(basis_dict, ["H", "He"], coords, "cartesian")
    cartesian_basis = [
        HortonContractions(i.angmom, i.coord, i.coeffs, i.exps, i.coord_type)
        for i in cartesian_basis
    ]
    spherical_basis = make_contractions(basis_dict, ["H", "He"], coords, "spherical")
    spherical_basis = [
        HortonContractions(i.angmom, i.coord, i.coeffs, i.exps, i.coord_type)
        for i in spherical_basis
    ]
    mixed_basis = make_contractions(basis_dict, ["H", "He"], coords, ["spherical"] * 9)
    mixed_basis = [
        HortonContractions(i.angmom, i.coord, i.coeffs, i.exps, i.coord_type) for i in mixed_basis
    ]

    # check density_matrix type
    with pytest.raises(TypeError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103).tolist(),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]),
        )
    with pytest.raises(TypeError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103).flatten(),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]),
        )
    # check nuclear_coords
    with pytest.raises(TypeError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(2, 3).tolist(),
            np.array([1, 2]),
        )
    with pytest.raises(TypeError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(2, 4),
            np.array([1, 2]),
        )
    # check nuclear charges
    with pytest.raises(TypeError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]).reshape(1, 2),
        )
    with pytest.raises(TypeError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]).tolist(),
        )
    # check density_matrix symmetry
    with pytest.raises(ValueError):
        electrostatic_potential(
            cartesian_basis,
            np.eye(103, 102),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]),
        )
    # check nuclear_coords and nuclear_charges shapes
    with pytest.raises(ValueError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(3, 3),
            np.array([1, 2]),
        )
    # check threshold_dist types
    with pytest.raises(TypeError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]),
            threshold_dist=None,
        )
    # check threshold_dist value
    with pytest.raises(ValueError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]),
            threshold_dist=-0.1,
        )
    with pytest.raises(ValueError):
        electrostatic_potential(
            cartesian_basis,
            np.identity(88),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]),
        )
    with pytest.raises(ValueError):
        electrostatic_potential(
            spherical_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]),
        )
    with pytest.raises(ValueError):
        electrostatic_potential(
            mixed_basis,
            np.identity(103),
            np.random.rand(10, 3),
            np.random.rand(2, 3),
            np.array([1, 2]),
        )


def test_electrostatic_potential_cartesian():
    """Test gbasis.evals.electrostatic_potential.electorstatic_potential_cartesian.

    The test case is diatomic with H and He separated by 0.8 angstroms with basis set ANO-RCC.
    Density matrix is an identity matrix.

    """
    basis_dict = parse_nwchem(find_datafile("data_anorcc.nwchem"))
    # NOTE: used HORTON's conversion factor for angstroms to bohr
    coords = np.array([[0, 0, 0], [0.8 * 1.0 / 0.5291772083, 0, 0]])
    basis = make_contractions(basis_dict, ["H", "He"], coords, "cartesian")
    basis = [HortonContractions(i.angmom, i.coord, i.coeffs, i.exps, i.coord_type) for i in basis]

    grid_1d = np.linspace(-2, 2, num=5)
    grid_x, grid_y, grid_z = np.meshgrid(grid_1d, grid_1d, grid_1d)
    grid_3d = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T

    horton_nucattract = np.load(find_datafile("data_horton_hhe_cart_esp.npy"))
    assert np.allclose(
        electrostatic_potential(basis, np.identity(103), grid_3d, coords, np.array([1, 2])),
        horton_nucattract,
    )


def test_electrostatic_potential_spherical():
    """Test gbasis.evals.electrostatic_potential.electorstatic_potential_spherical.

    The test case is diatomic with H and He separated by 0.8 angstroms with basis set ANO-RCC.
    Density matrix is an identity matrix.

    """
    basis_dict = parse_nwchem(find_datafile("data_anorcc.nwchem"))
    # NOTE: used HORTON's conversion factor for angstroms to bohr
    coords = np.array([[0, 0, 0], [0.8 * 1.0 / 0.5291772083, 0, 0]])
    basis = make_contractions(basis_dict, ["H", "He"], coords, "spherical")
    basis = [HortonContractions(i.angmom, i.coord, i.coeffs, i.exps, i.coord_type) for i in basis]

    grid_1d = np.linspace(-2, 2, num=5)
    grid_x, grid_y, grid_z = np.meshgrid(grid_1d, grid_1d, grid_1d)
    grid_3d = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T

    horton_nucattract = np.load(find_datafile("data_horton_hhe_sph_esp.npy"))
    assert np.allclose(
        electrostatic_potential(basis, np.identity(88), grid_3d, coords, np.array([1, 2])),
        horton_nucattract,
    )


def test_electrostatic_potential_mix():
    """Test gbasis.evals.electrostatic_potential.electorstatic_potential_mix.

    The test case is diatomic with H and He separated by 0.8 angstroms with basis set ANO-RCC.
    Density matrix is an identity matrix.

    """
    basis_dict = parse_nwchem(find_datafile("data_anorcc.nwchem"))
    # NOTE: used HORTON's conversion factor for angstroms to bohr
    coords = np.array([[0, 0, 0], [0.8 * 1.0 / 0.5291772083, 0, 0]])
    spherical_basis = make_contractions(basis_dict, ["H", "He"], coords, ["spherical"] * 9)
    spherical_basis = [
        HortonContractions(i.angmom, i.coord, i.coeffs, i.exps, i.coord_type)
        for i in spherical_basis
    ]
    cartesian_basis = make_contractions(basis_dict, ["H", "He"], coords, ["cartesian"] * 9)
    cartesian_basis = [
        HortonContractions(i.angmom, i.coord, i.coeffs, i.exps, i.coord_type)
        for i in cartesian_basis
    ]

    grid_1d = np.linspace(-2, 2, num=5)
    grid_x, grid_y, grid_z = np.meshgrid(grid_1d, grid_1d, grid_1d)
    grid_3d = np.vstack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()]).T

    horton_nucattract = np.load(find_datafile("data_horton_hhe_sph_esp.npy"))
    assert np.allclose(
        electrostatic_potential(
            spherical_basis, np.identity(88), grid_3d, coords, np.array([1, 2])
        ),
        horton_nucattract,
    )
    horton_nucattract = np.load(find_datafile("data_horton_hhe_cart_esp.npy"))
    assert np.allclose(
        electrostatic_potential(
            cartesian_basis, np.identity(103), grid_3d, coords, np.array([1, 2])
        ),
        horton_nucattract,
    )

def test_electrostatic_potential_transformed_non_square():
    """Test electrostatic_potential with a non-square transform matrix."""
    basis_dict = parse_nwchem(find_datafile("data_631g.nwchem"))
    coords = np.array([[0.0, 0.0, 0.0], [0.3, -0.2, 2.1]])
    charges = np.array([6.0, 1.0])
    basis = make_contractions(basis_dict, ["C", "H"], coords, "spherical")
    nao = sum(s.num_sph * s.num_seg_cont for s in basis)
    rng = np.random.default_rng(0)
    transform = rng.normal(size=(5, nao))
    dm_mo = np.diag([2.0] * 5)
    dm_ao = transform.T @ dm_mo @ transform
    points = np.array([[1.0, 1.0, 1.0], [-0.5, 0.8, 1.2]])

    esp_mo = electrostatic_potential(
        basis, dm_mo, points, coords, charges, transform=transform
    )
    esp_ao = electrostatic_potential(basis, dm_ao, points, coords, charges)
    assert np.allclose(esp_mo, esp_ao)

    with pytest.raises(ValueError):
        electrostatic_potential(
            basis, np.diag([2.0] * 4), points, coords, charges, transform=transform
        )
    with pytest.raises(ValueError):
        electrostatic_potential(
            basis, dm_mo, points, coords, charges, transform=np.ones((5, nao - 1))
        )
