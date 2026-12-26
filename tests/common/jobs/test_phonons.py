import warnings

import numpy as np
import pytest
from jobflow import run_locally
from numpy.testing import assert_allclose
from pymatgen.core import Lattice, Structure

from atomate2.common.jobs.phonons import (
    _generate_phonon_object,
    _get_kpath,
    _get_num_harmonic_supercells,
    get_supercell_size,
)


def test_supercell(si_structure, tmp_dir):
    supercell = get_supercell_size(
        si_structure, min_length=10, max_length=None, prefer_90_degrees=False
    )

    responses = run_locally(supercell, create_folders=True, ensure_success=True)
    assert_allclose(
        responses[supercell.output.uuid][1].output, [[3, -1, 0], [0, 4, 0], [-2, -1, 3]]
    )


def test_supercell1(si_structure, tmp_dir):
    supercell = get_supercell_size(
        si_structure, min_length=8, max_length=13, prefer_90_degrees=True
    )

    responses = run_locally(supercell, create_folders=True, ensure_success=True)
    assert_allclose(
        responses[supercell.output.uuid][1].output, [[3, -1, 0], [0, 3, 0], [-1, -1, 3]]
    )


def test_supercell2(si_structure, tmp_dir):
    supercell = get_supercell_size(
        si_structure, min_length=8, max_length=20, prefer_90_degrees=True
    )

    responses = run_locally(supercell, create_folders=True, ensure_success=True)
    assert_allclose(
        responses[supercell.output.uuid][1].output, [[6, -2, 0], [0, 6, 0], [-3, -2, 5]]
    )


def test_phonon_get_supercell_size(clean_dir, si_structure: Structure):
    job = get_supercell_size(
        si_structure, min_length=18, max_length=25, prefer_90_degrees=True
    )

    # run the flow or job and ensure that it finished running successfully
    responses = run_locally(job, create_folders=True, ensure_success=True)

    assert_allclose(responses[job.uuid][1].output, [[6, -2, 0], [0, 6, 0], [-3, -2, 5]])


def test_supercell_orthorhombic(clean_dir, si_structure: Structure):
    job1 = get_supercell_size(
        si_structure,
        min_length=5,
        max_length=10,
        prefer_90_degrees=False,
        allow_orthorhombic=True,
    )

    # run the flow or job and ensure that it finished running successfully
    responses = run_locally(job1, create_folders=True, ensure_success=True)

    assert_allclose(
        responses[job1.uuid][1].output, [[2, -1, 0], [0, 2, 0], [-1, -1, 2]]
    )

    job2 = get_supercell_size(
        si_structure,
        min_length=5,
        max_length=10,
        prefer_90_degrees=True,
        allow_orthorhombic=True,
    )

    # run the flow or job and ensure that it finished running successfully
    responses = run_locally(job2, create_folders=True, ensure_success=True)

    assert_allclose(
        responses[job2.uuid][1].output, [[2, -1, 0], [0, 2, 0], [-1, -1, 2]]
    )


def test_get_num_harmonic_supercells():
    # a distorted Cu cell needs more than three finite displacements
    structure = Structure(
        Lattice.orthorhombic(3.6, 3.7, 3.8),
        ["Cu"] * 4,
        [[0, 0, 0], [0.5, 0.5, 0.02], [0.5, 0.03, 0.5], [0.01, 0.5, 0.5]],
    )
    phonon = _generate_phonon_object(
        structure,
        supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        displacement=0.01,
        sym_reduce=True,
        symprec=1e-3,
        use_symmetrized_structure=None,
        kpath_scheme="seekpath",
        code="vasp",
    )
    # the hiPhive flow counts the free force constants with symfc
    assert _get_num_harmonic_supercells(phonon, 0) == 14
    # the pheasy flow passes its own count, 96 free force constants for 32 atoms
    assert _get_num_harmonic_supercells(phonon, 0, count_free_fcs=lambda: 96) == 3
    # a number set by the user is used as it is
    assert _get_num_harmonic_supercells(phonon, 5) == 5


def test_generate_phonon_object_magnetic(afm_nio_structure):
    from atomate2.common.jobs.utils import structure_to_primitive

    primitive = structure_to_primitive.original(
        afm_nio_structure, 0.01, keep_magmoms=True
    )
    kwargs = {"displacement": 0.01, "sym_reduce": True, "symprec": 1e-4, "code": "vasp"}
    phonon = _generate_phonon_object(
        primitive,
        np.eye(3) * 2,
        use_symmetrized_structure="primitive",
        kpath_scheme="setyawan_curtarolo",
        **kwargs,
    )
    # the 32-atom supercell keeps the AFM order: 8 Ni up, 8 Ni down
    moments = phonon.supercell.magnetic_moments
    assert (moments > 0).sum() == (moments < 0).sum() == 8

    # moments that round to zero, or a seekpath path, give the nonmagnetic phonons
    tiny = primitive.copy(site_properties={"magmom": [0.01, -0.02, 0, 0]})
    noncollinear = primitive.copy(
        site_properties={"magmom": [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]]}
    )
    for structure, cell, scheme in (
        (tiny, "primitive", "setyawan_curtarolo"),
        (primitive, "primitive", "seekpath"),
        (primitive, None, "setyawan_curtarolo"),
        (noncollinear, None, "seekpath"),
    ):
        phonon = _generate_phonon_object(
            structure,
            np.eye(3) * 2,
            use_symmetrized_structure=cell,
            kpath_scheme=scheme,
            **kwargs,
        )
        assert phonon.supercell.magnetic_moments is None


def test_generate_frequencies_eigenvectors_magnetic(clean_dir, afm_nio_structure):
    from atomate2.common.jobs.phonons import generate_frequencies_eigenvectors
    from atomate2.common.jobs.utils import structure_to_primitive

    primitive = structure_to_primitive.original(
        afm_nio_structure, 0.01, keep_magmoms=True
    )
    kwargs = {
        "supercell_matrix": np.eye(3) * 2,
        "displacement": 0.01,
        "sym_reduce": True,
        "symprec": 1e-4,
        "use_symmetrized_structure": "primitive",
        "kpath_scheme": "setyawan_curtarolo",
        "code": "vasp",
    }
    run_info = {
        f"{run}_run_{key}": None
        for run in ("static", "born", "optimization")
        for key in ("job_dir", "uuid")
    }
    phonon = _generate_phonon_object(primitive, **kwargs)
    forces = []
    for atom, *displacement in phonon.displacements:
        force = np.zeros((len(phonon.supercell), 3))
        force[atom] = -10 * np.array(displacement)
        forces.append(force)
    data = {"forces": forces, "uuids": ["1", "2"], "dirs": ["1", "2"]}
    doc = generate_frequencies_eigenvectors.original(
        structure=primitive,
        displacement_data=data,
        total_dft_energy=-10.0,
        store_force_constants=False,
        **kwargs,
        **run_info,
    )

    # the phonons use the same magnetic cell as the displacements
    assert doc.structure.site_properties["magmom"] == [-1.7, 1.7, 0, 0]
    # the band path is the one of the rhombohedral AFM cell, not of cubic NiO
    assert "Z" in doc.phonon_bandstructure.labels_dict
    assert "Z" in _get_kpath(doc.structure, "setyawan_curtarolo", 1e-4)[0]


def test_generate_frequencies_eigenvectors_magmom(clean_dir, si_structure, monkeypatch):
    from phonopy import Phonopy
    from pymatgen.io.phonopy import get_phonopy_structure

    from atomate2.common.jobs import phonons

    kwargs = {
        "supercell_matrix": np.eye(3) * 2,
        "displacement": 0.01,
        "sym_reduce": True,
        "symprec": 1e-4,
        "use_symmetrized_structure": None,
        "kpath_scheme": "seekpath",
        "code": "vasp",
    }
    run_info = {
        f"{run}_run_{key}": None
        for run in ("static", "born", "optimization")
        for key in ("job_dir", "uuid")
    }
    magnetic = si_structure.copy(site_properties={"magmom": [1, -1]})
    supercells = phonons.generate_phonon_displacements.original(
        structure=magnetic, **kwargs
    )
    ideal = Phonopy(get_phonopy_structure(si_structure), np.eye(3) * 2).supercell
    forces = [-10 * (cell.cart_coords - ideal.positions) for cell in supercells]
    data = {"forces": forces, "uuids": ["1"], "dirs": ["1"]}

    # the atomate2 document computes the phonons, so the job must not
    def generate_phonon_object(*_, **__):
        pytest.fail("The phonons are computed twice.")

    monkeypatch.setattr(phonons, "_generate_phonon_object", generate_phonon_object)
    docs = [
        phonons.generate_frequencies_eigenvectors.original(
            structure=structure,
            displacement_data=data,
            total_dft_energy=-10.0,
            store_force_constants=False,
            **kwargs,
            **run_info,
        )
        for structure in (si_structure, magnetic)
    ]

    assert "magmom" not in docs[1].structure.site_properties
    assert docs[1].structure == docs[0].structure
    assert_allclose(docs[1].free_energies, docs[0].free_energies)


@pytest.mark.parametrize("verbose", [True, False])
def test_get_displacements_warns_magmom(clean_dir, si_structure, verbose):
    from atomate2.vasp.flows.phonons import PhononMaker

    magnetic = si_structure.copy(site_properties={"magmom": [1, -1]})
    job = PhononMaker(verbose=verbose).get_displacements(magnetic, np.eye(3) * 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_locally(job, create_folders=True, ensure_success=True)
    assert any("magnetic moments" in str(w.message) for w in caught) == verbose


@pytest.mark.parametrize(
    ("initial", "previous", "warns"),
    [
        ([1, -1], [0.01, -0.01], True),
        ([1, -1], None, True),  # a run with ISPIN = 1 has no moments
        ([1, -1], [0.03, 0], False),  # one site above 0.02 is enough
        (None, None, False),
    ],
)
def test_run_phonon_displacements_warns_lost_magmoms(
    si_structure, initial, previous, warns
):
    from atomate2.common.jobs.phonons import run_phonon_displacements
    from atomate2.vasp.jobs.phonons import PhononDisplacementMaker

    initial_structure, prev_structure = (
        si_structure.copy(site_properties={"magmom": magmoms} if magmoms else {})
        for magmoms in (initial, previous)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_phonon_displacements.original(
            displacements=[si_structure],
            structure=prev_structure,
            supercell_matrix=np.eye(3),
            phonon_maker=PhononDisplacementMaker(),
            initial_structure=initial_structure,
            prev_structure=prev_structure,
        )
    assert any("has none above 0.02 muB" in str(w.message) for w in caught) == warns
