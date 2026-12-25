import os
from datetime import UTC, datetime
from pathlib import Path

from jobflow import run_locally
from monty.io import zopen
from pymatgen.core import Lattice, Structure
from pytest import approx, mark

from atomate2.common.jobs.utils import (
    remove_workflow_files,
    retrieve_structure_from_materials_project,
    structure_to_conventional,
    structure_to_primitive,
)


def test_structure_to_primitive(si_structure):
    job = structure_to_primitive(si_structure)

    responses = run_locally(job)
    output = responses[job.uuid][1].output

    assert output.lattice.alpha == approx(60)


def test_get_collinear_magmoms():
    from atomate2.common.jobs.utils import get_collinear_magmoms

    structure = Structure(
        Lattice.cubic(9),
        ["Ni"] * 6,
        [[i / 6, 0, 0] for i in range(6)],
        site_properties={"magmom": [1.64, -1.66, 1.3, 0.15, 0.09, None]},
    )
    assert get_collinear_magmoms(structure) == [1.65, -1.65, 1.3, 0.15, 0, 0]


def test_structure_to_primitive_magnetic(afm_nio_structure):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    from atomate2.common.jobs.utils import add_spins

    # DFT moments differ a little between equivalent sites (1.64 to 1.66 here)
    noisy = afm_nio_structure.copy()
    noisy.add_site_property(
        "magmom",
        [
            m * (1.64 + 0.01 * (i % 3)) / 1.7
            for i, m in enumerate(noisy.site_properties["magmom"])
        ],
    )
    for structure, moment in ((afm_nio_structure, 1.7), (noisy, 1.65)):
        primitive = structure_to_primitive.original(structure, 0.01, keep_magmoms=True)
        # the AFM-II cell, not the 2-atom cell of nonmagnetic NiO
        assert len(primitive) == 4
        assert sorted(primitive.site_properties["magmom"]) == [-moment, 0, 0, moment]
        spins = add_spins(primitive)
        assert SpacegroupAnalyzer(spins).get_space_group_symbol() == "R-3m"

    # the moments are not used by default, or if they are small or noncollinear
    assert len(structure_to_primitive.original(afm_nio_structure, 0.01)) == 2
    small = [0.02 * (-1) ** i for i in range(64)]
    noncollinear = [[1, 0, 0], [0, 1, 0]] * 32
    for magmoms in (small, noncollinear):
        structure = afm_nio_structure.copy(site_properties={"magmom": magmoms})
        primitive = structure_to_primitive.original(structure, 0.01, keep_magmoms=True)
        assert len(primitive) == 2
        # zero moments would start the DFT runs without spin polarization
        assert "magmom" not in primitive.site_properties


def test_structure_to_primitive_magnetic_symmetry():
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    # antiferromagnetic MnF2, half of its 16 operations swap up and down moments
    # the cell is sheared and one F atom is moved, both by about 1e-5 Angstrom
    structure = Structure.from_spacegroup(
        "P4_2/mnm",
        Lattice.from_parameters(4.87, 4.87, 3.31, 90, 90, 90.0001),
        ["Mn", "F"],
        [[0, 0, 0], [0.305, 0.305, 0]],
    )
    structure.add_site_property("magmom", [4.6, -4.6, 0, 0, 0, 0])
    structure.translate_sites(2, [1e-5, 0, 0], frac_coords=False)

    primitive = structure_to_primitive.original(structure, 1e-3, keep_magmoms=True)
    sga = SpacegroupAnalyzer(primitive, symprec=1e-7, angle_tolerance=-1)
    assert len(sga.get_symmetry_operations()) == 16


def test_structure_to_conventional(si_structure):
    job = structure_to_conventional(si_structure)

    responses = run_locally(job)
    output = responses[job.uuid][1].output

    assert output.lattice.alpha == approx(90)


@mark.skipif(
    not os.getenv("MP_API_KEY"),
    reason="Materials Project API key not set in environment.",
)
def test_retrieve_structure_from_materials_project():

    from emmet.core.mpid import AlphaID

    job = retrieve_structure_from_materials_project("mp-149")

    responses = run_locally(job)
    output = responses[job.uuid][1].output
    stored_data = responses[job.uuid][1].stored_data

    assert isinstance(output, Structure)

    # test stored data is in expected format
    # Note that patches use `.post` suffix in MP DB versions
    db_version = stored_data["database_version"].split(".post")[0]
    datetime.strptime(db_version, "%Y.%m.%d").replace(tzinfo=UTC)

    assert AlphaID(stored_data["task_id"], prefix="mp").startswith("mp-")

    job = retrieve_structure_from_materials_project(
        "mp-13", reset_magnetic_moments=False
    )

    responses = run_locally(job)
    output = responses[job.uuid][1].output

    assert "magmom" in output.site_properties

    job = retrieve_structure_from_materials_project(
        "mp-13", reset_magnetic_moments=True
    )

    responses = run_locally(job)
    output = responses[job.uuid][1].output

    assert "magmom" not in output.site_properties


def test_workflow_cleanup(tmp_dir):
    dirs = [Path(p) for p in ("test_1", "temp_2")]

    orig_files = ["foo.txt", "bar.txt.gz"]
    expected_file_list = []
    for _dir in dirs:
        assert not _dir.exists()
        _dir.mkdir(exist_ok=True, parents=True)
        assert _dir.is_dir()

        for f in orig_files:
            with zopen(_dir / f, "wt", encoding="utf8") as _f:
                _f.write(
                    "Lorem ipsum dolor sit amet,\n"
                    "consectetur adipiscing elit,\n"
                    "sed do eiusmod tempor incididunt\n"
                    "ut labore et dolore magna aliqua."
                )
            assert (_dir / f).is_file()
            assert os.path.getsize(_dir / f) > 0

            expected_file_list.append(_dir / f)

    job = remove_workflow_files(dirs, [f.split(".gz")[0] for f in orig_files])
    run_locally(job)
    assert all(not Path(f).is_file() for f in expected_file_list)
