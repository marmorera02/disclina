"""Reference database (disclina.refdata): schema, units, lookup tiers, train/test guard."""

import math

import pytest

from disclina import refdata
from disclina.refdata import estimate_mechanics


@pytest.fixture(scope="module")
def db():
    return refdata.load()


def test_database_is_consistent(db):
    assert db.validate() == []
    assert len(db.measurements_all) > 100 and len(db.proteins) > 50


def test_every_literature_number_has_a_source_and_level(db):
    for m in db.measurements_all:
        assert m["source"] in db.sources and m["verification"] in refdata.VERIFICATION


def test_verbatim_values_spot_checks(db):
    # transcribed from Table 2 of Sae-Ueng et al. 2014 (phage lambda)
    k = {m["state"]: m["value"] for m in db.measurements(
        virus="lambda", quantity="spring_constant", verification="verbatim_table")}
    assert k["expanded capsid with gpD"] == 0.10 and k["expanded capsid without gpD"] == 0.06
    # Klug, Roos, Wuite 2012: HSV-1 Y = 3200 pN/nm, kappa = 5300 pN nm
    Y = db.measurements(virus="hsv1", quantity="stretching_modulus_2d")[0]
    kap = db.measurements(virus="hsv1", quantity="bending_rigidity")[0]
    assert Y["value"] == 3.2 and math.isclose(kap["value"], 5.3e-18)  # 5300 pN nm in J
    # consistency of the paper's own numbers: gamma = Y R^2 / kappa ~ 1500
    g = 3.2 * (49.5e-9) ** 2 / 5.3e-18
    assert 1400 < g < 1600


def test_cieplak_unit_conversion(db):
    # eps/A = 110 pN: CCMV k = 0.050 eps/A^2 -> 0.055 N/m; E = 0.014 eps/A^3 -> 0.154 GPa
    k = db.measurements(virus="ccmv", quantity="model_spring_constant")[0]["value"]
    E = db.measurements(virus="ccmv", quantity="model_youngs_modulus")[0]["value"]
    assert math.isclose(k, 0.055, rel_tol=1e-9) and math.isclose(E, 0.154, rel_tol=1e-9)
    assert len(db.measurements(quantity="model_spring_constant")) >= 34


def test_train_test_guard(db):
    # family split: a virus is on exactly one side and the guard hands out only that side
    fit, test = db.measurements(purpose="fit"), db.measurements(purpose="test")
    assert fit and test
    assert {m["virus"] for m in fit}.isdisjoint({m["virus"] for m in test})
    assert all(db.splits[m["virus"]]["split"] == "train" for m in fit)
    assert all(db.splits[m["virus"]]["split"] == "test" for m in test)
    assert db.splits["lambda"]["split"] == "test" and db.splits["hsv1"]["split"] == "train"
    # no virus without a structure-linked protein has been assigned
    assert all(s["split"] == "unassigned" for s in db.splits.values() if s["family"] is None)
    assert len(db.measurements(virus="lambda")) > 0  # inspection is always allowed
    with pytest.raises(ValueError):
        db.measurements(purpose="train")


def test_shared_protein_reuse_across_capsids(db):
    # lambda's gpE appears in two entries; the herpes major capsid proteins of HSV-1 and VZV
    # share a family, so VZV inherits the HSV-1 numbers with the tier stated
    s1 = db.suggest("7VIK", 29.7, 2.0)
    assert s1["chosen"]["tier"] == "same_entry" and s1["chosen"]["state"].endswith("with gpD")
    assert math.isclose(s1["E_GPa"], 0.88)
    s2 = db.suggest("6LGL", 54.8, 4.0)
    assert s2["chosen"]["tier"] in ("same_family", "exact_protein")
    assert db.suggest("3J7W", 28.0, 2.0)["how"].startswith("generic")


def test_blind_mode_prevents_target_leakage(db):
    open_ = db.suggest("7VIK", 29.7, 2.0)
    blind = db.suggest("7VIK", 29.7, 2.0, blind=True)
    assert open_["chosen"]["virus"] == "lambda"
    # no lambda record and no record of lambda's own protein may survive in blind mode
    assert all(c["virus"] != "lambda" and c["tier"] not in ("same_entry", "exact_protein")
               for c in blind["candidates"])
    assert db.suggest("6CGR", blind=True, exclude_viruses=("hsv1",))["chosen"] is None or \
        db.suggest("6CGR", blind=True, exclude_viruses=("hsv1",))["chosen"]["virus"] != "hsv1"


def test_estimate_mechanics_reproduces_klug_hsv1_and_aav2():
    # AAV2 paper: E = k R / h^2 with k = 1.62 N/m, R = 14 nm, h = 5.6 nm -> 0.72 GPa
    m = estimate_mechanics(14.0, 5.6, k_N_per_m=1.62, inversion="alpha1")
    assert math.isclose(m["E_GPa"], 0.72, rel_tol=0.01)
    # Y = E h, gamma = 12 (1 - nu^2) (R/h)^2 for the same shell
    n = estimate_mechanics(49.5, 4.0, E_GPa=0.8)
    assert math.isclose(n["Y_N_per_m"], 3.2, rel_tol=1e-9)
    assert math.isclose(n["gamma"], 12 * (1 - 1 / 9) * (49.5 / 4.0) ** 2, rel_tol=1e-9)
    assert math.isclose(n["k_bond_N_per_m"], math.sqrt(3) / 2 * 3.2, rel_tol=1e-9)
