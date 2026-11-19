"""The prediction report, the search, the report page and the local server."""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from disclina import predict as P
from disclina import server
from disclina.web import report_page


def test_search_finds_capsids_by_name_accession_and_id():
    assert any(h["pdb"] == "7VIK" for h in P.search("lambda"))
    assert P.search("7VIK")[0]["pdb"] == "7VIK"
    assert all(h["known"] for h in P.search("herpes"))
    unknown = P.search("1ABC")
    assert unknown[0]["pdb"] == "1ABC" and not unknown[0]["known"]
    assert P.search("") == [] and P.search("zzzzqqq") == []


def test_design_inputs_resolve_t_and_modulus():
    a = P.from_design(lattice="kagome", T=7, R_nm=30, h_nm=2.0, rho=0.9, E_GPa=1.2)
    assert a.hk == (2, 1) and a.T == 7 and a.E_GPa == 1.2 and a.E_anchored
    b = P.from_design(lattice="triangular", T=3, R_nm=14, h_nm=2.5)
    assert b.rho is None and not b.E_anchored and 0.14 < b.E_GPa < 2.8
    c = P.from_design(lattice="triangular", T=3, R_nm=14, h_nm=2.5, k_N_per_m=0.2)
    assert c.E_anchored and "0.2" in c.E_how
    with pytest.raises(ValueError):
        P.from_design(lattice="kagome", T=2, R_nm=30, h_nm=2.0)
    with pytest.raises(ValueError):
        P.from_design(lattice="snub", T=7, R_nm=30, h_nm=2.0)


def test_shape_report_round_trips_and_renders():
    rep = P.predict(design=dict(lattice="triangular", T=3, R_nm=14, h_nm=2.5, E_GPa=1.0), afm=False)
    d = rep.data
    assert 0.0 < d["zeta"]["med"] < 0.3 and d["stiffness"] is None
    assert len(d["meshes"]["shape"]["X"]) > 100 and len(d["meshes"]["shape"]["tris"]) > 100
    assert json.loads(rep.to_json())["T"] == 3
    d["name"] = "</script><b>x"
    page = report_page(d)
    assert "</script><b>x" not in page and "DISCLINA_REPORT = {" in page
    assert "<title>Disclina: &lt;/script&gt;" in page
    assert "Faceting zeta" in rep.summary()


@pytest.mark.slow
def test_stiffness_in_newton_per_metre_scales_with_modulus():
    spec = dict(lattice="triangular", T=3, R_nm=14, h_nm=2.5)
    k = [
        P.run(P.from_design(**spec, E_GPa=E), shape=False, n_steps=20)["stiffness"]["k_with_Nm"]
        for E in (1.0, 2.0)
    ]
    assert k[0] > 0 and k[1] / k[0] == pytest.approx(2.0, rel=1e-6)


def test_local_file_registration(tmp_path):
    src = Path(__file__).resolve().parents[1] / "data" / "structures" / "1A34.cif.gz"
    if not src.exists():
        pytest.skip("structure cache not present")
    from disclina.capsid.pipeline import load, register_local

    ident = register_local(src)
    assert ident == "FILE-1A34" and len(load(ident).rots) == 60


@pytest.fixture()
def live_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=server._worker, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _get(url, host=None):
    req = urllib.request.Request(url, headers={"Host": host} if host else {})
    return urllib.request.urlopen(req, timeout=30)


def test_server_pages_search_and_guards(live_server):
    page = _get(live_server + "/").read().decode()
    assert "Find a capsid" in page and "/*__REPORT__*/null" in page
    hits = json.loads(_get(live_server + "/api/search?q=lambda").read())
    assert any(h["pdb"] == "7VIK" for h in hits)
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(live_server + "/", host="evil.example.com")
    assert e.value.code == 403
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(
            urllib.request.Request(
                live_server + "/api/run",
                data=b'{"mode": "x"}',
                headers={"Content-Type": "application/json"},
            )
        )
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(live_server + "/api/job/deadbeef")
    assert e.value.code == 404


def test_irregular_curve_detection():
    d = np.linspace(0, 1, 21)
    assert not P.irregular_curve(d, 3.0 * d, R0=5.0)
    dip = 3.0 * d
    dip[5:8] *= 0.4
    assert P.irregular_curve(d, dip, R0=5.0)
    assert P.irregular_curve(d[:2], d[:2], R0=5.0)


def test_friendly_errors():
    assert "60 icosahedral copies" in server.friendly(
        RuntimeError("X: no icosahedral operators and no map centre")
    )
    assert "internet" in server.friendly(OSError("urlopen error"))


@pytest.mark.slow
def test_two_protein_report_has_ratio_and_units():
    rep = P.predict(
        design=dict(lattice="kagome", T=3, R_nm=14, h_nm=2.5, E_GPa=1.0, rho=2.0),
        quick=True,
        n_steps=12,
    )
    s = rep["stiffness"]
    assert s["k_with_Nm"] > 0 and s["k_without_Nm"] > 0 and s["ratio"]["median"] > 1.0
    assert s["k_range_Nm"] is None  # modulus was given
    assert len(rep["curves"]["depth_nm"]) == len(rep["curves"]["with_nN"])
    assert "lattice" in rep["meshes"] and "shape" in rep["meshes"]


@pytest.mark.slow
def test_server_runs_a_design_job(live_server):
    body = json.dumps(
        dict(mode="design", design=dict(lattice="triangular", T=3, R_nm=14, h_nm=2.5, E_GPa=1.0))
    ).encode()
    r = urllib.request.urlopen(
        urllib.request.Request(
            live_server + "/api/run", data=body, headers={"Content-Type": "application/json"}
        )
    )
    job = json.loads(r.read())["job"]
    for _ in range(120):
        s = json.loads(_get(f"{live_server}/api/job/{job}").read())
        if s["status"] in ("done", "error"):
            break
        time.sleep(1)
    assert s["status"] == "done", s
    assert s["result"]["stiffness"]["k_with_Nm"] > 0
    assert b"DISCLINA_REPORT = {" in _get(f"{live_server}/api/job/{job}/report.html").read()
