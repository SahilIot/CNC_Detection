"""Phase 5/6: model registry, validation gate, manual deployment and rollback."""
import pytest

from continuous_learning.deployment_manager import DeploymentError, DeploymentManager
from continuous_learning.model_registry import ModelRegistry, RegistryError, sha256
from continuous_learning.validator import Validator


def ok_verifier(path, task, phone_class_id=67, sample=None, device="cpu"):
    return True


@pytest.fixture
def registry(db, tmp_path):
    original = tmp_path / "orig" / "yolo11s-pose.pt"
    original.parent.mkdir()
    original.write_bytes(b"production-v0")
    reg = ModelRegistry(db, tmp_path / "models")
    assert reg.bootstrap({"pose": original, "phone": tmp_path / "missing.pt"}) == ["pose"]
    return reg


def make_candidate(registry, tmp_path, content, passed=True):
    weights = tmp_path / f"{content}.pt"
    weights.write_bytes(content.encode())
    cand = registry.register_candidate("pose", weights, training_job_id=1, dataset_version_id=1)
    return registry.set_validation(cand["id"], {"passed": passed}, passed)


def test_bootstrap_registers_env_model_in_place(registry, tmp_path):
    prod = registry.production("pose")
    assert prod["version"] == 0 and prod["path"].endswith("orig/yolo11s-pose.pt")
    assert registry.production("phone") is None  # missing file is skipped, not invented
    assert registry.bootstrap({"pose": tmp_path / "orig" / "yolo11s-pose.pt"}) == []  # idempotent
    assert registry.history("pose")[0]["action"] == "bootstrap"


def test_engine_paths_map_to_pt(db, tmp_path):
    pt = tmp_path / "m" / "yolo11s.pt"
    pt.parent.mkdir()
    pt.write_bytes(b"x")
    reg = ModelRegistry(db, tmp_path / "models")
    reg.bootstrap({"phone": tmp_path / "m" / "yolo11s.engine"})
    assert reg.production("phone")["path"].endswith("yolo11s.pt")


def test_candidates_never_overwrite_production(registry, tmp_path):
    prod_before = sha256(registry.production("pose")["path"])
    cand = make_candidate(registry, tmp_path, "cand1")
    assert cand["status"] == "candidate" and cand["version"] == 1
    assert "candidates" in cand["path"]
    assert sha256(registry.production("pose")["path"]) == prod_before
    assert not registry.production_file("pose").exists()


def test_approval_rules_and_failed_validation_is_final(registry, tmp_path):
    weights = tmp_path / "unvalidated.pt"
    weights.write_bytes(b"u")
    unvalidated = registry.register_candidate("pose", weights)
    assert unvalidated["state"] == "validation"
    with pytest.raises(RegistryError, match="not been validated"):
        registry.approve(unvalidated["id"], "admin")
    failed = make_candidate(registry, tmp_path, "failed", passed=False)
    assert failed["status"] == "rejected" and failed["state_label"] == "Rejected"
    assert registry.approvals(failed["id"])[0]["actor"] == "system"
    with pytest.raises(RegistryError, match="failed validation"):
        registry.approve(failed["id"], "admin", reason="I really want it")
    good = make_candidate(registry, tmp_path, "good")
    assert good["state"] == "candidate"
    with pytest.raises(RegistryError):
        registry.approve(good["id"], actor="")
    approved = registry.approve(good["id"], "admin", reason="Better on camera 3")
    assert approved["status"] == "approved" and approved["approved_by"] == "admin"


def test_failed_validation_prevents_deployment(registry, db, tmp_path):
    dm = DeploymentManager(db, registry, verifier=ok_verifier)
    failed = make_candidate(registry, tmp_path, "failed", passed=False)
    # Even if the row were forced to 'approved', deployment re-checks validation.
    with db.connect() as conn:
        conn.execute("UPDATE model_versions SET status='approved' WHERE id=?", (failed["id"],))
    with pytest.raises(DeploymentError, match="passed validation"):
        dm.deploy(failed["id"], "admin")
    assert registry.production("pose")["version"] == 0
    assert registry.production("pose")["state"] == "active"


def test_deploy_requires_approval_and_records_history(registry, db, tmp_path):
    dm = DeploymentManager(db, registry, verifier=ok_verifier)
    cand = make_candidate(registry, tmp_path, "cand1")
    with pytest.raises(DeploymentError, match="approved"):
        dm.deploy(cand["id"], "admin")
    assert dm.resolve_model_path("pose", "/env/path.engine") == "/env/path.engine"
    registry.approve(cand["id"], "admin")
    deployed = dm.deploy(cand["id"], "admin")
    assert deployed["status"] == "production"
    assert registry.production_file("pose").read_bytes() == b"cand1"
    assert dm.resolve_model_path("pose", "/env/path.engine") == str(registry.production_file("pose"))
    v0 = registry.get(deployed["previous_version_id"])
    assert v0["status"] == "archived"
    assert [h["action"] for h in registry.history("pose")][:2] == ["deploy", "bootstrap"]


def test_rollback_chain(registry, db, tmp_path):
    dm = DeploymentManager(db, registry, verifier=ok_verifier)
    for name in ("v1", "v2"):
        c = make_candidate(registry, tmp_path, name)
        registry.approve(c["id"], "admin")
        dm.deploy(c["id"], "admin")
    assert registry.production_file("pose").read_bytes() == b"v2"
    assert registry.archive_file("pose", 1).read_bytes() == b"v1"
    back = dm.rollback("pose", "admin")
    assert back["version"] == 1 and registry.production_file("pose").read_bytes() == b"v1"
    back = dm.rollback("pose", "admin")
    assert back["version"] == 0
    assert not registry.production_file("pose").exists()  # back to the .env model
    assert dm.resolve_model_path("pose", "/env/pose.engine") == "/env/pose.engine"
    with pytest.raises(DeploymentError, match="No previous"):
        dm.rollback("pose", "admin")
    assert registry.history("pose")[0]["action"] == "rollback"


def test_failed_verification_keeps_production(registry, db, tmp_path):
    def bad_verifier(path, task, phone_class_id=67, sample=None, device="cpu"):
        raise DeploymentError("inference crashed")
    good = DeploymentManager(db, registry, verifier=ok_verifier)
    c1 = make_candidate(registry, tmp_path, "good")
    registry.approve(c1["id"], "admin")
    good.deploy(c1["id"], "admin")
    c2 = make_candidate(registry, tmp_path, "bad")
    registry.approve(c2["id"], "admin")
    with pytest.raises(DeploymentError, match="inference crashed"):
        DeploymentManager(db, registry, verifier=bad_verifier).deploy(c2["id"], "admin")
    assert registry.production_file("pose").read_bytes() == b"good"
    assert registry.production("pose")["id"] == c1["id"]
    assert registry.history("pose")[0]["status"] == "failed"


def test_failure_after_swap_restores_previous(registry, db, tmp_path):
    calls = {"n": 0}

    def flaky(path, task, phone_class_id=67, sample=None, device="cpu"):
        calls["n"] += 1
        if "production" in str(path):  # candidate file is fine, production copy "breaks"
            raise DeploymentError("CUDA error after swap")
        return True
    c1 = make_candidate(registry, tmp_path, "good")
    registry.approve(c1["id"], "admin")
    DeploymentManager(db, registry, verifier=ok_verifier).deploy(c1["id"], "admin")
    c2 = make_candidate(registry, tmp_path, "flaky")
    registry.approve(c2["id"], "admin")
    with pytest.raises(DeploymentError, match="previous model restored"):
        DeploymentManager(db, registry, verifier=flaky).deploy(c2["id"], "admin")
    assert registry.production_file("pose").read_bytes() == b"good"
    assert registry.history("pose")[0]["action"] == "auto_restore"


def test_tampered_candidate_is_refused(registry, db, tmp_path):
    c = make_candidate(registry, tmp_path, "cand")
    registry.approve(c["id"], "admin")
    with open(c["path"], "ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(DeploymentError, match="checksum"):
        DeploymentManager(db, registry, verifier=ok_verifier).deploy(c["id"], "admin")


# -- validator acceptance ---------------------------------------------------------
def metrics(p, r, m50, m):
    return {"precision": p, "recall": r, "map50": m50, "map50_95": m}


def test_validator_acceptance_rules(cfg):
    cfg.validation_min_map50_95_gain = 0.0
    cfg.validation_max_metric_drop = 0.02
    cfg.validation_max_camera_drop = 0.05
    cfg.validation_max_latency_increase = 0.5
    v = Validator(None, cfg)
    report = {
        "candidate": {"primary": metrics(0.8, 0.7, 0.8, 0.55), "speed": {"latency_ms": 12}},
        "production": {"primary": metrics(0.79, 0.69, 0.78, 0.50), "speed": {"latency_ms": 10}},
        "subsets": {"camera:cam1": {"images": 10, "candidate": metrics(0, 0, 0, 0.6),
                                    "production": metrics(0, 0, 0, 0.58)}},
    }
    assert all(c["passed"] for c in v.acceptance(report))
    # Better overall but much worse on one camera -> rejected.
    report["subsets"]["camera:cam2"] = {"images": 8, "candidate": metrics(0, 0, 0, 0.30),
                                        "production": metrics(0, 0, 0, 0.45)}
    failed = [c["name"] for c in v.acceptance(report) if not c["passed"]]
    assert failed == ["No regression on camera:cam2"]
    # Recall regression and big latency increase are caught too.
    report["subsets"].pop("camera:cam2")
    report["candidate"]["primary"]["recall"] = 0.6
    report["candidate"]["speed"]["latency_ms"] = 30
    failed = {c["name"] for c in v.acceptance(report) if not c["passed"]}
    assert failed == {"No recall regression", "Inference latency"}


def test_false_positive_negative_counts():
    from types import SimpleNamespace
    from continuous_learning.validator import _fp_fn
    results = SimpleNamespace(nt_per_class=[20] + [0] * 66 + [10])
    # 10 phones, recall 0.8 -> 8 found, 2 missed; precision 0.8 -> 2 false alarms.
    assert _fp_fn(results, 67, {"precision": 0.8, "recall": 0.8}) == {
        "ground_truth": 10, "true_positives": 8, "false_positives": 2, "false_negatives": 2}
    assert _fp_fn(results, 0, {"precision": 0.0, "recall": 0.0})["false_negatives"] == 20
    assert _fp_fn(SimpleNamespace(), 0, {"precision": 1, "recall": 1}) is None
