"""Tests for review annotations, duplicate decisions, and verifiable case reports."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

import sentinel.app.core.audit_ledger as audit_ledger_module
from sentinel.app.core.audit_ledger import AuditLedger
from sentinel.app.core.image_loader import get_basic_info
from sentinel.app.core.review import (
    clear_group_decision,
    decision_for_sha,
    filters_from_dict,
    get_group_decisions,
    get_review_state,
    list_saved_searches,
    normalize_note,
    normalize_review_status,
    normalize_tag,
    normalize_tags,
    review_status_counts,
    save_search,
    set_group_decision,
    update_review,
)
from sentinel.app.core.search import ImageSearchFilters, get_image_evidence, search_images
from sentinel.app.database import models, repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db
from sentinel.app.duplicate_detection.exact_hash import ExactDuplicateEngine
from sentinel.app.management.bulk import BulkCleanupPlanner
from sentinel.app.reports.case_report import (
    CaseReportError,
    build_case_report,
    case_report_to_csv_bytes,
    case_report_to_json,
    export_case_report,
    verify_case_report,
)
from sentinel.app.reports.pdf_report import generate_case_report_pdf


def _make_image(path: Path, color=(10, 20, 30), size=(60, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _store(session, path: Path) -> models.Image:
    info = get_basic_info(path)
    return repo.create_image(
        session,
        {
            "path": str(path),
            "file_name": path.name,
            "directory": str(path.parent),
            "extension": path.suffix.lower(),
            "size_bytes": info["size_bytes"],
            "width": info["width"],
            "height": info["height"],
            "color_mode": info["mode"],
            "format": info["format"],
        },
    )


@pytest.fixture
def engine(tmp_path):
    db_engine = create_engine_for(tmp_path / "review.db")
    init_db(db_engine)
    yield db_engine
    db_engine.dispose()


def test_review_normalisation_validation():
    assert normalize_review_status(None) == "unreviewed"
    assert normalize_review_status("") == "unreviewed"
    assert normalize_review_status(" FLAGGED ") == "flagged"
    with pytest.raises(ValueError):
        normalize_review_status("approved")

    assert normalize_tag("  #Review   Me ") == "review me"
    with pytest.raises(ValueError):
        normalize_tag("   ")
    with pytest.raises(ValueError):
        normalize_tag("x" * 65)
    assert normalize_tags(["B, a", "#b", "  "]) == ["a", "b"]
    assert normalize_tags("Payload, #review me, payload") == [
        "payload",
        "review me",
    ]

    assert normalize_note("  hello  ") == "hello"
    assert normalize_note("   ") is None
    with pytest.raises(ValueError):
        normalize_note("x" * 10_001)


def test_update_review_subset_semantics_and_counts(engine, tmp_path):
    folder = tmp_path / "images"
    a = _make_image(folder / "a.png")
    b = _make_image(folder / "b.png", (90, 90, 90))
    with get_session(engine) as session:
        img_a = _store(session, a)
        img_b = _store(session, b)
        session.commit()
        a_id, b_id = img_a.id, img_b.id

        state = get_review_state(session, a_id)
        assert state.review_status == "unreviewed"
        assert state.note is None
        assert state.tags == []

        state = update_review(
            session,
            a_id,
            review_status="in_review",
            note="Check payload",
            tags=["Payload", "#review me", "payload"],
        )
        assert state.review_status == "in_review"
        assert state.note == "Check payload"
        assert state.tags == ["payload", "review me"]
        assert state.reviewed_at is None
        session.commit()

        # Updating only tags leaves status and note untouched.
        state = update_review(session, a_id, tags=["payload"])
        assert state.review_status == "in_review"
        assert state.note == "Check payload"
        assert state.tags == ["payload"]

        # Resolved statuses stamp reviewed_at; unresolved clears it.
        state = update_review(session, a_id, review_status="flagged")
        assert state.review_status == "flagged"
        assert state.reviewed_at is not None
        resolved_at = state.reviewed_at
        state = update_review(session, a_id, review_status="flagged")
        assert state.reviewed_at == resolved_at
        state = update_review(session, a_id, review_status="cleared")
        assert state.reviewed_at is not None
        assert state.review_status == "cleared"
        state = update_review(session, a_id, review_status="unreviewed")
        assert state.reviewed_at is None

        # Explicit None clears note and tags.
        state = update_review(session, a_id, note=None, tags=[])
        assert state.note is None
        assert state.tags == []

        counts = review_status_counts(session)
        assert counts["total"] == 2
        assert counts["unreviewed"] == 2
        assert counts["flagged"] == 0

        update_review(session, b_id, review_status="flagged", tags=["payload"])
        session.commit()
        counts = review_status_counts(session)
        assert counts["flagged"] == 1
        assert counts["unreviewed"] == 1
        assert repo.list_distinct_tags(session) == ["payload"]

        with pytest.raises(LookupError):
            update_review(session, 999999, review_status="flagged")
        with pytest.raises(ValueError):
            update_review(session, a_id, review_status="bogus")


def test_search_and_evidence_expose_review_tags_and_triage(engine, tmp_path):
    folder = tmp_path / "images"
    a = _make_image(folder / "a.png")
    b = _make_image(folder / "b.png", (80, 80, 80))
    c = _make_image(folder / "c.png", (120, 120, 120))
    with get_session(engine) as session:
        img_a = _store(session, a)
        img_b = _store(session, b)
        img_c = _store(session, c)
        session.commit()
        a_id, b_id, c_id = img_a.id, img_b.id, img_c.id
        update_review(session, a_id, review_status="flagged", tags=["payload"])
        update_review(session, b_id, review_status="cleared")
        repo.upsert_triage_result(
            session,
            a_id,
            {"review_priority": "high", "forensic_level": "high", "payload_level": "medium"},
        )
        repo.upsert_triage_result(
            session,
            b_id,
            {"review_priority": "low", "forensic_level": "none", "payload_level": "low"},
        )
        session.commit()

        flagged = search_images(session, ImageSearchFilters(review_status="flagged"))
        assert flagged.total == 1
        row = flagged.rows[0]
        assert row.image.id == a_id
        assert row.review_status == "flagged"
        assert row.tags == ["payload"]
        assert row.review_priority == "high"
        assert row.forensic_level == "high"
        assert row.payload_level == "medium"
        assert row.as_dict()["tags"] == ["payload"]

        cleared = search_images(session, ImageSearchFilters(review_status="cleared"))
        assert [r.image.id for r in cleared.rows] == [b_id]

        unreviewed = search_images(session, ImageSearchFilters(review_status="unreviewed"))
        assert [r.image.id for r in unreviewed.rows] == [c_id]

        tagged = search_images(session, ImageSearchFilters(tag="#PAYLOAD"))
        assert [r.image.id for r in tagged.rows] == [a_id]

        high = search_images(session, ImageSearchFilters(review_priority="high"))
        assert [r.image.id for r in high.rows] == [a_id]
        untriaged = search_images(session, ImageSearchFilters(review_priority="untriaged"))
        assert [r.image.id for r in untriaged.rows] == [c_id]

        evidence = get_image_evidence(session, a_id)
        assert evidence.annotation is not None
        assert evidence.annotation.review_status == "flagged"
        assert evidence.tags == ["payload"]
        assert evidence.triage is not None
        assert evidence.triage.review_priority == "high"


def test_saved_search_roundtrip_and_clamping(engine):
    with get_session(engine) as session:
        filters = ImageSearchFilters(
            query="payload",
            extensions=(".png",),
            review_status="flagged",
            tag="payload",
            review_priority="high",
            min_confidence=0.4,
            duplicates_only=True,
        )
        saved = save_search(
            session,
            "  Flagged   payload ",
            filters,
            sort_by="confidence",
            descending=True,
        )
        session.commit()
        assert saved.name == "Flagged payload"
        assert saved.filters["review_status"] == "flagged"
        assert saved.filters["review_priority"] == "high"
        assert saved.filters["sort_by"] == "confidence"
        assert saved.filters["descending"] is True

        # Saving under the same name updates in place.
        updated = save_search(session, "Flagged payload", ImageSearchFilters(query="x"))
        session.commit()
        assert updated.id == saved.id
        assert len(list_saved_searches(session)) == 1

        rebuilt_filters, sort_by, descending = filters_from_dict(
            {
                "query": "x",
                "review_status": "bogus",
                "review_priority": "extreme",
                "min_confidence": 5,
                "min_size_bytes": -10,
                "extensions": ".png, .jpg",
            }
        )
        assert rebuilt_filters.review_status is None
        assert rebuilt_filters.review_priority is None
        assert rebuilt_filters.min_confidence == 1.0
        assert rebuilt_filters.min_size_bytes == 0
        assert rebuilt_filters.extensions == (".png", ".jpg")
        assert sort_by == "file_name"
        assert descending is False

        with pytest.raises(ValueError):
            save_search(session, "  ", filters)


def test_duplicate_group_decisions_guide_bulk_cleanup_and_survive_rescan(
    engine, tmp_path
):
    folder = tmp_path / "images"
    root = _make_image(folder / "root.png")
    copy_two = folder / "copy2.png"
    copy_two.write_bytes(root.read_bytes())
    copy_three = folder / "copy3.png"
    copy_three.write_bytes(root.read_bytes())

    with get_session(engine) as session:
        first = _store(session, root)
        second = _store(session, copy_two)
        third = _store(session, copy_three)
        session.commit()
        ExactDuplicateEngine(session).build_groups()
        session.commit()
        groups = repo.get_exact_groups(session)
        assert len(groups) == 1
        group = groups[0]
        sha = group.sha256
        group_id = group.id
        ids = {first.id, second.id, third.id}

        planner = BulkCleanupPlanner(session)
        default_plan = planner.plan(scope="exact")
        assert default_plan.total_files == 2

        # dismiss -> skipped entirely
        decision = set_group_decision(session, group_id, "dismiss", note="keep family")
        session.commit()
        assert decision.decision == "dismiss"
        assert decision.content_sha256 == sha
        assert planner.plan(scope="exact").total_files == 0
        assert decision_for_sha(session, sha).note == "keep family"

        # keep a specific copy -> only the other two are proposed
        decision = set_group_decision(
            session, group_id, "keep", keep_image_id=second.id
        )
        session.commit()
        assert decision.keep_image_id == second.id
        plan = planner.plan(scope="exact")
        assert {action.image_id for action in plan.actions} == {first.id, third.id}
        assert all(action.keep_image_id == second.id for action in plan.actions)
        assert all("investigator" in action.reason.lower() for action in plan.actions)

        # keep without a keeper -> all copies kept
        set_group_decision(session, group_id, "keep")
        session.commit()
        assert planner.plan(scope="exact").total_files == 0

        # Invalid inputs are rejected.
        with pytest.raises(ValueError):
            set_group_decision(session, group_id, "delete")
        with pytest.raises(ValueError):
            set_group_decision(session, group_id, "keep", keep_image_id=999999)
        with pytest.raises(ValueError):
            set_group_decision(
                session, group_id, "dismiss", keep_image_id=second.id
            )
        with pytest.raises(LookupError):
            set_group_decision(session, 999999, "dismiss")

        # Decisions are keyed by content SHA-256 and survive a rescan/rebuild.
        set_group_decision(session, group_id, "dismiss")
        session.commit()
        ExactDuplicateEngine(session).build_groups()
        session.commit()
        rebuilt_groups = repo.get_exact_groups(session)
        assert len(rebuilt_groups) == 1
        rebuilt = rebuilt_groups[0]
        decisions = get_group_decisions(session)
        assert decisions[sha].decision == "dismiss"
        assert BulkCleanupPlanner(session).plan(scope="exact").total_files == 0

        # Clearing restores default recommendation behaviour.
        assert clear_group_decision(session, rebuilt.id) is True
        session.commit()
        assert get_group_decisions(session) == {}
        assert BulkCleanupPlanner(session).plan(scope="exact").total_files == 2
        assert ids == set(rebuilt_member_ids(session, rebuilt.id))
        assert clear_group_decision(session, rebuilt.id) is False


def rebuilt_member_ids(session, group_id: int) -> list[int]:
    group = repo.get_exact_group_by_id(session, group_id)
    return [member.image_id for member in group.members]


def test_case_report_manifest_verification_and_exports(
    engine, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        audit_ledger_module, "AUDIT_KEY_PATH", tmp_path / ".audit_key"
    )
    folder = tmp_path / "images"
    root = _make_image(folder / "root.png")
    copy = folder / "copy.png"
    copy.write_bytes(root.read_bytes())
    payload = _make_image(folder / "payload.png", (200, 20, 20))
    secret = b"hidden-secret-payload-bytes"
    with payload.open("ab") as handle:
        handle.write(b"PK\x03\x04" + secret)

    with get_session(engine) as session:
        img_root = _store(session, root)
        img_copy = _store(session, copy)
        img_payload = _store(session, payload)
        session.commit()
        root_id, _copy_id, payload_id = img_root.id, img_copy.id, img_payload.id
        repo.set_ai_result(session, img_payload, "uncertain", 0.55, "v1")
        ExactDuplicateEngine(session).build_groups()
        session.commit()
        group = repo.get_exact_groups(session)[0]
        set_group_decision(
            session, group.id, "keep", keep_image_id=root_id, note="chosen root"
        )
        update_review(
            session,
            payload_id,
            review_status="flagged",
            note="check appended zip",
            tags=["payload", "needs-followup"],
        )
        repo.add_user_action(
            session,
            "quarantine",
            image=None,
            source_path=str(root),
            destination_path=str(tmp_path / "quarantine" / "root.png"),
            details="unit test action",
        )
        session.commit()
        AuditLedger(session).sync()
        session.commit()

        # Run real batch triage so triage + payload sections are populated.
        from sentinel.app.forensics.triage import run_triage

        summary = run_triage(session)
        assert summary.status == "completed"

        report = build_case_report(session)
        serialized = case_report_to_json(report)
        assert "hidden-secret-payload-bytes" not in serialized
        assert report["report_type"] == "sentinel_case_report"
        assert report["summary"]["total_images"] == 3
        assert report["summary"]["exact_duplicate_groups"] == 1
        assert report["summary"]["ai_uncertain_count"] == 1
        assert report["summary"]["payload_finding_count"] >= 1
        assert report["summary"]["audit_status"] == "verified"
        assert report["exact_duplicate_groups"][0]["decision"]["decision"] == "keep"
        assert report["exact_duplicate_groups"][0]["decision"]["keep_file_name"] == "root.png"
        assert len(report["lineage"]["families"]) == 1
        assert len(report["forensic_triage_results"]) == 3
        assert len(report["payload_findings"]) >= 1
        finding = next(
            f for f in report["payload_findings"] if f["image_id"] == payload_id
        )
        assert finding["detected_format"] == "png"
        assert finding["trailing_bytes"] > 0
        assert any(sig["kind"] == "zip_archive" for sig in finding["signatures"])
        annotation = next(
            a for a in report["image_annotations"] if a["image_id"] == payload_id
        )
        assert annotation["review_status"] == "flagged"
        assert annotation["tags"] == ["needs-followup", "payload"]
        assert report["audit_ledger"]["verification"]["status"] == "verified"
        assert report["audit_ledger"]["entry_count"] >= 1
        assert report["manifest"]["algorithm"] == "sha256"

        verification = verify_case_report(report)
        assert verification.valid is True
        assert verification.status == "verified"
        assert verification.content_valid and verification.sections_valid

        # Tamper with one section -> localised mismatch.
        tampered = deepcopy(report)
        tampered["summary"]["total_images"] = 999
        bad = verify_case_report(tampered)
        assert bad.valid is False
        assert bad.content_valid is False
        assert bad.sections_valid is False
        assert bad.mismatched_sections == ["summary"]
        assert any("summary" in problem for problem in bad.problems)

        # Tamper with the manifest digest only.
        bad_manifest = deepcopy(report)
        bad_manifest["manifest"]["content_sha256"] = "0" * 64
        bad = verify_case_report(bad_manifest)
        assert bad.valid is False
        assert bad.content_valid is False

        # Add an unexpected top-level section -> not covered by the manifest.
        extra_content = deepcopy(report)
        extra_content["unexpected"] = {"x": 1}
        bad = verify_case_report(extra_content)
        assert bad.valid is False
        assert bad.content_valid is False
        assert "unexpected" in bad.missing_sections
        assert any("unexpected" in problem for problem in bad.problems)

        # A manifest entry for a section that is absent from the report.
        extra_hash = deepcopy(report)
        extra_hash["manifest"]["section_hashes"]["ghost"] = "0" * 64
        bad = verify_case_report(extra_hash)
        assert bad.valid is False
        assert bad.extra_sections == ["ghost"]

        # Remove the manifest.
        no_manifest = deepcopy(report)
        del no_manifest["manifest"]
        bad = verify_case_report(no_manifest)
        assert bad.valid is False
        assert bad.manifest_present is False

        # Export to disk and verify the file endpoint-style.
        target, exported = export_case_report(session, tmp_path / "case.json")
        assert target.exists()
        assert verify_case_report(target).valid is True
        assert verify_case_report(str(target)).valid is True
        with pytest.raises(CaseReportError):
            verify_case_report(tmp_path / "missing.json")
        tampered_path = tmp_path / "tampered.json"
        tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
        assert verify_case_report(tampered_path).valid is False
        invalid_json = tmp_path / "bad.json"
        invalid_json.write_text("{not json", encoding="utf-8")
        with pytest.raises(CaseReportError):
            verify_case_report(invalid_json)

        csv_bytes = case_report_to_csv_bytes(report)
        csv_text = csv_bytes.decode("utf-8")
        assert "Integrity Manifest" in csv_text
        assert report["manifest"]["content_sha256"] in csv_text
        assert "Forensic Triage Results" in csv_text
        assert "Payload Findings" in csv_text
        assert "Image Annotations" in csv_text
        assert "Audit Ledger Verification" in csv_text
        assert "hidden-secret-payload-bytes" not in csv_text

        pdf_bytes = generate_case_report_pdf(report)
        assert pdf_bytes.startswith(b"%PDF")
        assert len(pdf_bytes) > 2000
