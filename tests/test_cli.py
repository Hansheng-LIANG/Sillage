"""End-to-end CLI tests verifying Tier 0 (pure Python) and Tier 1 (pure OpenUSD) workflows."""

from __future__ import annotations

import json
from pathlib import Path

from sillage.cli import main


def test_cli_themes_plan_and_schema_export(tmp_path: Path, capsys) -> None:
    assert main(["themes"]) == 0
    themes_data = json.loads(capsys.readouterr().out)
    assert len(themes_data) == 6
    assert all(r["theme"] == r["reverse_inferred_theme"] for r in themes_data)

    plan_file = tmp_path / "plan.json"
    assert main(["plan", "--theme", "retail_mall", "--out", str(plan_file)]) == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["inferred_theme"] == "retail_mall"
    assert plan_file.is_file()

    schema_dir = tmp_path / "schemas"
    assert main(["schema", "export", "--out", str(schema_dir)]) == 0
    schema_out = json.loads(capsys.readouterr().out)
    assert len(schema_out["exported"]) == 6
    for p in schema_out["exported"]:
        assert Path(p).is_file()


def test_cli_full_l1_l2_l3_inspect_pipeline(tmp_path: Path, capsys) -> None:
    l1_dir = tmp_path / "L1"
    live_dir = tmp_path / "live"
    l3_dir = tmp_path / "L3"

    assert main(["build", "--theme", "hospital_clinic", "--procedural-only", "--out", str(l1_dir)]) == 0
    b_out = json.loads(capsys.readouterr().out)
    assert b_out["theme"] == "hospital_clinic"
    assert b_out["irregular_rooms"] >= 1

    assert (
        main(
            [
                "run",
                "--spec",
                str(l1_dir),
                "--duration",
                "90",
                "--snapshot-at",
                "45",
                "--procedural-only",
                "--out",
                str(live_dir),
            ]
        )
        == 0
    )
    r_out = json.loads(capsys.readouterr().out)
    assert r_out["resource_contentions"] >= 1
    assert r_out["moved_props"] >= 1

    assert (
        main(
            [
                "branch",
                "--l2",
                str(live_dir / "L2_snapshot"),
                "--l1",
                str(l1_dir),
                "--procedural-only",
                "--out",
                str(l3_dir),
            ]
        )
        == 0
    )
    br_out = json.loads(capsys.readouterr().out)
    assert br_out["all_l4_verified"] is True
    assert br_out["continuous_l2_occupants"] == 6

    assert main(["inspect", "--world", str(l3_dir)]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["theme"] == "hospital_clinic"
    assert "floor_0_traversability" in insp

    assert main(["inspect", "--diff", str(l1_dir), str(live_dir / "L2_snapshot"), str(l3_dir)]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["L1_to_L2_changed_count"] >= 1
    assert diff_out["L2_to_L3_changed_count"] >= 1
