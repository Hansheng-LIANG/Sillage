"""Comprehensive unit tests for Stage 1 (decoupled WorldEnv & agents),
Stage 2 (AssetProvider, Hunyuan3D 2.0, physics ingest QA), and
Stage 3 (CubiCasa5k/RPLAN floorplan templates, mutator, polygon language & VLM import).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom

from sillage.assets.ingest import ingest_asset, qa_asset_usd
from sillage.assets.providers import (
    DropInMeshProvider,
    Hunyuan3DProvider,
    RawAssetRequest,
)
from sillage.assets.registry import AssetRegistry
from sillage.authoring.floorplan_import import import_floorplan_image
from sillage.authoring.language import design_floor
from sillage.authoring.world_builder import WorldBuilder
from sillage.recorder.replay import frames, validate
from sillage.recorder.stream_writer import Streams
from sillage.runtime.embodiments.base import CameraPoseCommand, HighLevelCommand
from sillage.runtime.embodiments.diff_drive import DiffDriveAgent
from sillage.runtime.embodiments.free_camera import FreeCameraAgent
from sillage.runtime.embodiments.registry import create
from sillage.runtime.world_env import WorldEnv
from sillage.runtime.world_state import BodyRecorder, WorldState
from sillage.specs.scenario import EmbodimentSpec
from sillage.verification.audit import audit
from sillage.worldgen.indoor_compiler import compile_indoor_world
from sillage.worldgen.templates import (
    from_cubicasa_svg,
    from_rplan_mask,
    get_builtin_template,
    list_builtin_templates,
    mutate_template,
)


def _write_test_glb(path: Path, size_xyz=(1.0, 2.0, 0.8)) -> Path:
    """Write a minimal valid binary glTF 2.0 (.glb) box mesh in Y-up coordinates."""
    sx, sy, sz = size_xyz  # Y is up in glTF
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float32,
    )
    indices = np.array(
        [
            0, 2, 1, 0, 3, 2,
            4, 5, 6, 4, 6, 7,
            0, 1, 5, 0, 5, 4,
            2, 3, 7, 2, 7, 6,
            0, 4, 7, 0, 7, 3,
            1, 2, 6, 1, 6, 5,
        ],
        dtype=np.uint16,
    )
    v_bytes = verts.tobytes()
    i_bytes = indices.tobytes()
    # Pad vertex buffer to 4 bytes
    while len(v_bytes) % 4:
        v_bytes += b"\x00"
    while len(i_bytes) % 4:
        i_bytes += b"\x00"
    bin_blob = v_bytes + i_bytes
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(verts.tobytes())},
            {"buffer": 0, "byteOffset": len(v_bytes), "byteLength": len(indices.tobytes())},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": verts.min(axis=0).tolist(),
                "max": verts.max(axis=0).tolist(),
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": len(indices),
                "type": "SCALAR",
            },
        ],
        "materials": [
            {"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.5, 0.8, 1.0], "roughnessFactor": 0.4}}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
    }
    json_bytes = json.dumps(gltf).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    c0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    c1 = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    path.write_bytes(header + c0 + c1)
    return path


# ---------------------------------------------------------------------------
# Stage 1: Decoupled WorldEnv, FreeCamera, DiffDrive, Interventions, Streams
# ---------------------------------------------------------------------------


def test_stage1_decoupled_world_env_multi_agent_and_snapshot(tmp_path):
    wb = WorldBuilder("decoupled_demo", seed=7)
    fl = wb.add_floor("main")
    fl.add_room("room_a", "living_room", bounds_xy=((0, 0), (6, 5)))
    fl.add_room("room_b", "study", bounds_xy=((6, 0), (11, 5)))
    fl.connect("room_a", "room_b", (6, 2.5), width_m=1.4, door_mode="closed_pushable")
    wb.add_object(
        "box_1",
        "room_a",
        "cardboard_box",
        placement="explicit",
        pose_xyz_yaw=(3.0, 2.5, 0.0, 0.0),
        physics_mode="dynamic_pushable",
        mass_kg=4.0,
    )
    world_dir = tmp_path / "world"
    compile_indoor_world(wb.build(), AssetRegistry([]), world_dir)

    cam_spec = EmbodimentSpec(name="free_camera", control_hz=30, params={"eye_height_m": 1.4})
    car_spec = EmbodimentSpec(name="diff_drive", control_hz=30)
    cam_agent = create(cam_spec, (1.5, 2.5, 0.0), seed=42)
    car_agent = create(car_spec, (2.0, 1.5, 0.0), seed=42)
    assert isinstance(cam_agent, FreeCameraAgent)
    assert isinstance(car_agent, DiffDriveAgent)
    assert not cam_agent.owns_stage and not car_agent.owns_stage

    env = WorldEnv(world_dir, hz=30)
    env.mount_agent(cam_agent, agent_id="cam_probe")
    env.mount_agent(car_agent, agent_id="rover")
    env.load(stage_only=True)
    assert env.world_root == "/World"

    static_cam = env.attach_camera("overview", (1.0, 1.0, 2.5), lookat_xyz=(5.0, 2.5, 1.0))
    assert env.stage.GetPrimAtPath(static_cam).IsA(UsdGeom.Camera)
    assert env.stage.GetPrimAtPath(cam_agent.camera_path).IsA(UsdGeom.Camera)
    assert env.stage.GetPrimAtPath(car_agent.camera_path).IsA(UsdGeom.Camera)

    env.reset()
    assert env.query.agent_room("cam_probe") == "room_a"
    assert env.query.agent_room("rover") == "room_a"

    # Direct world intervention (dim room_a lights)
    ev = env.intervene("light", "room_a", 0.2, duration=2.0)
    assert ev["id"].startswith("intervention_")

    for _ in range(15):
        out, _ = env.step(
            agent_commands={
                "cam_probe": CameraPoseCommand(vx=1.0, vy=0.0, vz=0.0, wz=0.0, mode="velocity"),
                "rover": HighLevelCommand(vx=0.6, vy=0.0, wz=0.2, mode="walk"),
            }
        )
        assert "cam_probe" in out and "rover" in out

    snap = env.snapshot()
    snap_path = tmp_path / "mid.json"
    snap.save(snap_path)
    saved_cam_pos = cam_agent.telemetry().root_pos_w
    saved_car_pos = car_agent.telemetry().root_pos_w

    # Advance further and then restore back to exact midpoint
    for _ in range(10):
        env.step(
            agent_commands={
                "cam_probe": CameraPoseCommand(pos_xyz=(8.5, 2.5, 1.4), lookat_xyz=(10.0, 2.5, 1.0), mode="pose"),
                "rover": HighLevelCommand(vx=0.8, vy=0.0, wz=-0.4, mode="walk"),
            }
        )
    assert env.query.agent_room("cam_probe") == "room_b"

    loaded = WorldState.load(snap_path, env)
    env.restore(loaded)
    assert env.clock.tick == 15
    assert math.dist(cam_agent.telemetry().root_pos_w, saved_cam_pos) < 1e-6
    assert math.dist(car_agent.telemetry().root_pos_w, saved_car_pos) < 1e-6
    env.close()


def test_stage1_generalized_hdf5_streams_and_read_episode(tmp_path):
    wb = WorldBuilder("stream_world", seed=11)
    wb.add_floor("main").add_room("living", "living_room", bounds_xy=((0, 0), (6, 5)))
    world_dir = tmp_path / "world_stream"
    compile_indoor_world(wb.build(), AssetRegistry([]), world_dir)

    env = WorldEnv(world_dir, hz=20)
    cam = FreeCameraAgent(spawn=(2.0, 2.0, 0.0), control_hz=20)
    env.mount_agent(cam, agent_id="free_camera")
    env.load(stage_only=True)
    env.reset()

    ep_dir = tmp_path / "ep_cam"
    streams = Streams(
        ep_dir,
        {
            "world": "stream_world",
            "world_path": str(world_dir.resolve()),
            "control_hz": 20.0,
            "policy_dt": 0.05,
        },
    )
    bodies = BodyRecorder(env, streams, group_key="world/bodies")
    for tick in range(1, 11):
        tel, _ = env.step(HighLevelCommand(vx=0.5, vy=0.0, wz=0.0))
        bodies.sample(tick)
        streams.append(
            "agents/free_camera",
            tick,
            pose=np.asarray([*tel.root_pos_w, *tel.root_quat_wxyz], dtype=np.float32),
            command=np.asarray([0.5, 0.0, 0.0], dtype=np.float32),
        )
        if tick % 2 == 0:
            streams.append(
                "cameras/front",
                tick,
                rgb=np.zeros((8, 8, 3), dtype=np.uint8),
                depth=np.ones((8, 8), dtype=np.float32),
            )
    streams.close(complete=True)

    summary = validate(ep_dir / "streams.h5")
    assert summary["agents/free_camera"] == 10
    assert summary["cameras/front"] == 5
    paired = list(frames(ep_dir / "streams.h5"))
    assert len(paired) == 5
    assert int(paired[0][0]["tick"]) == 2 and int(paired[0][1]["tick"]) == 2

    # Offline read via examples/read_episode.py
    import importlib.util

    spec_mod = importlib.util.spec_from_file_location("read_episode", Path("examples/read_episode.py"))
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    rec = mod.read(ep_dir, 0.25, world=world_dir)
    assert rec["agent_stream"] == "agents/free_camera"
    assert rec["camera_stream"] == "cameras/front"
    assert rec["room"] == "living"
    env.close()


# ---------------------------------------------------------------------------
# Stage 2: AssetProvider, Hunyuan3D 2.0 client, Physics Ingest & QA
# ---------------------------------------------------------------------------


def test_stage2_glb_ingest_qa_and_world_compilation(tmp_path):
    # Create a Y-up GLB mesh (arbitrary scale: 2m wide, 4m tall in Y, 1.5m deep)
    raw_glb = _write_test_glb(tmp_path / "raw_monitor.glb", size_xyz=(2.0, 4.0, 1.5))
    provider = DropInMeshProvider(source_name="gen3d")
    req = RawAssetRequest(
        category="medical_monitor",
        asset_name="vital_monitor_01",
        prompt="hospital vital signs monitor",
        target_height_m=1.40,
        metadata={"input_path": str(raw_glb)},
    )
    bundle = provider.fetch(req, tmp_path / "staging")
    reg_path = tmp_path / "registry" / "asset_index.json"
    entry = ingest_asset(bundle, tmp_path / "assets" / "gen3d", registry_path=reg_path)

    assert entry.source == "gen3d"
    assert entry.category == "medical_monitor"
    qa = qa_asset_usd(Path(entry.usd_path))
    assert qa["passed"], qa["errors"]
    # Grounded strictly at z = 0 and scaled to 1.40 m tall
    assert abs(qa["aabb_min"][2]) < 0.005
    assert abs(qa["size_xyz"][2] - 1.40) < 0.02
    assert len(entry.extra["support_surfaces"]) >= 1

    # Also test open-furniture compound collider generation (lab_bench)
    bench_glb = _write_test_glb(tmp_path / "raw_bench.glb", size_xyz=(2.0, 0.9, 1.0))
    bench_bundle = provider.fetch(
        RawAssetRequest(
            category="lab_bench",
            asset_name="chem_bench_01",
            target_size_xyz=(1.8, 0.8, 0.85),
            metadata={"input_path": str(bench_glb)},
        ),
        tmp_path / "staging",
    )
    bench_entry = ingest_asset(bench_bundle, tmp_path / "assets" / "gen3d", registry_path=reg_path)
    assert bench_entry.extra["collider_mode"] == "compound_boxes"
    assert bench_entry.extra["qa"]["collider_count"] == 5  # tabletop + 4 legs

    # Verify AssetRegistry.load + build discovers gen3d assets and compiles cleanly into a world
    reg = AssetRegistry.load(reg_path)
    assert reg.find_prop("medical_monitor") is not None
    wb = WorldBuilder("clinic_with_gen3d", seed=5)
    wb.add_floor("main").add_room("exam", "clinic_room", bounds_xy=((0, 0), (6, 5)))
    wb.add_object(
        "mon_1",
        "exam",
        "medical_monitor",
        asset_id=entry.asset_id,
        placement="explicit",
        pose_xyz_yaw=(2.0, 2.5, 0.0, 0.0),
    )
    wb.add_object(
        "bench_1",
        "exam",
        "lab_bench",
        asset_id=bench_entry.asset_id,
        placement="explicit",
        pose_xyz_yaw=(4.2, 2.5, 0.0, 0.0),
    )
    out_world = tmp_path / "compiled_clinic"
    compile_indoor_world(wb.build(), reg, out_world)
    assert audit(out_world)["passed"]


def test_stage2_hunyuan3d_provider_mocked_pipeline(tmp_path, monkeypatch):
    glb_bytes = _write_test_glb(tmp_path / "hy3d_sample.glb", size_xyz=(1.0, 1.8, 0.9)).read_bytes()

    class _Resp:
        status_code = 200
        content = glb_bytes

        def raise_for_status(self):
            return None

    captured = {}

    def _fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        return _Resp()

    monkeypatch.setattr("requests.post", _fake_post)
    provider = Hunyuan3DProvider(base_url="http://127.0.0.1:8081")
    req = RawAssetRequest(
        category="fume_hood",
        prompt="laboratory chemical fume hood",
        target_height_m=2.15,
        seed=99,
    )
    bundle = provider.fetch(req, tmp_path / "hy_raw")
    assert captured["url"] == "http://127.0.0.1:8081/generate"
    assert captured["payload"]["text"] == "laboratory chemical fume hood"
    assert bundle.metadata["generator"] == "hunyuan3d_2.0"

    entry = ingest_asset(bundle, tmp_path / "hy_assets")
    assert entry.extra["qa"]["passed"]
    assert abs(entry.extra["size_xyz_m"][2] - 2.15) < 0.02


# ---------------------------------------------------------------------------
# Stage 3: Builtin real templates, CubiCasa5k, RPLAN, Mutator, Polygon VLM
# ---------------------------------------------------------------------------


def test_stage3_builtin_real_templates_compile_and_audit(tmp_path):
    names = list_builtin_templates()
    assert len(names) >= 6
    for tid in names:
        tpl = get_builtin_template(tid)
        spec = tpl.to_world_spec(seed=42, density="normal", furnish=True)
        out = tmp_path / tid
        manifest = compile_indoor_world(spec, AssetRegistry([]), out)
        assert manifest.verification.connectivity_ratio == 1.0, tid
        report = audit(out)
        assert report["passed"], (tid, report)
        # Confirm visual-only baseboards were emitted cleanly without breaking audit
        stage = Usd.Stage.Open(str(out / "world.usda"))
        baseboards = [p for p in stage.Traverse() if p.GetName().startswith("Baseboard_")]
        assert len(baseboards) > 0


def test_stage3_template_mutator(tmp_path):
    base = get_builtin_template("real_apt_2br_lshape")
    mut = mutate_template(
        base,
        seed=17,
        scale_xy=(1.1, 0.95),
        mirror_x=True,
        rotate_90=1,
        open_plan_prob=1.0,
        theme="industrial_loft",
        suffix="loft",
    )
    spec = mut.to_world_spec(seed=17, density="cluttered")
    out = tmp_path / "mutated_apt"
    manifest = compile_indoor_world(spec, AssetRegistry([]), out)
    assert manifest.verification.connectivity_ratio == 1.0
    assert audit(out)["passed"]


def test_stage3_cubicasa5k_svg_converter(tmp_path):
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="900">
      <g class="Space Entry"><polygon points="0,0 240,0 240,240 0,240"/></g>
      <g class="Space Kitchen"><polygon points="0,240 240,240 240,600 0,600"/></g>
      <g class="Space LivingRoom"><polygon points="240,0 760,0 760,420 240,420"/></g>
      <g class="Space Bedroom"><polygon points="240,420 760,420 760,760 240,760"/></g>
      <g class="Space Bath"><polygon points="0,600 240,600 240,760 0,760"/></g>
      <g class="Door"><polygon points="235,100 245,100 245,200 235,200"/></g>
    </svg>"""
    svg_dir = tmp_path / "sample_1042"
    svg_dir.mkdir()
    svg_path = svg_dir / "model.svg"
    svg_path.write_text(svg, encoding="utf-8")

    tpl = from_cubicasa_svg(svg_path, pixels_per_meter=100.0)
    assert tpl.source == "cubicasa5k"
    assert len(tpl.rooms) == 5
    assert len(tpl.openings) >= 4
    out = tmp_path / "cubi_world"
    manifest = compile_indoor_world(tpl.to_world_spec(seed=1), AssetRegistry([]), out)
    assert manifest.verification.connectivity_ratio == 1.0
    assert audit(out)["passed"]


def test_stage3_rplan_mask_converter(tmp_path):
    # Synthetic 256x256 RPLAN 3-channel mask (G=room type, B=instance id)
    mask = np.full((256, 256, 3), 255, dtype=np.uint8)
    mask[:, :, 2] = 0

    def fill(y0, y1, x0, x1, sem_id, inst_id):
        mask[y0:y1, x0:x1, 1] = sem_id
        mask[y0:y1, x0:x1, 2] = inst_id

    fill(30, 110, 30, 120, 0, 1)   # living_room
    fill(30, 110, 120, 190, 2, 2)  # kitchen
    fill(110, 185, 30, 110, 1, 3)  # master bedroom
    fill(110, 185, 110, 160, 3, 4) # bathroom
    fill(110, 185, 160, 190, 10, 5) # entryway
    # Door pixels (17) along living-bedroom shared wall
    mask[109:112, 60:75, 1] = 17

    png = tmp_path / "000123.png"
    Image.fromarray(mask).save(png)

    tpl = from_rplan_mask(png)
    assert tpl.source == "rplan"
    assert len(tpl.rooms) >= 4
    out = tmp_path / "rplan_world"
    manifest = compile_indoor_world(tpl.to_world_spec(seed=2), AssetRegistry([]), out)
    assert manifest.verification.connectivity_ratio == 1.0
    assert audit(out)["passed"]


def test_stage3_polygon_language_and_floorplan_vlm_import(tmp_path):
    class _StubClient:
        model = "qwen4-stub"

        def _chat(self, messages, temperature=0.1, max_tokens=2000):
            return json.dumps(
                {
                    "rooms": [
                        {
                            "id": "lounge",
                            "type": "living_room",
                            "polygon": [[0, 0], [8, 0], [8, 4], [5, 4], [5, 7], [0, 7]],
                        },
                        {"id": "study", "type": "study", "bounds": [[5, 4], [8, 7]]},
                    ],
                    "doors": [{"rooms": ["lounge", "study"], "center": [6.5, 4.0], "width": 1.3}],
                    "anchors": [{"id": "spawn", "room": "lounge", "xyz": [2.0, 2.0, 0.0]}],
                }
            )

    spec, _ = design_floor(_StubClient(), "L-shaped lounge with study", "poly_lang")
    out = tmp_path / "poly_lang_world"
    compile_indoor_world(spec, AssetRegistry([]), out)
    assert audit(out)["passed"]

    # Also test VLM floorplan image importer
    dummy_img = tmp_path / "plan.png"
    Image.new("RGB", (64, 64), color=(240, 240, 240)).save(dummy_img)
    tpl, _ = import_floorplan_image(_StubClient(), dummy_img, "vlm_office_01", archetype="office")
    assert tpl.source == "vlm_import"
    assert len(tpl.rooms) == 2
