"""Example 10: Living Entropy -> Voronoi Fracture -> Cascading Fire/Flood DAG -> Thermal IR, Evacuation & 3D Acoustics."""

from __future__ import annotations

import json

from sillage.runtime.actors.evacuation import EvacuationEngine
from sillage.runtime.actors.living_entropy import apply_living_entropy
from sillage.runtime.disturbances.acoustics import AcousticPropagationEngine
from sillage.runtime.disturbances.fire_thermal import FireThermalEngine
from sillage.runtime.disturbances.flood_hydro import FloodHydroEngine
from sillage.worldgen.damage.causal_planner import DisasterEventSpec, plan_causal_disaster
from sillage.worldgen.damage.hazard_dag import apply_hazard_dag_to_spec, default_cascading_dag
from sillage.worldgen.modular.building_v2 import build_v2_building


def main() -> None:
    l1, meta = build_v2_building(theme="hospital_clinic", seed=9201, dressing="rich")
    l2, ent_ledger = apply_living_entropy(l1, time_of_day="afternoon_cluttered", aging_days=7, entropy_level=0.7, seed=9201)

    upper = next(r for r in l2.structure.rooms if r.floor_index == 1 and r.room_type not in ("corridor", "stairwell"))
    l3, _ = plan_causal_disaster(
        l2,
        [DisasterEventSpec(event_id="eq_v02", kind="floor_slab_breach", target_room_id=upper.room_id, fracture_style="voronoi", seed=9201)],
    )
    dag = default_cascading_dag(l3, hazards=("earthquake", "fire", "flood"), seed=9201)
    l3, dag_meta = apply_hazard_dag_to_spec(l3, dag)

    fire = FireThermalEngine(l3)
    flood = FloodHydroEngine(l3)
    for t in range(1, 61):
        fire.step(float(t), dt=1.0)
        flood.step(float(t), dt=1.0)

    fire_room = next(n["target_room_id"] for n in dag_meta["schedule"] if n["kind"] == "fire")
    flood_room = next(n["target_room_id"] for n in dag_meta["schedule"] if n["kind"] == "flood")
    temp_map, ir_rgb = fire.render_thermal_ir_frame(
        eye_xyz=(2.0, 6.8, 1.6),
        look_xyz=(12.0, 6.8, 1.4),
        actor_positions=[(6.0, 6.8, 0.0)],
    )
    buoy = flood.compute_buoyancy_and_drag(
        room_id=flood_room,
        prop_mass_kg=4.0,
        prop_size_xyz=(0.55, 0.55, 0.45),
        prop_bottom_z=0.0,
    )

    evac = EvacuationEngine(l3)
    evac.register_occupant("occ_1", fire_room, role="nurse")
    evac.register_occupant("occ_2", upper.room_id, role="patient")
    blocked_stairs = {r.room_id for r in l3.structure.rooms if r.room_type == "stairwell" and r.floor_index == 1}
    evac_res = evac.trigger_and_step(fire_engine=fire, flood_engine=flood, blocked_rooms=blocked_stairs)

    acoustics = AcousticPropagationEngine(l3)
    acoustics.add_emitter("call_1", kind="survivor_call", room_id=upper.room_id, pos_xyz=(3.5, 2.5, 3.5), spl_1m_db=82.0)
    snd = acoustics.query_sound_field((3.5, 2.5, 1.2))

    print(
        json.dumps(
            {
                "l1_props": meta["dressing_summary"]["total_props"],
                "entropy_doors_changed": ent_ledger["doors_changed_count"],
                "fire_room_temp_c": fire.states[fire_room].temp_upper_c,
                "fire_soot_exposure": round(fire.states[fire_room].soot_exposure, 3),
                "sprinklers_triggered": len(fire.sprinkler_events),
                "thermal_ir_peak_c": round(float(temp_map.max()), 1),
                "thermal_ir_shape": list(ir_rgb.shape),
                "flood_room_depth_m": round(flood.states[flood_room].depth_m, 3),
                "chair_floating": buoy["floating"],
                "evacuating": evac_res["evacuating_count"],
                "trapped": evac_res["trapped_count"],
                "breach_sound_spl_db": snd["total_spl_db"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
