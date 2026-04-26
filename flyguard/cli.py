"""Flyguard command-line interface.

    flyguard selftest                 validate config + interlock truth tables
    flyguard sim       [--config ...] run the full closed-loop simulation
    flyguard gcs       [--config ...] launch the Ground Control Station web UI
    flyguard synth     --out DIR      generate a synthetic training dataset
    flyguard train     --data ...     train the YOLO detector (needs [ml])
    flyguard eval      --weights ...  evaluate a trained model (needs [ml])
    flyguard export    --weights ...  export to ONNX/TensorRT (needs [ml])
    flyguard patrol-plan [--config]   print the generated patrol waypoints
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Optional

from .config import FlyguardConfig, default_config, load_config


def _load(path: Optional[str]) -> FlyguardConfig:
    return load_config(path) if path else default_config()


# --------------------------------------------------------------------------- #
def cmd_selftest(args) -> int:
    from .config import MAX_DWELL_MS, MAX_LASER_POWER_W
    from .laser import InterlockContext, InterlockManager

    cfg = _load(args.config)
    print(f"[selftest] config OK: {cfg.farm_name} | laser {cfg.laser.adapter} "
          f"{cfg.laser.power_w}W/{cfg.laser.dwell_ms}ms (caps {MAX_LASER_POWER_W}W/{MAX_DWELL_MS}ms)")

    ilm = InterlockManager(cfg.safety, cfg.laser)

    # 1) Default-deny: an empty/unsafe context must NOT authorize fire.
    empty = InterlockManager(cfg.safety, cfg.laser).evaluate(InterlockContext())
    assert not empty.passed, "FAIL: empty context authorized fire (not default-deny!)"
    print(f"[selftest] default-deny OK: empty context blocked ({len(empty.failed)} interlocks fail)")

    # 2) A fully-safe context must authorize fire.
    safe = InterlockContext(
        system_armed=True, estop_active=False, hardware_key_present=True, laser_armed=True,
        within_geofence=True, protected_in_frame=False, target_label="horn_fly",
        target_confidence=0.9, target_clear_of_protected=True, target_clear_of_cattle_eye=True,
        range_m=(cfg.safety.min_range_m + cfg.safety.max_range_m) / 2, gimbal_settled=True,
        aim_settled_duration_s=cfg.safety.aim_settle_s + 0.1, beam_on_target=True,
        duty_cycle=0.0, deadman_age_s=0.0,
    )
    res = ilm.evaluate(safe)
    assert res.passed, f"FAIL: safe context blocked: {res.failed}"
    print("[selftest] safe context authorizes fire OK")

    # 3) Each single safety violation must independently block fire.
    import dataclasses
    violations = {
        "estop": dict(estop_active=True),
        "no_hardware_key": dict(hardware_key_present=False),
        "outside_geofence": dict(within_geofence=False),
        "person_in_frame": dict(protected_in_frame=True),
        "not_a_fly": dict(target_label="cattle"),
        "low_confidence": dict(target_confidence=0.0),
        "near_cattle_eye": dict(target_clear_of_cattle_eye=False),
        "range_too_far": dict(range_m=cfg.safety.max_range_m + 5),
        "stale_deadman": dict(deadman_age_s=cfg.safety.deadman_timeout_s + 1),
        "disarmed": dict(laser_armed=False),
    }
    for name, patch in violations.items():
        ctx = dataclasses.replace(safe, **patch)
        r = ilm.evaluate(ctx)
        assert not r.passed, f"FAIL: violation '{name}' did NOT block fire!"
    print(f"[selftest] all {len(violations)} single-violation cases correctly blocked")
    print("[selftest] PASS ✅")
    return 0


def cmd_sim(args) -> int:
    from .orchestrator import Engine
    from .sim import SceneSimulator

    cfg = _load(args.config)
    scene = SceneSimulator(cfg.camera.width, cfg.camera.height,
                           n_cattle=args.cattle, n_flies=args.flies, seed=args.seed)
    if args.person:
        scene.add_person()
    eng = Engine(cfg, scene=scene, audit_path=args.audit, seed=args.seed, dt=args.dt,
                 realtime=args.realtime)
    print(f"[sim] {cfg.farm_name}: {args.flies} flies, {args.cattle} cattle, "
          f"person={args.person}, flight={cfg.flight.adapter}, laser={cfg.laser.adapter}")
    snap = asyncio.run(eng.run(max_ticks=args.max_ticks, auto_arm=True))
    print(f"[sim] final state : {snap.state}")
    print(f"[sim] flies killed: {snap.kills}  (scene confirms {scene.kills})")
    print(f"[sim] safe aborts : {snap.aborts}")
    print(f"[sim] alive flies : {snap.alive_flies}")
    print(f"[sim] audit chain : {'intact' if eng.audit.verify() else 'BROKEN'}")
    if args.person:
        fired_with_person = any(e.fired for e in eng.kill_log)
        print(f"[sim] SAFETY: person present -> fired anyway? {fired_with_person} "
              f"(expected False)")
    return 0


def cmd_gcs(args) -> int:
    from .gcs import run_gcs
    from .sim import SceneSimulator

    cfg = _load(args.config)
    scene = SceneSimulator(cfg.camera.width, cfg.camera.height,
                           n_cattle=args.cattle, n_flies=args.flies, seed=args.seed)
    if args.person:
        scene.add_person()
    print(f"[gcs] http://{cfg.gcs.host}:{cfg.gcs.port}  (Ctrl-C to stop)")
    run_gcs(cfg, scene=scene, audit_path=args.audit)
    return 0


def cmd_synth(args) -> int:
    from .training import synthesize_dataset
    p = synthesize_dataset(args.out, n_train=args.train, n_val=args.val,
                           width=args.width, height=args.height, seed=args.seed)
    print(f"[synth] dataset written -> {p}")
    return 0


def cmd_train(args) -> int:
    from .training.train import train_model
    best = train_model(args.data, base_model=args.model, epochs=args.epochs,
                       imgsz=args.imgsz, batch=args.batch)
    print(f"[train] best weights -> {best}")
    return 0


def cmd_eval(args) -> int:
    import json
    from .training.evaluate import evaluate_model
    report = evaluate_model(args.weights, args.data, imgsz=args.imgsz)
    print(json.dumps(report, indent=2))
    return 0


def cmd_export(args) -> int:
    from .training.export import export_model
    out = export_model(args.weights, fmt=args.format, imgsz=args.imgsz, half=args.half)
    print(f"[export] -> {out}")
    return 0


def cmd_patrol_plan(args) -> int:
    from .flight import generate_patrol
    cfg = _load(args.config)
    plan = generate_patrol(cfg.geofence, cfg.patrol)
    print(f"[patrol] pattern={plan.pattern} waypoints={len(plan)}")
    for i, w in enumerate(plan.waypoints):
        print(f"  {i:3d}: lat={w.lat:.6f} lon={w.lon:.6f} alt={w.alt:.1f} scan={w.scan}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="flyguard", description="Flyguard drone horn-fly laser defense")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_cfg(sp):
        sp.add_argument("--config", help="path to a Flyguard YAML config (default: built-in demo)")

    sp = sub.add_parser("selftest", help="validate config + interlock truth tables")
    add_cfg(sp); sp.set_defaults(func=cmd_selftest)

    sp = sub.add_parser("sim", help="run the full closed-loop simulation")
    add_cfg(sp)
    sp.add_argument("--flies", type=int, default=6)
    sp.add_argument("--cattle", type=int, default=2)
    sp.add_argument("--person", action="store_true", help="put a person in frame (firing must inhibit)")
    sp.add_argument("--max-ticks", type=int, default=6000, dest="max_ticks")
    sp.add_argument("--dt", type=float, default=0.05)
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--realtime", action="store_true")
    sp.add_argument("--audit", help="path to write the audit log JSONL")
    sp.set_defaults(func=cmd_sim)

    sp = sub.add_parser("gcs", help="launch the Ground Control Station web UI")
    add_cfg(sp)
    sp.add_argument("--flies", type=int, default=8)
    sp.add_argument("--cattle", type=int, default=2)
    sp.add_argument("--person", action="store_true")
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--audit", help="path to write the audit log JSONL")
    sp.set_defaults(func=cmd_gcs)

    sp = sub.add_parser("synth", help="generate a synthetic YOLO dataset")
    sp.add_argument("--out", required=True)
    sp.add_argument("--train", type=int, default=200)
    sp.add_argument("--val", type=int, default=40)
    sp.add_argument("--width", type=int, default=640)
    sp.add_argument("--height", type=int, default=480)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=cmd_synth)

    sp = sub.add_parser("train", help="train the YOLO detector (needs [ml])")
    sp.add_argument("--data", required=True, help="path to data.yaml")
    sp.add_argument("--model", default="yolo11n.pt")
    sp.add_argument("--epochs", type=int, default=50)
    sp.add_argument("--imgsz", type=int, default=1280)
    sp.add_argument("--batch", type=int, default=8)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("eval", help="evaluate a trained model (needs [ml])")
    sp.add_argument("--weights", required=True)
    sp.add_argument("--data", required=True)
    sp.add_argument("--imgsz", type=int, default=1280)
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("export", help="export weights to ONNX/TensorRT (needs [ml])")
    sp.add_argument("--weights", required=True)
    sp.add_argument("--format", default="onnx", choices=["onnx", "engine"])
    sp.add_argument("--imgsz", type=int, default=1280)
    sp.add_argument("--half", action="store_true")
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("patrol-plan", help="print generated patrol waypoints")
    add_cfg(sp); sp.set_defaults(func=cmd_patrol_plan)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except AssertionError as e:
        print(str(e), file=sys.stderr)
        return 2
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
