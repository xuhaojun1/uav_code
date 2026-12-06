"""Verify the installed CPU/query runtime, without API calls or generated code.

The fixture tests known geometry. The optional upstream demo fake run tests only
plumbing: its answers/scores are deliberately NOT model-performance evidence.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True, help="New run directory, never overwritten")
    args = parser.parse_args()
    root, output = Path(args.root).resolve(), Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root / "runtime/videocos/install.json").read_text())
    source = Path(manifest["source"])
    blender = Path(manifest["blender"])
    # Query worker uses a stripped environment; no model credentials are supplied.
    os.environ["VIDEOCOS_BLENDER_DIR"] = str(blender)
    os.environ["PATH"] = str(Path(manifest["python"]).parent) + os.pathsep + os.environ.get("PATH", "")
    env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "LC_ALL") if key in os.environ}
    env["VIDEOCOS_BLENDER_DIR"] = str(blender)
    env["VIDEOCOS_EXAMPLES"] = str(Path(manifest["demo"]) / "examples")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    report = {
        "source_commit": manifest["source_commit"], "api_requests": 0,
        "synthetic_is_video_reconstruction": False, "model_performance_measured": False,
        "checks": {}, "demo_ready": manifest["demo_ready"],
        "upstream_docker_update_tests": "not run: Docker/update tasks are outside this installation",
    }

    def run(command, name, cwd=None):
        result = subprocess.run(command, env=env, cwd=cwd, capture_output=True, text=True, timeout=600,
                                check=False)
        (output / f"{name}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"{name} failed, see {output / (name + '.log')}")
        return result.stdout

    try:
        report["blender_version"] = run([str(blender / "blender"), "--version"], "blender_version").splitlines()[0]
        report["ffmpeg_version"] = run([manifest["ffmpeg"], "-version"], "ffmpeg_version").splitlines()[0]
        # The upstream all-demo test expects 45 tasks across T1-T7. Only T1-T4
        # evidence was downloaded, so deselect it rather than misreporting a skip.
        offline = run(
            [manifest["python"], "-m", "pytest", "-q", "-o", "addopts=", "tests/test_offline.py",
             "-k", "not tasks_split_public_from_eval_only"], "upstream_offline", source / "reasoning",
        )
        report["upstream_offline"] = offline.strip()
        fixture = output / "fixture.blend"
        run([str(blender / "blender"), "--background", "--factory-startup", "--disable-autoexec",
             "--threads", "2", "--python", str(Path(__file__).with_name("videocos_query_fixture.py")),
             "--", str(fixture)], "fixture_build")
        before = digest(fixture)
        sys.path.insert(0, str(source / "reasoning"))
        from harness.session import BlenderSession
        from harness.tasks import Task, load_tasks
        from harness.tools import QueryTools

        task = Task("synthetic-query-smoke", "T3", "synthetic", output,
                    {"id": -1, "question": "Distance between ObserverCube and FacingCube, in meters?",
                     "question_type": "object_abs_distance", "options": []}, eval_only={})
        with BlenderSession(fixture, output / "fixture_work", docker=False, cpus=2) as session:
            assert "--disable-autoexec" in session._command()
            tools = QueryTools(session, task)
            offered = [tool["name"] for tool in tools.tools()]
            assert set(offered) == {"scene_inventory", "inspect_entities", "measure_pair",
                                    "viewpoint_relation", "camera_history", "submit_answer"}
            report["checks"]["query_allowlist_and_autoexec_disabled"] = True
            context = tools.context()
            inventory = tools.execute("scene_inventory", {"kind": "mesh", "limit": 10})
            assert inventory["ok"] and inventory["total_matches"] == 3
            report["checks"]["inventory_three_objects"] = True
            pair = tools.execute("measure_pair", {"a": "m1", "b": "m2", "metric": "center", "frame": 1})
            assert pair["ok"] and math.isclose(pair["distance_m"], 5, abs_tol=1e-6), pair
            report["checks"]["center_distance_5m"] = True
            bounds = tools.execute("measure_pair", {"a": "m1", "b": "m2", "metric": "bounds", "frame": 1})
            assert bounds["ok"] and math.isclose(bounds["aabb_surface_distance_proxy"], 3, abs_tol=1e-6)
            report["checks"]["bounds_gap_3m"] = True
            relation = tools.execute("viewpoint_relation", {"observer": "m1", "facing": "m2",
                                                             "subject": "m3", "frame": 1})
            assert relation["ok"] and math.isclose(relation["right_m"], 3, abs_tol=1e-6)
            assert math.isclose(relation["forward_m"], 0, abs_tol=1e-6)
            report["checks"]["subject_is_3m_right"] = True
            pose_last = tools.execute("inspect_entities", {"ids": ["m3"], "frame": 10, "detail": "transform"})
            pose_first = tools.execute("inspect_entities", {"ids": ["m3"], "frame": 1})
            assert pose_last["ok"] and pose_first["ok"]
            assert math.isclose(pose_last["entities"][0]["center"][0], 6, abs_tol=1e-6)
            assert math.isclose(pose_first["entities"][0]["center"][0], 3, abs_tol=1e-6)
            report["checks"]["historical_pose_at_exact_frames"] = True
            history = tools.execute("camera_history", {"frames": [1, 10], "detail": "poses"})
            assert history["ok"], history
            report["checks"]["camera_history"] = True
            for name, arguments in (
                ("run_python", {"code": "raise RuntimeError('must never execute')"}),
                ("reset_scene", {}), ("submit_update", {"summary": "must reject"}),
                ("inspect_entities", {"ids": ["m3"], "frame": 11}),
                ("inspect_entities", {"ids": ["unknown"]}),
            ):
                assert tools.execute(name, arguments)["ok"] is False
            report["checks"]["updates_invalid_frames_unknown_ids_rejected"] = True
            answer = tools.execute("submit_answer", {"text": "5 meters"})
            assert answer["accepted"] and answer["submission"]["text"] == "5"
            report["checks"]["answer_submission"] = True
            (output / "query_trace.json").write_text(json.dumps(
                {"context": context, "inventory": inventory, "pair": pair, "bounds": bounds,
                 "relation": relation, "pose_last": pose_last, "pose_first": pose_first,
                 "history": history, "answer": answer}, indent=2,
            ) + "\n")
        assert digest(fixture) == before
        report["checks"]["input_scene_unchanged"] = True
        if manifest["demo_ready"]:
            examples = Path(manifest["demo"]) / "examples"
            tasks = load_tasks(examples, ["T1", "T2", "T3", "T4"])
            assert tasks and all(task.kind == "query" for task in tasks)
            for task in tasks:
                assert "eval_only" not in task.public and "video" not in task.public
                assert "ground_truth" not in json.dumps(task.public)
            evidence = {str(task.scene_blend): digest(task.scene_blend) for task in tasks}
            run([manifest["python"], "run.py", "--examples", str(examples), "--out", str(output / "fake"),
                 "--families", "T1,T2,T3,T4", "--no-docker", "--fake", "--jobs", "1"],
                "upstream_fake", source / "reasoning")
            fake = json.loads((output / "fake/summary.json").read_text())
            assert fake["status"] == {"completed": len(tasks)}, fake["status"]
            assert all(digest(path) == value for path, value in evidence.items())
            report["demo_fake"] = {"tasks": len(tasks), "status": fake["status"],
                                   "api_requests": 0, "scripted_turns": fake["requests"],
                                   "scores_are_meaningless": True}
            report["checks"]["demo_evidence_unchanged"] = True
            report["checks"]["query_tasks_public_eval_split"] = True
        report["status"] = "passed"
    except Exception as exc:
        report["status"], report["error"] = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (output / "smoke_summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
