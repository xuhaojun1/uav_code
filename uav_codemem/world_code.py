"""Deterministic typed Python memory artifacts and a small read-only query DSL.

No LLM writes executable world state. Artifact source must exactly match the
trusted compiler's output before loading; arbitrary query Python is interpreted,
never passed to exec/eval. This is a code-native engineering prototype, not a
claim that templated Python outperforms a data view with the same operations.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from dataclasses import asdict, replace
from pathlib import Path

from .world_memory import SCHEMA, Evidence, WorldConfig, WorldState, WorldView


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _constructor(name, data):
    return name + "(" + ", ".join(f"{key}={value!r}" for key, value in data.items()) + ")"


def render_world_code(view):
    lines = [
        "# Deterministically compiled evidence-backed world memory. Not model-generated Python.",
        "from uav_codemem.world_memory import (",
        "    EntityFact, Observation, Resolution, SceneNote, WorldConfig, WorldState, WorldView,",
        ")",
        f"SCHEMA = {SCHEMA!r}",
        "CONFIG = " + _constructor("WorldConfig", asdict(view.config)),
        "STATE = WorldState(",
        "    facts=(",
    ]
    for fact in view.state.facts:
        observation = _constructor("Observation", asdict(fact.observation))
        lines.append(
            f"        EntityFact({fact.entity_id!r}, {observation}, {fact.revision!r}, {fact.association!r}),"
        )
    lines.extend(["    ),", "    resolutions=("])
    lines.extend(
        "        " + _constructor("Resolution", asdict(patch)) + "," for patch in view.state.resolutions
    )
    lines.extend(["    ),", "    notes=("])
    lines.extend("        " + _constructor("SceneNote", asdict(note)) + "," for note in view.state.notes)
    lines.extend(
        [
            "    ),",
            ")",
            f"WORLD = WorldView(STATE, CONFIG, as_of={view.as_of!r}, revision={view.revision!r})",
            "",
        ]
    )
    return "\n".join(lines)


def compile_world(view, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = {
        "schema": SCHEMA,
        "revision": view.revision,
        "as_of": view.as_of,
        "config": asdict(view.config),
        "state": view.state.to_dict(),
    }
    state_bytes = (
        json.dumps(state, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    source = render_world_code(view).encode()
    (output / "state.json").write_bytes(state_bytes)
    (output / "world.py").write_bytes(source)
    manifest = {
        "schema": SCHEMA,
        "state_sha256": _hash(state_bytes),
        "code_sha256": _hash(source),
        "revision": view.revision,
        "as_of": view.as_of,
        "compiler": "deterministic-typed-v1",
        "model_generated": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_world(output):
    """Execute only compiler-verified typed state source; no generic Python loader."""
    output = Path(output).resolve()
    manifest = json.loads((output / "manifest.json").read_text())
    for filename in ("state.json", "world.py"):
        if (output / filename).stat().st_size > 32 * 1024 * 1024:
            raise ValueError("World artifact exceeds the V1 size limit")
    state_bytes, source = (output / "state.json").read_bytes(), (output / "world.py").read_bytes()
    if manifest.get("schema") != SCHEMA or manifest.get("state_sha256") != _hash(state_bytes):
        raise ValueError("World state hash/schema mismatch")
    if manifest.get("code_sha256") != _hash(source):
        raise ValueError("World code hash mismatch")
    data = json.loads(state_bytes)
    if data["schema"] != SCHEMA:
        raise ValueError("World schema mismatch")
    view = WorldView(
        WorldState.from_dict(data["state"]), WorldConfig(**data["config"]), data["as_of"], data["revision"]
    )
    if source != render_world_code(view).encode():
        raise ValueError("World Python differs from trusted compiler output")
    # Execute the already-verified in-memory bytes, avoiding a file-change race
    # between validation and execution. Never execute query/model source here.
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_loader("compiled_uav_world", loader=None)
    )
    exec(compile(source, "<verified-uav-world>", "exec"), module.__dict__)  # noqa: S102 - exact trusted template
    return module.WORLD


class WorldProgramError(ValueError):
    pass


def run_world_program(program: str, world: WorldView):
    """Assignments + fixed memory queries + one final ReturnEvidence(evidence)."""
    if not isinstance(program, str) or len(program) > 8192:
        raise WorldProgramError("Query program must be text of at most 8192 characters")
    try:
        tree = ast.parse(program)
    except SyntaxError as exc:
        raise WorldProgramError(f"Invalid query syntax: {exc.msg}") from exc
    if len(list(ast.walk(tree))) > 512 or not 1 <= len(tree.body) <= 24:
        raise WorldProgramError("Query exceeds node/statement limit")
    namespace, calls = {}, []

    def expression(node, depth=0):
        if depth > 24:
            raise WorldProgramError("Query expression nesting exceeds limit")
        if isinstance(node, ast.Constant):
            if type(node.value) not in (str, int, float, bool, type(None)):
                raise WorldProgramError("Unsupported constant")
            return node.value
        if isinstance(node, ast.Name) and node.id in namespace:
            return namespace[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > 128:
                raise WorldProgramError("Query container exceeds limit")
            return [expression(child, depth + 1) for child in node.elts]
        if isinstance(node, ast.Subscript):
            value = expression(node.value, depth + 1)
            key = expression(node.slice, depth + 1)
            if isinstance(value, Evidence):
                value = value.to_dict()
            if not isinstance(value, (list, tuple, dict, str)):
                raise WorldProgramError("Only query results/JSON values can be indexed")
            return value[key]
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Attribute)
                or not isinstance(node.func.value, ast.Name)
                or node.func.value.id != "mem"
                or node.func.attr not in WorldView.METHODS
                or any(keyword.arg is None for keyword in node.keywords)
            ):
                raise WorldProgramError("Only fixed read-only mem methods are allowed")
            if len(calls) >= 12:
                raise WorldProgramError("Query exceeds 12 memory calls")
            args = [expression(value, depth + 1) for value in node.args]
            kwargs = {item.arg: expression(item.value, depth + 1) for item in node.keywords}
            if len(calls) >= 12:
                raise WorldProgramError("Query exceeds 12 memory calls")
            result = getattr(world, node.func.attr)(*args, **kwargs)
            if len(json.dumps(result.to_dict(), allow_nan=False).encode()) > 128 * 1024:
                raise WorldProgramError("Query result exceeds 128 KiB; reduce selection/limit")
            calls.append(
                {"method": node.func.attr, "arguments": args, "keywords": kwargs, "result": result.to_dict()}
            )
            return result
        raise WorldProgramError(f"Unsupported query expression: {type(node).__name__}")

    final = tree.body[-1]
    if (
        not isinstance(final, ast.Expr)
        or not isinstance(final.value, ast.Call)
        or not isinstance(final.value.func, ast.Name)
        or final.value.func.id != "ReturnEvidence"
        or len(final.value.args) != 1
        or final.value.keywords
    ):
        raise WorldProgramError("The final statement must be ReturnEvidence(one SDK result)")
    try:
        for statement in tree.body[:-1]:
            if (
                not isinstance(statement, ast.Assign)
                or len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Name)
                or statement.targets[0].id in {"mem", "ReturnEvidence"}
            ):
                raise WorldProgramError("Only simple assignments are permitted before ReturnEvidence")
            namespace[statement.targets[0].id] = expression(statement.value)
        result = expression(final.value.args[0])
        if not isinstance(result, Evidence):
            raise WorldProgramError("ReturnEvidence requires provenance-carrying SDK evidence")
        if any(call["result"]["as_of"] > result.as_of for call in calls):
            raise WorldProgramError(
                "Mixed knowledge times: select the earlier snapshot before running the query"
            )
        context = tuple(
            uid for call in calls for uid in (*call["result"]["evidence_ids"], *call["result"]["context_ids"])
        )
        result = replace(result, context_ids=tuple(dict.fromkeys((*result.context_ids, *context))))
        return {"evidence": result.to_dict(), "calls": calls, "fallback": False, "protocol": "world-query-v1"}
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
        if isinstance(exc, WorldProgramError):
            raise
        raise WorldProgramError(f"Read-only query failed: {type(exc).__name__}: {exc}") from exc
