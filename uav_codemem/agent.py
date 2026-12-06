"""Code generation, bounded execution, feedback repair and safe fallback."""

import json
import re
import time

import requests

from .code_runtime import CodeRuntime, ProgramError

SYSTEM_PROMPT = """You write a single executable Python cell for a UAV memory agent.
The interpreter supports assignment, if/else, for loops (<=100), lists/dicts,
subscripts, boolean/numeric expressions, dict.get and len/min/max/abs/print/range.
No imports, arbitrary attributes, comprehensions, while, functions, exec or files.
mem is the current causal read-only snapshot. Allowed methods:
mem.find(label=None,color=None,min_confidence=0) -> list of entity dicts
mem.entity(id); mem.last_visit(label=None); mem.east_region(entity,radius_m=60)
mem.within(entities,region); mem.confirmed(id); mem.stale(id)
mem.frontier(region=None,label=None,max_distance_m=30,altitude_m=None)
mem.ego(); mem.history(kind=None,limit=20); mem.relation(id); mem.summary()
Entity keys: id,label,color,p_world,last_seen,confidence,dynamic,uncertainty_m.
Frontier is None or dict with waypoint,cell,score. Ego contains position.
Call ReturnDecision exactly once with a dict. kind: search,inspect,approach,hold,stop,report.
search requires waypoint from a frontier; inspect/approach require an existing entity_id.
Use inspect for unconfirmed or stale targets. Never invent positions or entity IDs.
If the requested reference is absent, hold/report it rather than fabricate it.
report requires status ('found', 'not_found', 'uncertain') and reason text.
A 'found' report also requires an existing entity_id with confirmed independent views and fresh evidence.
Do not call report merely because the target label is in the instruction.
Prefer a short cell. Example:
targets = mem.find(label='building',color='yellow')
if targets:
    t = targets[0]
    ReturnDecision({'kind':'inspect','entity_id':t['id']})
else:
    f = mem.frontier(max_distance_m=20)
    if f is None:
        ReturnDecision({'kind':'hold','reason':'no supported frontier'})
    else:
        ReturnDecision({'kind':'search','waypoint':f['waypoint']})
Return ONLY code, optionally inside one python fence. Do not include prose.
"""


def template_program(label="car", color="red", east_of_last_bridge=False):
    header = f"targets = mem.find(label={label!r}, color={color!r}, min_confidence=0.4)\n"
    body = """if len(targets) == 0:
    frontier = mem.frontier(region=region, max_distance_m=20)
    if frontier is None:
        decision = {"kind": "hold", "reason": "no supported frontier"}
    else:
        decision = {"kind": "search", "waypoint": frontier["waypoint"]}
else:
    target = targets[0]
    if mem.stale(target["id"]) or not mem.confirmed(target["id"]):
        decision = {"kind": "inspect", "entity_id": target["id"]}
    else:
        decision = {"kind": "approach", "entity_id": target["id"]}
"""
    if east_of_last_bridge:
        header += "anchor = mem.last_visit(label='bridge')\n"
        header += "if anchor is None:\n    decision = {'kind': 'hold', 'reason': 'bridge reference is absent'}\nelse:\n"
        header += "    region = mem.east_region(anchor)\n    targets = mem.within(targets, region)\n"
        header += "".join("    " + line + "\n" for line in body.splitlines())
    else:
        header += "region = None\n" + body
    return header + "ReturnDecision(decision)\n"


class CodeAgent:
    def __init__(self, endpoint=None, max_repairs=2):
        self.endpoint, self.max_repairs = endpoint, max_repairs
        self.runtime = CodeRuntime()

    def decide(self, view, instruction, fallback_code):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {"instruction": instruction, "memory": view.summary()}, ensure_ascii=False
                ),
            },
        ]
        attempts, start = [], time.monotonic()
        for attempt in range(self.max_repairs + 1 if self.endpoint else 1):
            if self.endpoint:
                try:
                    response = requests.post(
                        self.endpoint.rstrip("/") + "/generate",
                        json={"messages": messages, "max_new_tokens": 650},
                        timeout=180,
                    )
                    response.raise_for_status()
                    result = response.json()
                    code = result["text"]
                    fence = re.search(r"```(?:python)?\s*([\s\S]*?)```", code)
                    code = fence.group(1) if fence else code
                except (requests.RequestException, ValueError, KeyError) as exc:
                    attempts.append(
                        {"attempt": attempt, "error": f"model_request: {type(exc).__name__}: {exc}"}
                    )
                    break
            else:
                code, result = fallback_code, {}
            try:
                executed = self.runtime.run(code, view)
                attempts.append(
                    {"attempt": attempt, "code": code, "model_usage": result.get("usage"), **executed}
                )
                return {
                    **executed,
                    "code": code,
                    "source": "llm" if self.endpoint else "template",
                    "attempts": attempts,
                    "latency_s": time.monotonic() - start,
                }
            except (
                ProgramError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                ZeroDivisionError,
                OverflowError,
            ) as exc:
                attempts.append({"attempt": attempt, "code": code, "error": f"{type(exc).__name__}: {exc}"})
                messages.extend(
                    [
                        {"role": "assistant", "content": code},
                        {
                            "role": "user",
                            "content": f"Execution failed: {type(exc).__name__}: {exc}. Repair the top-level cell. "
                            "Do not use return statements, functions, a Decision class, or print-only output. "
                            "Call ReturnDecision with one decision dict, following the system example.",
                        },
                    ]
                )
        # Always mark fallback; never silently report a repaired/template run as an LLM success.
        executed = self.runtime.run(fallback_code, view)
        return {
            **executed,
            "code": fallback_code,
            "source": "template_fallback",
            "attempts": attempts,
            "latency_s": time.monotonic() - start,
        }
