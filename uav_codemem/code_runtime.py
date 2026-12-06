"""A bounded interpreter for a Python subset, NOT arbitrary Python execution.

No imports, filesystem, network, reflection, comprehensions, while loops, classes,
or user-defined functions are available. Memory methods are explicit capabilities.
"""

from __future__ import annotations

import ast
import copy
import json
import operator

from .memory import MemoryView


class ProgramError(ValueError):
    pass


class CodeRuntime:
    def __init__(self, max_operations=3000):
        self.max_operations = max_operations
        self.variables = {"task": {}}

    def run(self, code: str, memory: MemoryView) -> dict:
        if len(code.encode()) > 12000:
            raise ProgramError("Program too large")
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            raise ProgramError(str(exc)) from exc
        self.operations, self.decision, self.feedback = 0, None, []
        # Retained working variables are JSON-only; no stale snapshot object survives.
        self.env = {**copy.deepcopy(self.variables), "mem": memory}
        for statement in tree.body:
            self.statement(statement)
        if self.decision is None:
            raise ProgramError("Program must call ReturnDecision exactly once")
        retained = {key: value for key, value in self.env.items() if key != "mem"}
        self.bound(retained, limit=200000)
        self.variables = copy.deepcopy(retained)
        return {"decision": self.decision, "feedback": self.feedback, "operations": self.operations}

    def tick(self):
        self.operations += 1
        if self.operations > self.max_operations:
            raise ProgramError("Operation budget exceeded")

    @staticmethod
    def bound(value, limit=200000):
        try:
            encoded = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ProgramError("Only finite JSON values can be retained") from exc
        if len(encoded) > limit:
            raise ProgramError("Value budget exceeded")
        return value

    def assign(self, target, value):
        if isinstance(target, ast.Name):
            if target.id.startswith("_") or target.id in {
                "mem",
                "ReturnDecision",
                "print",
                "len",
                "min",
                "max",
                "range",
                "abs",
            }:
                raise ProgramError("Reserved variable name")
            self.env[target.id] = value
        elif isinstance(target, ast.Subscript):
            collection, key = self.expression(target.value), self.expression(target.slice)
            if not isinstance(collection, (dict, list)):
                raise ProgramError("Assignment only allowed into working dict/list values")
            collection[key] = value
            self.bound(collection)
        else:
            raise ProgramError("Only simple name/subscript assignment is supported")

    def statement(self, node):
        self.tick()
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            self.assign(node.targets[0], self.expression(node.value))
        elif isinstance(node, ast.Expr):
            self.expression(node.value)
        elif isinstance(node, ast.If):
            for statement in node.body if self.expression(node.test) else node.orelse:
                self.statement(statement)
        elif isinstance(node, ast.For):
            iterable = self.expression(node.iter)
            if not isinstance(iterable, (list, tuple, range, dict)) or len(iterable) > 100:
                raise ProgramError("For loops require at most 100 items")
            for value in list(iterable):
                self.assign(node.target, value)
                for statement in node.body:
                    self.statement(statement)
            for statement in node.orelse:
                self.statement(statement)
        elif isinstance(node, ast.Pass):
            return
        else:
            raise ProgramError(f"Unsupported statement: {type(node).__name__}")

    def expression(self, node):
        self.tick()
        if isinstance(node, ast.Constant):
            return self.bound(node.value)
        if isinstance(node, ast.Name):
            if node.id not in self.env or node.id.startswith("_"):
                raise ProgramError(f"Unknown name: {node.id}")
            return self.env[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expression(item) for item in node.elts]
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                raise ProgramError("Dict unpacking is not supported")
            return {
                self.expression(key): self.expression(value) for key, value in zip(node.keys, node.values)
            }
        if isinstance(node, ast.Subscript):
            value, key = self.expression(node.value), self.expression(node.slice)
            if not isinstance(value, (dict, list, tuple, str)):
                raise ProgramError("Only JSON values may be indexed")
            return value[key]
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(value, (float, int)) and isinstance(node.op, (ast.USub, ast.UAdd)):
                return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BoolOp):
            result = self.expression(node.values[0])
            for child in node.values[1:]:
                if isinstance(node.op, ast.And) and not result:
                    return result
                if isinstance(node.op, ast.Or) and result:
                    return result
                result = self.expression(child)
            return result
        if isinstance(node, ast.Compare):
            operations = {
                ast.Eq: operator.eq,
                ast.NotEq: operator.ne,
                ast.Lt: operator.lt,
                ast.LtE: operator.le,
                ast.Gt: operator.gt,
                ast.GtE: operator.ge,
                ast.Is: operator.is_,
                ast.IsNot: operator.is_not,
                ast.In: lambda a, b: a in b,
                ast.NotIn: lambda a, b: a not in b,
            }
            left = self.expression(node.left)
            for op, child in zip(node.ops, node.comparators):
                right = self.expression(child)
                if type(op) not in operations or not operations[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BinOp):
            left, right = self.expression(node.left), self.expression(node.right)
            operations = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
                ast.Mod: operator.mod,
            }
            if type(node.op) not in operations:
                raise ProgramError("Unsupported arithmetic operator")
            if isinstance(left, (str, list)) or isinstance(right, (str, list)):
                if not isinstance(node.op, ast.Add) or type(left) is not type(right):
                    raise ProgramError("Only bounded concatenation is supported for sequences")
                if len(left) + len(right) > 10000:
                    raise ProgramError("Sequence budget exceeded")
            elif not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
                raise ProgramError("Arithmetic requires numbers")
            return self.bound(operations[type(node.op)](left, right))
        if isinstance(node, ast.IfExp):
            return self.expression(node.body if self.expression(node.test) else node.orelse)
        if isinstance(node, ast.Call):
            if any(keyword.arg is None for keyword in node.keywords) or any(
                isinstance(arg, ast.Starred) for arg in node.args
            ):
                raise ProgramError("Argument unpacking is not allowed")
            args = [self.expression(arg) for arg in node.args]
            kwargs = {keyword.arg: self.expression(keyword.value) for keyword in node.keywords}
            if isinstance(node.func, ast.Attribute):
                receiver = self.expression(node.func.value)
                if isinstance(receiver, dict) and node.func.attr == "get":
                    return self.bound(receiver.get(*args, **kwargs))
                if not isinstance(receiver, MemoryView) or node.func.attr not in MemoryView.CODE_METHODS:
                    raise ProgramError("Only allowlisted read-only memory methods may be called")
                return self.bound(getattr(receiver, node.func.attr)(*args, **kwargs))
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name == "ReturnDecision":
                    if self.decision is not None or len(args) != 1 or kwargs or not isinstance(args[0], dict):
                        raise ProgramError("ReturnDecision requires one dict and may be called only once")
                    self.bound(args[0], limit=5000)
                    kind = args[0].get("kind")
                    if kind not in {"search", "inspect", "approach", "hold", "stop", "report"}:
                        raise ProgramError("Decision requires a supported kind")
                    if kind == "report":
                        if args[0].get("status") not in {"found", "not_found", "uncertain"} or not isinstance(
                            args[0].get("reason"), str
                        ):
                            raise ProgramError(
                                "report requires status=found/not_found/uncertain and a reason"
                            )
                        if args[0]["status"] == "found" and not isinstance(args[0].get("entity_id"), str):
                            raise ProgramError(
                                "A found report requires entity_id; it will be independently verified"
                            )
                    if kind in {"inspect", "approach"} and not isinstance(args[0].get("entity_id"), str):
                        raise ProgramError("inspect/approach require entity_id")
                    if kind == "search":
                        waypoint = args[0].get("waypoint")
                        if (
                            not isinstance(waypoint, list)
                            or len(waypoint) != 3
                            or not all(
                                isinstance(value, (int, float)) and not isinstance(value, bool)
                                for value in waypoint
                            )
                        ):
                            raise ProgramError("search requires a three-number waypoint")
                    self.decision = copy.deepcopy(args[0])
                    return None
                if name == "print":
                    self.feedback.append(json.dumps(args, ensure_ascii=False)[:3000])
                    if sum(map(len, self.feedback)) > 6000:
                        raise ProgramError("Feedback budget exceeded")
                    return None
                functions = {"len": len, "min": min, "max": max, "abs": abs}
                if name in functions:
                    return self.bound(functions[name](*args, **kwargs))
                if name == "range" and not kwargs and all(isinstance(arg, int) for arg in args):
                    result = range(*args)
                    if len(result) > 100:
                        raise ProgramError("range budget exceeded")
                    return list(result)
            raise ProgramError("Function is not an allowed capability")
        raise ProgramError(f"Unsupported expression: {type(node).__name__}")
