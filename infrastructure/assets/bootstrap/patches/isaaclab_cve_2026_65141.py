"""Backport of the Isaac Lab 3.0.0 fix for CVE-2026-65141 into the Isaac Lab 2.3.2 base image.

``isaaclab.utils.string.string_to_callable`` resolves config strings of the form ``module:attr`` or
``lambda x: ...``. In 2.3.2 a lambda string goes straight to ``eval(name)``, so any config value an
operator can set is arbitrary code (NVIDIA bulletin 5902, CVSS 7.8, local vector). Isaac Lab 3.0.0
(the only fixed line) adds an AST allow-check and evaluates with empty builtins. This script applies
exactly that change to the installed 2.3.2 file; nothing else in the module is touched.

Runs inside the sim image build with Isaac Lab's Python::

    $PYTHON /opt/simteleop/patches/isaaclab_cve_2026_65141.py

Idempotent: a file that already carries ``_validate_lambda_expression`` (a future base image on
3.x, or a re-run) is left alone. Fails the build loudly if the 2.3.2 text it expects is not there,
so a base-image change can never silently drop the fix. Ends with a self-test that a plain lambda
still resolves and an escaping one is refused.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

MARKER = "_validate_lambda_expression"

OLD_HELPERS = '''def is_lambda_expression(name: str) -> bool:
    """Checks if the input string is a lambda expression.

    Args:
        name: The input string.

    Returns:
        Whether the input string is a lambda expression.
    """
    try:
        ast.parse(name)
        return isinstance(ast.parse(name).body[0], ast.Expr) and isinstance(ast.parse(name).body[0].value, ast.Lambda)
    except SyntaxError:
        return False
'''

NEW_HELPERS = '''_FORBIDDEN_LAMBDA_NODES = (ast.Call, ast.Attribute, ast.NamedExpr)


def is_lambda_expression(name: str) -> bool:
    """Checks if the input string is a lambda expression.

    Args:
        name: The input string.

    Returns:
        Whether the input string is a lambda expression.
    """
    try:
        tree = ast.parse(name, mode="eval")
        return isinstance(tree.body, ast.Lambda)
    except SyntaxError:
        return False


def _validate_lambda_expression(name: str) -> None:
    """Validate that a lambda expression string cannot execute arbitrary code.

    Backported from Isaac Lab 3.0.0 (CVE-2026-65141): no calls, no attribute access, no walrus,
    no dunder names, and the expression is evaluated with empty builtins.
    """
    tree = ast.parse(name, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_LAMBDA_NODES):
            raise ValueError(f"Unsafe lambda expression '{name}': disallowed syntax '{type(node).__name__}'.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError(f"Unsafe lambda expression '{name}': dunder name '{node.id}' is not allowed.")
'''

OLD_EVAL = '''    try:
        if is_lambda_expression(name):
            callable_object = eval(name)
        else:
'''

NEW_EVAL = '''    name_is_lambda = is_lambda_expression(name)
    if name_is_lambda:
        _validate_lambda_expression(name)

    try:
        if name_is_lambda:
            callable_object = eval(name, {"__builtins__": {}}, {})
        else:
'''


def locate() -> pathlib.Path:
    # find_spec on the top-level package does not execute isaaclab/__init__.py (which pulls in Kit).
    spec = importlib.util.find_spec("isaaclab")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("isaaclab package not found in this Python")
    path = pathlib.Path(list(spec.submodule_search_locations)[0]) / "utils" / "string.py"
    if not path.is_file():
        sys.exit(f"expected {path} to exist")
    return path


def self_test(path: pathlib.Path) -> None:
    # Load the module file on its own; it only imports the standard library.
    spec = importlib.util.spec_from_file_location("isaaclab_string_patched", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert mod.string_to_callable("lambda x: x * 2")(3) == 6
    assert mod.string_to_callable("math:sqrt")(16.0) == 4.0
    for bad in (
        "lambda: __import__('os').system('id')",
        "lambda x: x.__class__",
        "lambda x: (y := x)",
        "lambda: open('/etc/passwd')",
    ):
        try:
            mod.string_to_callable(bad)
        except ValueError:
            continue
        raise AssertionError(f"unsafe lambda was accepted: {bad!r}")


def main() -> None:
    path = locate()
    text = path.read_text()
    if MARKER in text:
        print(f"[patch] {path}: already fixed, nothing to do")
        self_test(path)
        return
    if OLD_HELPERS not in text or OLD_EVAL not in text:
        sys.exit(f"[patch] {path}: Isaac Lab 2.3.2 text not found; refusing to guess (base image changed?)")
    text = text.replace(OLD_HELPERS, NEW_HELPERS, 1).replace(OLD_EVAL, NEW_EVAL, 1)
    path.write_text(text)
    self_test(path)
    print(f"[patch] {path}: CVE-2026-65141 backport applied and self-tested")


if __name__ == "__main__":
    main()
