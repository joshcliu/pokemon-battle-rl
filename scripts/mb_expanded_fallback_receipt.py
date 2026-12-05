"""Verify both the archived and executed sources of the expanded selector."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(out, manifest):
    root=out.parent.parent
    receipt=out/"fallback-repair.json"
    allowed=json.loads(receipt.read_text())["changes"] if receipt.exists() else {}
    for rel, expected in manifest.items():
        path=root/rel
        current=sha(path)
        if current==expected:
            continue
        record=allowed[rel]
        archived=root/record["archive"]
        assert expected==record["before"]==sha(archived) and current==record["after"]
        if path.name=="mb_expanded_joint_selector.py":
            before=archived.read_text()
            old="    if packet is None:\n        return fallback, None"
            new="    if packet is None or not captured:\n        return fallback, None"
            assert before.count(old)==1 and before.replace(old,new)==path.read_text()
        else:
            assert path.name=="eval_mb_expanded_joint_selector.py"
            # Only these two functions read manifests. All other registered executable definitions must match.
            import ast
            def definitions(f):
                return {node.name:ast.dump(node) for node in ast.parse(f.read_text()).body
                        if isinstance(node,ast.FunctionDef) and node.name not in ("games","report")}
            assert definitions(path)==definitions(archived)

