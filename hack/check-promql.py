#!/usr/bin/env python3
"""Checks every PromQL expression in the repo and runs the rule unit tests.

promtool only reads plain rule files, so this pulls the groups out of the
PrometheusRule, the queries out of the KEDA ScaledObject and the Grafana
dashboard, and writes them to a temporary directory. Placeholders like
{{keda:gateway-demand}} in test/promql/*.yml are replaced with the query of
that KEDA trigger, so the tests run the exact query KEDA will run.

Usage: hack/check-promql.py [path/to/promtool]
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import yaml

root = pathlib.Path(__file__).resolve().parent.parent
# Resolve to an absolute path: the rule tests run from a temporary
# directory, where a relative ./promtool would not be found.
promtool = sys.argv[1] if len(sys.argv) > 1 else "promtool"
promtool = str(pathlib.Path(shutil.which(promtool) or promtool).resolve())
out = pathlib.Path(tempfile.mkdtemp())

rule = yaml.safe_load((root / "deploy/monitoring/rules.yaml").read_text())
(out / "rules.yml").write_text(yaml.safe_dump({"groups": rule["spec"]["groups"]}))

keda = {
    t["name"]: t["metadata"]["query"].strip()
    for t in yaml.safe_load((root / "deploy/keda/scaledobject.yaml").read_text())["spec"]["triggers"]
}
dash = [
    t["expr"]
    for p in json.loads((root / "dashboards/inference-cost.json").read_text())["panels"]
    for t in p["targets"]
]
adhoc = [{"record": f"check:keda_{n.replace('-', '_')}", "expr": q} for n, q in keda.items()]
adhoc += [{"record": f"check:dashboard_{i}", "expr": q} for i, q in enumerate(dash)]
(out / "adhoc.yml").write_text(yaml.safe_dump({"groups": [{"name": "adhoc", "rules": adhoc}]}))

tests = []
for t in sorted((root / "test/promql").glob("*.yml")):
    text = t.read_text()
    for name, q in keda.items():
        text = text.replace("{{keda:%s}}" % name, " ".join(q.split()))
    (out / t.name).write_text(text)
    tests.append(str(out / t.name))

subprocess.run([promtool, "check", "rules", str(out / "rules.yml"), str(out / "adhoc.yml")], check=True)
subprocess.run([promtool, "test", "rules", *tests], check=True, cwd=out)
