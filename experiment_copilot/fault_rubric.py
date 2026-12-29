"""Versioned label pairs. Keep the observed category and allow documented engineering causes."""
# MoE 记录.md lines 1490,1492 and qwen35_http_gate.py:184.
# The tuple error was caused by reusing a loop variable as a counter.
EQUIVALENTS = {
    "MoE-29": {("code", "patch_source"): "循环变量覆盖窗口计数器，分离 window_number 后 32/32 完成。"},
}

def score(key, case, reads, answer):
    pairs = {(case["cause"], case["decision"]), *EQUIVALENTS.get(key, {})}
    actual = answer["cause"], answer["decision"]
    cited = set(answer["evidence"])
    proof = set(case["decisive"]) <= cited <= set(reads) <= set(case["logs"])
    return dict(cause=actual[0] in {p[0] for p in pairs},
                decision=actual[1] in {p[1] for p in pairs},
                pair=actual in pairs, read=set(case["decisive"]) <= set(reads),
                cite=proof, distinct=len(set(reads)) == len(reads) <= 3)
