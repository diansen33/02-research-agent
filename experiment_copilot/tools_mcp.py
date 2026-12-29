"""Only one snapshot is visible. The tools have no access to job submission."""
from pathlib import Path
from fastmcp import Client, FastMCP
from handoff import decide, read

app = FastMCP("experiment")


@app.tool(annotations={"readOnlyHint": True})
async def search_rules(query: str) -> str:
    """Search the approved ReMe workspace for the experiment protocol."""
    async with Client("http://127.0.0.1:12333/mcp") as client:
        result = await client.call_tool("search", {"query":query, "limit":2})
        return "\n".join(item.text for item in result.content)


@app.tool(annotations={"readOnlyHint": True})
def inspect_batch() -> dict:
    """Read the Waves snapshot and compute the current plan without submitting any jobs."""
    return decide(read(Path("current.json")))


@app.tool(annotations={"readOnlyHint": True})
def audit_metrics() -> list:
    """Audit G4 throughput from raw requests, including drain time and the single-token rule."""
    metrics = []
    for layout in ("single", "dual"):
        rows = read(Path(layout + ".json"))
        wall = max(r["end_s"] for r in rows)
        success = [r for r in rows if r["ok"]]
        qualified = [r for r in success if r["ttft_ms"] <= 3000 and
                     (r["tokens"] == 1 or r["tpot_ms"] is not None and r["tpot_ms"] <= 500)]
        metrics.append(dict(layout=layout, requests=len(rows), passed=len(qualified), wall_s=wall,
                            slo_tok_s=sum(r["tokens"] for r in qualified)/wall,
                            all_tok_s=sum(r["tokens"] for r in success)/wall))
    return metrics


@app.tool(annotations={"readOnlyHint": True})
def read_incident() -> str:
    """Read the W1 exception, available archived files and CPU recovery outcome."""
    return Path("incident.txt").read_text(encoding="utf8")


if __name__ == "__main__":
    app.run(show_banner=False)
