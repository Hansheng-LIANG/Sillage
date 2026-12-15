"""Pure-environment automated Scale QA & offline HTML gallery generator for M5."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request


def run_vlm_visual_gate(
    image_paths: list[Path],
    *,
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str = "Qwen4-35B-A3B-FP8",
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    """Optionally inspect sampled views via local Qwen4 vLLM OpenAI endpoint.

    Returns a structured verdict; if the local vLLM service is not running,
    reports `available=False` gracefully without fabricating scores.
    """
    existing = [p for p in image_paths if p.exists()]
    if not existing:
        return {"available": False, "reason": "no_images", "checked": 0}

    # Quick health check against /v1/models
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=3.0) as resp:
            models_payload = json.loads(resp.read().decode("utf-8"))
            ids = [m.get("id") for m in models_payload.get("data", []) if m.get("id")]
            if ids:
                model = ids[0]
    except Exception as exc:
        return {
            "available": False,
            "reason": f"vllm_unreachable: {exc.__class__.__name__}",
            "checked": 0,
        }

    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are auditing rendered indoor 3D simulation scenes. "
                "Inspect these views for floating furniture, severe wall/window clipping, "
                "missing black textures, or broken geometry. Reply ONLY as compact JSON: "
                '{"score": 0.0-1.0, "passed": true/false, "issues": ["..."]}.'
            ),
        }
    ]
    sampled = existing[:4]
    for p in sampled:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
        )

    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 256,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"].strip()
        start, end = text.find("{"), text.rfind("}")
        verdict = json.loads(text[start : end + 1]) if start != -1 and end > start else {"raw": text}
        return {
            "available": True,
            "model": model,
            "checked": len(sampled),
            "images": [p.name for p in sampled],
            "verdict": verdict,
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"vlm_query_failed: {exc.__class__.__name__}",
            "checked": 0,
        }


def generate_m5_html_report(
    out_html: Path,
    *,
    title: str,
    sections: list[dict[str, Any]],
) -> Path:
    """Write a self-contained offline HTML inspection gallery for M5 P0-P4 results."""
    parts = [
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        "<style>",
        "body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;max-width:1280px;margin:24px auto;padding:0 16px;background:#f7f8fa;color:#1b2430;}",
        "h1{margin-bottom:4px;} h2{margin-top:28px;border-bottom:2px solid #d5dce4;padding-bottom:6px;}",
        ".card{background:#fff;border:1px solid #e1e6ec;border-radius:10px;padding:16px;margin:14px 0;box-shadow:0 1px 3px rgba(0,0,0,.04);}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:12px;margin-top:10px;}",
        ".tile{background:#fafbfc;border:1px solid #e6ebf0;border-radius:8px;overflow:hidden;}",
        ".tile img{width:100%;height:auto;display:block;cursor:pointer;}",
        ".cap{padding:6px 10px;font-size:12px;color:#445163;}",
        ".pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600;margin-right:6px;}",
        ".ok{background:#dff4e8;color:#17653b;} .warn{background:#fff3d6;color:#8a5a00;}",
        "table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px;}",
        "th,td{border:1px solid #e1e6ec;padding:6px 8px;text-align:left;} th{background:#f1f4f8;}",
        "</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
    ]
    for sec in sections:
        parts.append(f"<h2>{html.escape(sec['heading'])}</h2>")
        if sec.get("summary"):
            parts.append(f"<div class='card'><p>{html.escape(sec['summary'])}</p>")
        else:
            parts.append("<div class='card'>")
        if sec.get("badges"):
            parts.append("<div>" + "".join(
                f"<span class='pill {'ok' if ok else 'warn'}'>{html.escape(label)}</span>"
                for label, ok in sec["badges"]
            ) + "</div>")
        if sec.get("rows"):
            cols = list(sec["rows"][0].keys())
            parts.append("<table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr></thead><tbody>")
            for row in sec["rows"]:
                parts.append("<tr>" + "".join(f"<td>{html.escape(str(row.get(c, '')))}</td>" for c in cols) + "</tr>")
            parts.append("</tbody></table>")
        if sec.get("images"):
            parts.append("<div class='grid'>")
            for caption, rel_src in sec["images"]:
                parts.append(
                    f"<div class='tile'><a href='{html.escape(rel_src)}' target='_blank'>"
                    f"<img src='{html.escape(rel_src)}' loading='lazy'></a>"
                    f"<div class='cap'>{html.escape(caption)}</div></div>"
                )
            parts.append("</div>")
        parts.append("</div>")
    parts.append("</body></html>")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text("\n".join(parts), encoding="utf-8")
    return out_html


def generate_m6_filterable_gallery(
    out_html: Path,
    *,
    title: str,
    summary_badges: list[tuple[str, bool]],
    cards: list[dict[str, Any]],
    sections: list[dict[str, Any]] | None = None,
) -> Path:
    """Emit a self-contained offline HTML gallery with interactive Theme/Topology/Kind filter pills."""
    themes = sorted({str(c.get("theme", "")) for c in cards if c.get("theme")})
    topologies = sorted({str(c.get("topology", "")) for c in cards if c.get("topology")})
    kinds = sorted({str(c.get("kind", "matrix")) for c in cards if c.get("kind")})

    parts = [
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        "<style>",
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:24px;background:#0f172a;color:#e2e8f0;}",
        "h1{margin:0 0 8px;font-size:26px;color:#f8fafc;} h2{margin:28px 0 12px;font-size:19px;color:#93c5fd;border-bottom:1px solid #334155;padding-bottom:6px;}",
        ".card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:16px;margin:14px 0;}",
        ".badge{display:inline-block;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;margin:3px 6px 3px 0;}",
        ".ok{background:#064e3b;color:#6ee7b7;} .bad{background:#7f1d1d;color:#fca5a5;}",
        ".filters{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:10px 0 16px;}",
        ".pill{cursor:pointer;border:1px solid #475569;background:#0f172a;color:#cbd5e1;padding:5px 12px;border-radius:999px;font-size:12px;}",
        ".pill.active{background:#2563eb;border-color:#60a5fa;color:#fff;}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px;margin-top:12px;}",
        ".tile{background:#0f172a;border:1px solid #334155;border-radius:8px;overflow:hidden;}",
        ".tile img{width:100%;height:190px;object-fit:cover;display:block;}",
        ".tile .cap{padding:10px;font-size:12px;color:#cbd5e1;line-height:1.45;}",
        ".tag{display:inline-block;padding:2px 6px;border-radius:4px;font-size:11px;background:#1e293b;color:#93c5fd;margin:2px 4px 2px 0;}",
        "table{width:100%;border-collapse:collapse;font-size:13px;} th,td{border:1px solid #334155;padding:6px 8px;text-align:left;} th{background:#0f172a;color:#93c5fd;}",
        "</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        "<div class='card'>",
    ]
    for label, ok in summary_badges:
        cls = "ok" if ok else "bad"
        parts.append(f"<span class='badge {cls}'>{html.escape(label)}</span>")
    parts.append("</div>")

    # Filter bar
    parts.append("<div class='card'><h2>交互式维度筛选（共 <span id='visCount'></span> / " + str(len(cards)) + " 项）</h2>")
    for group_name, attr_name, vals in (
        ("类别", "kind", kinds),
        ("建筑主题", "theme", themes),
        ("空间骨架", "topology", topologies),
    ):
        parts.append(f"<div class='filters'><strong>{group_name}：</strong>")
        parts.append(f"<button class='pill active' data-group='{attr_name}' data-val='all'>全部</button>")
        for v in vals:
            parts.append(
                f"<button class='pill' data-group='{attr_name}' data-val='{html.escape(v)}'>{html.escape(v)}</button>"
            )
        parts.append("</div>")

    parts.append("<div class='grid' id='cardGrid'>")
    for c in cards:
        img_src = str(c.get("image", ""))
        parts.append(
            f"<div class='tile' data-kind='{html.escape(str(c.get('kind', 'matrix')))}' "
            f"data-theme='{html.escape(str(c.get('theme', '')))}' "
            f"data-topology='{html.escape(str(c.get('topology', '')))}'>"
        )
        if img_src:
            parts.append(
                f"<a href='{html.escape(img_src)}' target='_blank'><img src='{html.escape(img_src)}' loading='lazy'></a>"
            )
        parts.append("<div class='cap'>")
        parts.append(f"<div><strong>{html.escape(str(c.get('title', '')))}</strong></div>")
        tags = [c.get("theme"), c.get("topology"), c.get("vertical_core"), c.get("kind")]
        parts.append("<div>" + "".join(f"<span class='tag'>{html.escape(str(t))}</span>" for t in tags if t) + "</div>")
        if c.get("subtitle"):
            parts.append(f"<div style='margin-top:4px;color:#94a3b8'>{html.escape(str(c['subtitle']))}</div>")
        parts.append("</div></div>")
    parts.append("</div></div>")

    for sec in sections or []:
        parts.append("<div class='card'>")
        parts.append(f"<h2>{html.escape(sec['heading'])}</h2>")
        if sec.get("rows"):
            cols = list(sec["rows"][0].keys())
            parts.append("<table><thead><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in cols) + "</tr></thead><tbody>")
            for row in sec["rows"]:
                parts.append("<tr>" + "".join(f"<td>{html.escape(str(row.get(c, '')))}</td>" for c in cols) + "</tr>")
            parts.append("</tbody></table>")
        parts.append("</div>")

    parts.append(
        """<script>
const state = {kind:'all', theme:'all', topology:'all'};
function refresh(){
  const tiles = document.querySelectorAll('#cardGrid .tile');
  let vis = 0;
  tiles.forEach(t => {
    const ok = (state.kind==='all'||t.dataset.kind===state.kind)
      && (state.theme==='all'||t.dataset.theme===state.theme)
      && (state.topology==='all'||t.dataset.topology===state.topology);
    t.style.display = ok ? '' : 'none';
    if(ok) vis++;
  });
  document.getElementById('visCount').textContent = vis;
}
document.querySelectorAll('.pill').forEach(btn => {
  btn.addEventListener('click', () => {
    const g = btn.dataset.group;
    state[g] = btn.dataset.val;
    document.querySelectorAll(`.pill[data-group="${g}"]`).forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    refresh();
  });
});
refresh();
</script></body></html>"""
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text("\n".join(parts), encoding="utf-8")
    return out_html
