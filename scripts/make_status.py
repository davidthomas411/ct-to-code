"""Status page of the project. Reads notes/status.json, writes results/status.html (served by the local server) and notes/STATUS.md.
Usage: python scripts/make_status.py        Edit notes/status.json, then rerun. Every number in the file comes from a run printed in this project; each item names its evidence file."""
import json, html, time
S = json.load(open("notes/status.json", encoding="utf-8")); e = html.escape
css = """*{box-sizing:border-box}body{margin:0;background:#fff;color:#1f1f1f;font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif}main{max-width:1000px;margin:0 auto;padding:24px}
h1{font-size:28px;margin:0 0 4px;color:#111}h2{font-size:20px;margin:30px 0 8px;color:#111;border-bottom:1px solid #111;padding-bottom:4px}p.m{color:#5c5c5c;margin:2px 0 14px;font-size:14px}
table{border-collapse:collapse;width:100%;font-size:14.5px}th{text-align:left;font-size:12.5px;color:#5c5c5c;border-bottom:1px solid #111;padding:6px 10px 6px 0}td{padding:7px 10px 7px 0;border-bottom:1px solid #e3e3e3;vertical-align:top}
td.s{white-space:nowrap;font-weight:600}.f{font-size:13px;color:#5c5c5c}ul{padding-left:20px}"""
def rows(items, cols): return "".join("<tr>" + "".join(f"<td{' class=s' if c == 'status' else ''}>{e(str(it.get(c, '')))}</td>" for c in cols) + "</tr>" for it in items)
out = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>CT-to-code status</title><style>{css}</style></head><body><main><h1>CT-to-code: status</h1><p class=m>Updated {e(S['updated'])}. {e(S['note'])}</p>"]
md = [f"# CT-to-code: status\n\nUpdated {S['updated']}. {S['note']}\n"]
for sec in S["sections"]:
    cols = sec["columns"]; out.append(f"<h2>{e(sec['title'])}</h2>" + (f"<p class=m>{e(sec['intro'])}</p>" if sec.get("intro") else "") + "<table><tr>" + "".join(f"<th>{e(c.capitalize())}</th>" for c in cols) + "</tr>" + rows(sec["items"], cols) + "</table>")
    md.append(f"## {sec['title']}\n" + (f"{sec['intro']}\n" if sec.get("intro") else "") + "\n| " + " | ".join(c.capitalize() for c in cols) + " |\n|" + "---|" * len(cols) + "\n" + "\n".join("| " + " | ".join(str(it.get(c, "")).replace("|", "/") for c in cols) + " |" for it in sec["items"]) + "\n")
out.append("</main></body></html>"); open("results/status.html", "w", encoding="utf-8").write("".join(out)); open("notes/STATUS.md", "w", encoding="utf-8").write("\n".join(md)); print("wrote results/status.html and notes/STATUS.md")
