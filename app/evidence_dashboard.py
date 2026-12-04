"""Local evidence viewer; no model inference or network dependencies."""
import csv
import html
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit, parse_qs

ROOT = Path(__file__).resolve().parents[1] / "research" / "evidence"
FILES = {"Benchmark": "benchmark_summary.csv", "Architecture ablations": "advanced_summary.csv",
         "Advanced reliability": "advanced_risk_metrics.csv", "Original reliability": "original_risk_metrics.csv"}

def load_report(root=ROOT):
    return json.loads((root / "final_v3_report.json").read_text(encoding="utf-8"))

def effect_rows(report):
    rows = []
    for cohort, effects in (("Oxford (exploratory)", report["internal_followup_effects"]),
                            ("VOC (reused external cohort)", report["external_followup"]["effects"])):
        for e in effects:
            rows.append({"cohort": cohort, "training_n": e["n"], "comparison": e["comparison"],
                         "images": e["images"], "IoU delta (pp)": f"{100*e['delta']:.4f}",
                         "95% CI low (pp)": f"{100*e['ci95'][0]:.4f}",
                         "95% CI high (pp)": f"{100*e['ci95'][1]:.4f}"})
    return rows

def table(rows):
    if not rows:
        return "<p>No matching records.</p>"
    keys = list(rows[0])
    esc = lambda x: html.escape(str(x), quote=True)
    return "<div class='scroll'><table><thead><tr>" + "".join("<th>"+esc(k)+"</th>" for k in keys) + "</tr></thead><tbody>" + "".join("<tr>"+"".join("<td>"+esc(r.get(k,""))+"</td>" for k in keys)+"</tr>" for r in rows) + "</tbody></table></div>"

def render(view="Overview", budget="all", query="", root=ROOT):
    r = load_report(root)
    opts = ["Overview", "Matched controls", *FILES]
    if view not in opts:
        view = "Overview"
    nav = " ".join("<a href='?view="+__import__("urllib.parse", fromlist=["quote"]).quote(v)+"'>"+html.escape(v)+"</a>" for v in opts)
    if view == "Overview":
        p = r["existing_advanced"]["primary"]
        e = r["external_existing"]["primary"]
        content = f"<h2>Study highlights</h2><div class='cards'><section><strong>+{100*p['delta']:.2f} pp</strong><br>Oxford shifted IoU</section><section><strong>+{100*e['delta']:.2f} pp</strong><br>External IoU</section><section><strong>{r['unique_training_images']:,}</strong><br>Maximum labeled training budget</section></div><p>Consistency provides a small incremental improvement over the matched augmented control. The clean comparator also differs in architecture and boundary supervision.</p><p>Reported reproduction audits: master {'passed' if all(x['passed'] for x in r['master_reproduction']) else 'failed'}; advanced {'passed' if r['advanced_reproduction']['passed'] else 'failed'}.</p><h2>Limitations</h2><ul>"+ "".join("<li>"+html.escape(x)+"</li>" for x in r["limitations"])+"</ul>"
    else:
        if view == "Matched controls":
            rows = effect_rows(r)
            if budget in ("1000","2000","2480"):
                rows = [x for x in rows if x["training_n"] == int(budget)]
        else:
            with (root/FILES[view]).open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        if query:
            rows = [x for x in rows if query.casefold() in " ".join(map(str,x.values())).casefold()]
        content = "<h2>"+html.escape(view)+"</h2><form><input type='hidden' name='view' value='"+html.escape(view,quote=True)+"'><label>Filter <input name='q' value='"+html.escape(query,quote=True)+"'></label> <label>Budget <select name='budget'>" + "".join("<option value='"+b+"'"+(" selected" if b==budget else "")+">"+b+"</option>" for b in ("all","1000","2000","2480"))+"</select></label> <button>Apply</button></form>"+table(rows)
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VisionTrust evidence studio</title><style>body{font:16px system-ui;background:#f3f5f8;color:#182636;margin:auto;max-width:1200px;padding:28px}h1{letter-spacing:-1px}nav{display:flex;gap:12px;flex-wrap:wrap;margin:24px 0}a{color:#125b79}main{background:white;padding:24px;border-radius:12px}.cards{display:flex;gap:12px;flex-wrap:wrap}.cards section{background:#eef3f7;padding:20px;flex:1;min-width:150px}.cards strong{font-size:30px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%}td,th{padding:8px;border-bottom:1px solid #d8dfe6;text-align:left;white-space:nowrap}th{background:#edf2f6}form{margin:15px 0}input,select,button{font:inherit;padding:6px}footer{margin-top:24px;color:#546272}</style><h1>VisionTrust / Research evidence studio</h1><p>Frozen Colab results · local evidence viewer · no live inference</p><nav>"""+nav+"</nav><main>"+content+"</main><footer>Unpublished AI-assisted research. Image-bootstrap intervals condition on fixed training seeds. No formal reliability guarantee.</footer></html>"

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlsplit(self.path)
        if u.path != "/":
            self.send_error(404)
            return
        args = parse_qs(u.query)
        try:
            body = render(args.get("view",["Overview"])[0], args.get("budget",["all"])[0],args.get("q",[""])[0]).encode()
        except (OSError, ValueError, KeyError) as exc:
            self.send_error(500, "Evidence missing or invalid")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__ == "__main__":
    print("VisionTrust evidence studio: http://127.0.0.1:8765")
    HTTPServer(("127.0.0.1",8765), Handler).serve_forever()
