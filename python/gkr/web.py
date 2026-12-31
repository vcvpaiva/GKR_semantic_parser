"""Small Flask web demo replacing the Java ``GKRServlet`` + JSP pages."""
from __future__ import annotations

import base64
import csv
import io
import os
import re
import tempfile
import threading

from .viz import draw

EXAMPLES = ["The boy faked the illness.", "Negotiations prevented the strike.",
            "The dog is not eating the food.", "John or Mary won the competition.",
            "No woman is walking.", "Max forgot to close the door.",
            "John might apply for the position.", "Did Ann manage to close the window?",
            "Fred believes that John doesn't love Mary.", "The boy and the girl are walking.",
            "Nicole Kidman, the actress, won the oscar.", "Be patient!",
            "The director, who edited the first movie, released the second part."]
VIEWS = [("Concept graph", "roles"), ("Context graph", "context"), ("Properties graph", "property"),
         ("Lexical graph", "lex"), ("Coreference graph", "link"), ("Dependency graph", "dependency"),
         ("Concepts and contexts", "roles_ctx"), ("Concepts and coreference", "roles_coref")]
_VALID = re.compile(r"^[\w ,.?!\"'-]*$")
MAX_UPLOAD_BYTES = 1 << 20
MAX_BATCH_SENTENCES = 500

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>GKR semantic parser</title>
<style>body{font-family:Helvetica,Arial,sans-serif;margin:2em;max-width:1200px}
input[type=text]{width:60%;padding:6px}.err{color:#b00}.g{margin:1em 0;border-top:1px solid #ccc}
img{max-width:100%}pre{background:#f6f6f6;padding:1em;overflow:auto}</style></head><body>
<h1>GKR: Graphical Knowledge Representation</h1>
<form method="post"><input type="text" name="sentence" value="{{ sent or '' }}" placeholder="Enter a sentence">
<button>Parse</button></form>
<p>Examples: {% for e in examples %}<a href="?example={{ loop.index }}">{{ e }}</a>{% if not loop.last %} &middot; {% endif %}{% endfor %}</p>
<form method="post" action="batch" enctype="multipart/form-data">Batch (one sentence per line):
<input type="file" name="file"> <button>Process file</button></form>
{% if error %}<p class="err">{{ error }}</p>{% endif %}
{% if text %}<h2>{{ sent }}</h2><pre>{{ text }}</pre>
{% for title, img in images %}<div class="g"><h3>{{ title }}</h3>
{% if img %}<img src="data:image/png;base64,{{ img }}">{% else %}<p>(empty)</p>{% endif %}</div>{% endfor %}{% endif %}
</body></html>"""


def create_app(converter):
    from flask import Flask, Response, render_template_string, request

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    lock = threading.Lock()

    def render(sent=None, error=None):
        ctx = dict(examples=EXAMPLES, sent=sent, error=error, text=None, images=[])
        if sent and not error:
            if not sent.endswith((".", "?", "!")):
                sent += "."
            with lock:
                g = converter.sentence_to_graph(sent, sent)
            ctx["sent"], ctx["text"] = sent, g.display_as_string()
            with tempfile.TemporaryDirectory() as tmp:
                for title, view in VIEWS:
                    path = os.path.join(tmp, f"{view}.png")
                    img = None
                    try:
                        draw(g, path, view)
                        with open(path, "rb") as fh:
                            img = base64.b64encode(fh.read()).decode()
                    except Exception:
                        pass
                    ctx["images"].append((title, img))
        return render_template_string(PAGE, **ctx)

    @app.route("/", methods=["GET", "POST"])
    def index():
        ex = request.args.get("example")
        if ex and ex.isdigit() and 1 <= int(ex) <= len(EXAMPLES):
            return render(EXAMPLES[int(ex) - 1])
        sent = (request.form.get("sentence") or "").strip()
        if not sent:
            return render()
        if not _VALID.match(sent):
            return render(sent, "Please enter only letters, numbers, and spaces.")
        return render(sent)

    @app.route("/batch", methods=["POST"])
    def batch():
        f = request.files.get("file")
        if f is None or not f.filename:
            return render(error="Please choose a file.")
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["sentence", "graph"])
        lines = [l.split("\t")[-1].strip() for l in f.read().decode("utf-8", "replace").splitlines()]
        lines = [l for l in lines if l]
        if len(lines) > MAX_BATCH_SENTENCES:
            return render(error=f"Please upload at most {MAX_BATCH_SENTENCES} sentences.")
        for s in lines:
            with lock:
                g = converter.sentence_to_graph(s, s)
            w.writerow([s, g.display_as_string()])
        return Response(out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=gkr_processed.csv"})

    return app


def serve(converter, host: str = "0.0.0.0", port: int = 8080) -> None:
    create_app(converter).run(host=host, port=port, threaded=True)
