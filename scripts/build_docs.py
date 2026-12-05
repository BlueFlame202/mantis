"""Build the HTML documentation in docs/.

Two layers, kept separate so regenerating never destroys hand-written text:

* **Extracted API** – every module in src/fgsd, experiments/, pymol/ and scripts/ is parsed with `ast` (nothing is
  imported or run). For each file it collects the module docstring, constants, classes and
  dataclass fields (type, default, inline comment), functions and methods (every argument
  with its annotation and default, return type, docstring, line number), and argparse
  command-line options.
* **Hand-written notes** – docs/notes/<module>.notes, merged in by symbol name:

      @@ module                    note shown under the module header
      @@ local_matches             note for a function, class or method (Class.method)
      @@ local_matches(p)          meaning of one argument (Class.method(arg) for methods)
      @@ Params.ca_cut             meaning of one dataclass field
      @@ --lam                     meaning of one command-line option

  Note bodies are HTML. `[[fgsd.align.local_matches]]` becomes a cross-reference link.

Hand-written pages live in docs/pages/*.html (body only) and are wrapped in the same layout.
The build prints a coverage report: symbols, arguments and options that have no note.

    micromamba run -n fgsd python scripts/build_docs.py          # writes docs/*.html, docs/api/*.html
    micromamba run -n fgsd python scripts/build_docs.py --strict # exit 1 if anything is undocumented
"""
from __future__ import annotations

import argparse
import ast
import html
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
NOTES = DOCS / "notes"
PAGES = DOCS / "pages"
SOURCES = [("src/fgsd", "fgsd"), ("experiments", "experiments"), ("pymol", "viewer"), ("scripts", "scripts")]

# --------------------------------------------------------------------------- extraction


@dataclass
class Arg:
    name: str
    annotation: str = ""
    default: str | None = None
    kind: str = "positional"          # positional | keyword-only | *args | **kwargs


@dataclass
class Func:
    name: str
    qual: str                          # "f" or "Class.f"
    args: list[Arg]
    returns: str
    doc: str
    line: int
    decorators: list[str]
    nested: list[str] = field(default_factory=list)


@dataclass
class Field:
    name: str
    annotation: str
    default: str | None
    comment: str
    line: int


@dataclass
class Klass:
    name: str
    doc: str
    line: int
    bases: list[str]
    is_dataclass: bool
    fields: list[Field]
    methods: list[Func]


@dataclass
class Const:
    name: str
    value: str
    comment: str
    line: int


@dataclass
class Option:
    flags: list[str]
    default: str | None
    type: str
    action: str
    help: str


@dataclass
class Module:
    dotted: str
    path: Path
    doc: str
    lines: int
    consts: list[Const]
    classes: list[Klass]
    funcs: list[Func]
    options: list[Option]
    imports_from_pkg: list[str]


def _src(node, limit: int = 80) -> str:
    s = ast.unparse(node)
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _comment(lines: list[str], lineno: int) -> str:
    text = lines[lineno - 1]
    i = text.find("#")
    # ignore '#' inside strings: only accept if the part before it parses as code-ish
    if i < 0:
        return ""
    before = text[:i]
    if before.count('"') % 2 or before.count("'") % 2:
        return ""
    return text[i + 1:].strip()


def _func(node: ast.FunctionDef, qual: str) -> Func:
    a = node.args
    out: list[Arg] = []
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for arg, d in zip(pos, defaults):
        if arg.arg in ("self", "cls"):
            continue
        out.append(Arg(arg.arg, _src(arg.annotation) if arg.annotation else "",
                       _src(d) if d is not None else None))
    if a.vararg:
        out.append(Arg("*" + a.vararg.arg, _src(a.vararg.annotation) if a.vararg.annotation else "", None, "*args"))
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append(Arg(arg.arg, _src(arg.annotation) if arg.annotation else "",
                       _src(d) if d is not None else None, "keyword-only"))
    if a.kwarg:
        out.append(Arg("**" + a.kwarg.arg, _src(a.kwarg.annotation) if a.kwarg.annotation else "", None, "**kwargs"))
    nested = [n.name for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.Lambda)) and n is not node
              and isinstance(n, ast.FunctionDef)]
    return Func(node.name, qual, out, _src(node.returns) if node.returns else "",
                ast.get_docstring(node) or "", node.lineno, [_src(d) for d in node.decorator_list], nested)


def _options(tree: ast.AST) -> list[Option]:
    opts = []
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"
                and n.args and all(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in n.args)):
            kw = {k.arg: k.value for k in n.keywords}
            get = lambda k: _src(kw[k], 120) if k in kw else ""
            hv = kw.get("help")
            opts.append(Option([x.value for x in n.args], get("default") or None, get("type"),
                               (kw["action"].value if "action" in kw and isinstance(kw["action"], ast.Constant) else ""),
                               hv.value if isinstance(hv, ast.Constant) else (get("help") if hv else "")))
    return opts


def extract(path: Path, dotted: str) -> Module:
    text = path.read_text()
    lines = text.splitlines()
    tree = ast.parse(text)
    consts, classes, funcs, pkg = [], [], [], []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            if isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").startswith("fgsd")):
                pkg.append(("." * n.level) + (n.module or ""))
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            nm = n.targets[0].id
            if nm.isupper() or (nm[0].isupper() and nm.replace("_", "").isalnum() and nm.upper() == nm):
                consts.append(Const(nm, _src(n.value, 110), _comment(lines, n.lineno), n.lineno))
        elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id.isupper():
            consts.append(Const(n.target.id, _src(n.value, 110) if n.value else "", _comment(lines, n.lineno), n.lineno))
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(_func(n, n.name))
        elif isinstance(n, ast.ClassDef):
            is_dc = any("dataclass" in _src(d) for d in n.decorator_list)
            flds, meths = [], []
            for m in n.body:
                if isinstance(m, ast.AnnAssign) and isinstance(m.target, ast.Name):
                    flds.append(Field(m.target.id, _src(m.annotation), _src(m.value, 60) if m.value else None,
                                      _comment(lines, m.lineno), m.lineno))
                elif isinstance(m, ast.FunctionDef):
                    meths.append(_func(m, f"{n.name}.{m.name}"))
            classes.append(Klass(n.name, ast.get_docstring(n) or "", n.lineno, [_src(b) for b in n.bases],
                                 is_dc, flds, meths))
    return Module(dotted, path, ast.get_docstring(tree) or "", len(lines), consts, classes, funcs,
                  _options(tree), sorted(set(pkg)))


def discover() -> list[Module]:
    mods = []
    for rel, pkg in SOURCES:
        base = ROOT / rel
        for p in sorted(base.rglob("*.py")):
            parts = list(p.relative_to(base).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            dotted = ".".join([pkg] + parts)
            mods.append(extract(p, dotted))
    return mods

# --------------------------------------------------------------------------- notes


def load_notes(dotted: str) -> dict[str, str]:
    f = NOTES / f"{dotted}.notes"
    if not f.exists():
        return {}
    out, key, buf = {}, None, []
    for line in f.read_text().splitlines():
        m = re.match(r"^@@\s+(.+?)\s*$", line)
        if m:
            if key is not None:
                out[key] = "\n".join(buf).strip()
            key, buf = m.group(1), []
        else:
            buf.append(line)
    if key is not None:
        out[key] = "\n".join(buf).strip()
    return out

# --------------------------------------------------------------------------- rendering

STYLE_HREF = {"root": "assets/style.css", "api": "../assets/style.css"}


def esc(s: str) -> str:
    return html.escape(s, quote=True)


class Linker:
    """Resolves [[dotted.symbol]] references against the extracted modules."""

    def __init__(self, mods: list[Module]):
        self.targets: dict[str, tuple[str, str]] = {}
        for m in mods:
            self.targets[m.dotted] = (m.dotted, "")
            for f in m.funcs:
                self.targets[f"{m.dotted}.{f.name}"] = (m.dotted, f.name)
            for c in m.classes:
                self.targets[f"{m.dotted}.{c.name}"] = (m.dotted, c.name)
                for meth in c.methods:
                    self.targets[f"{m.dotted}.{meth.qual}"] = (m.dotted, meth.qual)
                for fl in c.fields:
                    self.targets[f"{m.dotted}.{c.name}.{fl.name}"] = (m.dotted, c.name)
            for k in m.consts:
                self.targets[f"{m.dotted}.{k.name}"] = (m.dotted, "constants")
        self.broken: list[tuple[str, str]] = []

    def __call__(self, text: str, where: str, prefix: str) -> str:
        def rep(mt):
            ref = mt.group(1)
            label = mt.group(2) or ref.split(".")[-1]
            if ref in ("index", "library", "concepts", "experiments", "api"):
                page = "api/index.html" if ref == "api" else f"{ref}.html"
                return f'<a href="{prefix}{page}">{esc(label)}</a>'
            t = self.targets.get(ref)
            if not t:
                self.broken.append((where, ref))
                return f"<code>{esc(label)}</code>"
            page, anchor = t
            href = f"{prefix}api/{page}.html" + (f"#{anchor}" if anchor else "")
            return f'<a class="xref" href="{href}"><code>{esc(label)}</code></a>'
        return re.sub(r"\[\[([\w.\-]+)(?:\|([^\]]+))?\]\]", rep, text)


def doc_html(doc: str) -> str:
    """Docstrings as preformatted-ish paragraphs (they are plain text, not markup)."""
    if not doc:
        return ""
    paras = re.split(r"\n\s*\n", doc.strip())
    out = []
    for p in paras:
        if re.search(r"^\s{2,}\S", p, re.M) or re.search(r"^\s*[*\-] ", p, re.M):
            out.append(f'<pre class="docstring">{esc(p)}</pre>')
        else:
            out.append(f"<p>{esc(' '.join(p.split()))}</p>")
    return '<div class="docstring-block"><div class="label">Docstring</div>' + "".join(out) + "</div>"


NAV = [("index", "Overview"), ("library", "Library guide"), ("concepts", "Concepts & data structures"),
       ("experiments", "Experiments"), ("api", "API reference")]


def layout(title: str, body: str, where: str, mods: list[Module], current: str) -> str:
    prefix = "" if where == "root" else "../"
    nav = []
    for key, label in NAV:
        href = prefix + ("api/index.html" if key == "api" else f"{key}.html")
        cls = ' class="here"' if current == key else ""
        nav.append(f'<a href="{href}"{cls}>{label}</a>')
    groups = {"core library (fgsd)": [], "viewer (PyMOL)": [], "experiments · pilot": [],
              "experiments · stage B": [], "experiments · whole PDB": [], "experiments": [], "tooling": []}
    for m in mods:
        d = m.dotted
        g = ("tooling" if d.startswith("scripts") else "viewer (PyMOL)" if d.startswith("viewer")
             else "experiments · pilot" if d.startswith("experiments.pilot")
             else "experiments · stage B" if d.startswith("experiments.stage_b")
             else "experiments · whole PDB" if d.startswith("experiments.whole_pdb")
             else "experiments" if d.startswith("experiments") else "core library (fgsd)")
        groups[g].append(m)
    side = []
    for g, ms in groups.items():
        side.append(f'<div class="navgroup">{esc(g)}</div>')
        for m in ms:
            cls = ' class="here"' if current == m.dotted else ""
            short = m.dotted
            for pre in ("experiments.pilot.", "experiments.stage_b.", "experiments.whole_pdb.", "experiments.",
                        "fgsd.", "viewer.", "scripts."):
                if short.startswith(pre):
                    short = short[len(pre):]
                    break
            side.append(f'<a href="{prefix}api/{m.dotted}.html"{cls}><code>{esc(short)}</code></a>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · fgsd docs</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&display=swap">
<link rel="stylesheet" href="{prefix}{STYLE_HREF['root']}">
</head><body>
<header class="top"><a class="brand" href="{prefix}index.html">fgsd <span>documentation</span></a><nav>{''.join(nav)}</nav></header>
<div class="shell">
<aside class="side" aria-label="Modules">{''.join(side)}</aside>
<main class="main">{body}</main>
</div>
<footer class="foot">Generated by <code>scripts/build_docs.py</code> from the source and the notes in <code>docs/notes/</code>. Edit those, not the HTML.</footer>
</body></html>
"""


def arg_table(f: Func, notes: dict, link, where: str, missing: list) -> str:
    if not f.args:
        return '<p class="muted">No arguments.</p>'
    rows = []
    for a in f.args:
        key = f"{f.qual}({a.name.lstrip('*')})"
        meaning = notes.get(key)
        if meaning is None:
            missing.append(("argument", key))
            meaning_html = '<span class="missing">not documented</span>'
        else:
            meaning_html = link(meaning, where, "../")
        default = "" if a.default is None else f"<code>{esc(a.default)}</code>"
        kind = "" if a.kind == "positional" else f'<span class="tag">{esc(a.kind)}</span> '
        rows.append(f"<tr><td><code>{esc(a.name)}</code></td><td>{kind}<code>{esc(a.annotation)}</code></td>"
                    f"<td>{default or '<span class=muted>required</span>'}</td><td>{meaning_html}</td></tr>")
    return ('<div class="scroll"><table class="args"><thead><tr><th>Argument</th><th>Type</th><th>Default</th>'
            '<th>Meaning</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>")


def sig(f: Func) -> str:
    parts = []
    for a in f.args:
        s = a.name + (f": {a.annotation}" if a.annotation else "") + (f" = {a.default}" if a.default is not None else "")
        parts.append(s)
    star = any(a.kind == "keyword-only" for a in f.args) and not any(a.kind == "*args" for a in f.args)
    if star:
        i = next(k for k, a in enumerate(f.args) if a.kind == "keyword-only")
        parts.insert(i, "*")
    ret = f" -> {f.returns}" if f.returns else ""
    one = f"{f.name}({', '.join(parts)}){ret}"
    if len(one) <= 88:
        return one
    return f"{f.name}(\n    " + ",\n    ".join(parts) + f"\n){ret}"


def render_func(f: Func, m: Module, notes: dict, link, missing: list, level: str = "h3") -> str:
    where = f"{m.dotted}.{f.qual}"
    note = notes.get(f.qual)
    if note is None:
        missing.append(("symbol", f.qual))
    deco = "".join(f'<span class="tag">@{esc(d)}</span> ' for d in f.decorators)
    priv = ' <span class="tag">internal</span>' if f.name.startswith("_") else ""
    nested = ""
    if f.nested:
        nested = '<p class="muted">Nested helpers: ' + ", ".join(f"<code>{esc(n)}</code>" for n in f.nested) + "</p>"
    return f"""<article class="sym" id="{esc(f.qual)}">
<{level}><a href="#{esc(f.qual)}">{esc(f.qual)}</a>{priv}</{level}>
<div class="meta">{deco}<span>{esc(str(m.path.relative_to(ROOT)))}:{f.line}</span></div>
<pre class="sig"><code>{esc(sig(f))}</code></pre>
{('<div class="note">' + link(note, where, "../") + '</div>') if note else '<p class="missing">No annotation yet.</p>'}
{arg_table(f, notes, link, where, missing)}
{nested}
{doc_html(f.doc)}
</article>"""


def render_class(c: Klass, m: Module, notes: dict, link, missing: list) -> str:
    where = f"{m.dotted}.{c.name}"
    note = notes.get(c.name)
    if note is None:
        missing.append(("symbol", c.name))
    fields = ""
    if c.fields:
        rows = []
        for fl in c.fields:
            k = f"{c.name}.{fl.name}"
            mean = notes.get(k)
            if mean is None and not fl.comment:
                missing.append(("field", k))
            parts = []
            if mean:
                parts.append(link(mean, where, "../"))
            if fl.comment:
                parts.append(f'<span class="muted">source comment: {esc(fl.comment)}</span>')
            rows.append(f"<tr><td><code>{esc(fl.name)}</code></td><td><code>{esc(fl.annotation)}</code></td>"
                        f"<td>{'' if fl.default is None else '<code>' + esc(fl.default) + '</code>'}</td>"
                        f"<td>{'<br>'.join(parts) or '<span class=missing>not documented</span>'}</td></tr>")
        fields = ('<h4>Fields</h4><div class="scroll"><table class="args"><thead><tr><th>Field</th><th>Type</th>'
                  '<th>Default</th><th>Meaning</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>")
    meths = "".join(render_func(f, m, notes, link, missing, "h4") for f in c.methods)
    kind = "dataclass" if c.is_dataclass else "class"
    bases = f"({', '.join(c.bases)})" if c.bases else ""
    return f"""<article class="sym cls" id="{esc(c.name)}">
<h3><a href="#{esc(c.name)}">{esc(c.name)}</a> <span class="tag">{kind}</span></h3>
<div class="meta"><span>{esc(str(m.path.relative_to(ROOT)))}:{c.line}</span></div>
<pre class="sig"><code>class {esc(c.name)}{esc(bases)}</code></pre>
{('<div class="note">' + link(note, where, "../") + '</div>') if note else '<p class="missing">No annotation yet.</p>'}
{fields}
{doc_html(c.doc)}
{('<div class="methods">' + meths + '</div>') if meths else ''}
</article>"""


def render_module(m: Module, link, mods) -> tuple[str, list]:
    notes = load_notes(m.dotted)
    missing: list = []
    known = {"module"} | {f.qual for f in m.funcs} | {c.name for c in m.classes}
    for c in m.classes:
        known |= {f.qual for f in c.methods} | {f"{c.name}.{fl.name}" for fl in c.fields}
    for f in m.funcs + [x for c in m.classes for x in c.methods]:
        known |= {f"{f.qual}({a.name.lstrip('*')})" for a in f.args}
    known |= {fl for o in m.options for fl in o.flags}
    known |= {k.name for k in m.consts}
    stray = [k for k in notes if k not in known]
    where = m.dotted
    mod_note = notes.get("module")
    if mod_note is None:
        missing.append(("symbol", "module"))
    toc = []
    if m.options:
        toc.append('<a href="#cli">Command line</a>')
    if m.consts:
        toc.append('<a href="#constants">Constants</a>')
    toc += [f'<a href="#{esc(c.name)}"><code>{esc(c.name)}</code></a>' for c in m.classes]
    toc += [f'<a href="#{esc(f.name)}"><code>{esc(f.name)}</code></a>' for f in m.funcs]
    cli = ""
    if m.options:
        rows = []
        for o in m.options:
            n = next((notes[fl] for fl in o.flags if fl in notes), None)
            if n is None and not o.help:
                missing.append(("option", o.flags[0]))
            parts = []
            if o.help:
                parts.append(esc(o.help))
            if n:
                parts.append(link(n, where, "../"))
            dflt = o.default or ("off" if o.action == "store_true" else "")
            rows.append(f"<tr><td>{' '.join('<code>' + esc(x) + '</code>' for x in o.flags)}</td>"
                        f"<td><code>{esc(o.type or ('flag' if o.action else 'str'))}</code></td>"
                        f"<td>{'<code>' + esc(dflt) + '</code>' if dflt else ''}</td>"
                        f"<td>{'<br>'.join(parts) or '<span class=missing>not documented</span>'}</td></tr>")
        run = (f"python -m {m.dotted}" if m.dotted.startswith(("fgsd", "experiments")) else
               f"pymol -cq {m.path.relative_to(ROOT)} --" if m.dotted.startswith("viewer") else
               f"python {m.path.relative_to(ROOT)}")
        cli = (f'<section id="cli"><h2>Command line</h2><pre class="sig"><code>micromamba run -n fgsd {esc(run)} [options]</code></pre>'
               '<div class="scroll"><table class="args"><thead><tr><th>Option</th><th>Type</th><th>Default</th>'
               '<th>Meaning</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div></section>")
    consts = ""
    if m.consts:
        rows = []
        for k in m.consts:
            n = notes.get(k.name)
            rows.append(f"<tr><td><code>{esc(k.name)}</code></td><td><code>{esc(k.value)}</code></td>"
                        f"<td>{link(n, where, '../') if n else esc(k.comment)}</td></tr>")
        consts = ('<section id="constants"><h2>Constants</h2><div class="scroll"><table class="args"><thead><tr>'
                  '<th>Name</th><th>Value</th><th>Meaning</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div></section>")
    classes = "".join(render_class(c, m, notes, link, missing) for c in m.classes)
    funcs = "".join(render_func(f, m, notes, link, missing) for f in m.funcs)
    deps = ""
    if m.imports_from_pkg:
        deps = '<p class="muted">Imports from the package: ' + ", ".join(f"<code>{esc(d)}</code>" for d in m.imports_from_pkg) + "</p>"
    body = f"""<div class="eyebrow">{esc(str(m.path.relative_to(ROOT)))} · {m.lines} lines</div>
<h1><code>{esc(m.dotted)}</code></h1>
{('<div class="note lead">' + link(mod_note, where, "../") + '</div>') if mod_note else ''}
{deps}
<nav class="toc">{' '.join(toc)}</nav>
{doc_html(m.doc)}
{cli}
{consts}
{('<section><h2>Classes</h2>' + classes + '</section>') if classes else ''}
{('<section><h2>Functions</h2>' + funcs + '</section>') if funcs else ''}"""
    return body, missing, stray


def render_api_index(mods, stats) -> str:
    rows = []
    for m in mods:
        first = (m.doc.strip().splitlines() or [""])[0]
        nsym, nmiss = stats[m.dotted]
        rows.append(f'<tr><td><a href="{m.dotted}.html"><code>{esc(m.dotted)}</code></a></td>'
                    f'<td>{esc(first)}</td><td class="num">{m.lines}</td>'
                    f'<td class="num">{len(m.funcs) + sum(len(c.methods) for c in m.classes)}</td>'
                    f'<td class="num">{nmiss}</td></tr>')
    return ("<h1>API reference</h1><p class=\"lede\">One page per source file, extracted from the code "
            "(signatures, arguments, defaults, fields, options) and annotated by hand. The last column counts items "
            "still missing a note.</p><div class=\"scroll\"><table class=\"args\"><thead><tr><th>Module</th><th>Summary</th>"
            "<th class=num>Lines</th><th class=num>Functions</th><th class=num>Undocumented</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="exit with status 1 if anything is undocumented")
    a = ap.parse_args()
    mods = discover()
    link = Linker(mods)
    (DOCS / "api").mkdir(parents=True, exist_ok=True)
    all_missing, all_stray, stats = [], [], {}
    for m in mods:
        body, missing, stray = render_module(m, link, mods)
        (DOCS / "api" / f"{m.dotted}.html").write_text(layout(m.dotted, body, "api", mods, m.dotted))
        stats[m.dotted] = (0, len(missing))
        all_missing += [(m.dotted, *x) for x in missing]
        all_stray += [(m.dotted, k) for k in stray]
    (DOCS / "api" / "index.html").write_text(layout("API reference", render_api_index(mods, stats), "api", mods, "api"))
    for page in sorted(PAGES.glob("*.html")):
        body = link(page.read_text(), f"pages/{page.name}", "")
        title = re.search(r"<h1[^>]*>(.*?)</h1>", body, re.S)
        t = re.sub("<[^>]+>", "", title.group(1)) if title else page.stem
        (DOCS / page.name).write_text(layout(t, body, "root", mods, page.stem))

    by_kind = {}
    for _, kind, _k in all_missing:
        by_kind[kind] = by_kind.get(kind, 0) + 1
    print(f"modules: {len(mods)}; pages: {len(list(PAGES.glob('*.html')))}")
    print("undocumented:", by_kind or "none")
    for d, kind, k in all_missing[:40]:
        print(f"  {d}: {kind} {k}")
    if len(all_missing) > 40:
        print(f"  … {len(all_missing) - 40} more")
    for d, k in all_stray:
        print(f"  stray note (no such symbol): {d}: @@ {k}")
    for w, r in link.broken:
        print(f"  broken reference in {w}: [[{r}]]")
    if a.strict and (all_missing or all_stray or link.broken):
        sys.exit(1)


if __name__ == "__main__":
    main()
