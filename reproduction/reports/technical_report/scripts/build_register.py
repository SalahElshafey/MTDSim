"""
Build the evidence-register tables from evidence/register.json.

Writes tables/register_summary.tex (one line per finding) and tables/evidence_register.tex (every
field). Run from anywhere:  python scripts/build_register.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$",
          "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex(text):
    return "".join(ESCAPE.get(c, c) for c in str(text))


def files(text):
    # File references are typeset in monospace and may break after a separator.
    def breakable(p):
        return tex(p).replace("/", r"/\allowbreak{}").replace(r"\_", r"\_\allowbreak{}")
    parts = [rf"\texttt{{{breakable(p.strip())}}}" for p in str(text).split(";")]
    return "; ".join(parts)


def main():
    register = json.loads((HERE / "evidence" / "register.json").read_text(encoding="utf-8"))
    findings = register["findings"]
    (HERE / "tables").mkdir(exist_ok=True)

    summary = [r"\begin{longtable}{@{}L{1.7cm}L{5.8cm}L{2.3cm}L{4.2cm}@{}}",
               r"\caption{Evidence register summary. Full entries, with sources and reproduction commands, are kept in \file{evidence/register.json}.}\label{tab:register-summary}\\",
               r"\toprule ID & Finding & Level & Status \\ \midrule \endfirsthead",
               r"\toprule ID & Finding & Level & Status \\ \midrule \endhead",
               r"\bottomrule \endfoot"]
    for f in findings:
        summary.append(rf"\finding{{{tex(f['id'])}}} & {tex(f['title'])} & {tex(f['level'])} & {tex(', '.join(f['status']))} \\")
    summary.append(r"\end{longtable}")
    (HERE / "tables" / "register_summary.tex").write_text("\n".join(summary) + "\n", encoding="utf-8")

    fields = [("Date", "date", tex), ("Attribution", "attribution", tex), ("Commit", "commit", tex),
              ("Source", "source", files), ("Evidence", "evidence", files), ("Reproduce", "reproduce", files),
              ("Level", "level", tex), ("Implication", "implication", tex), ("Correction", "correction", tex),
              ("Status", "status", lambda s: tex(", ".join(s))), ("Open question", "question", tex),
              ("Decision", "decision", tex)]
    full = [r"\begin{longtable}{@{}L{2.4cm}L{12.0cm}@{}}",
            r"\caption{Evidence register, full entries (source: \file{evidence/register.json}).}\label{tab:register-full}\\",
            r"\toprule Field & Value \\ \midrule \endfirsthead",
            r"\toprule Field & Value \\ \midrule \endhead",
            r"\bottomrule \endfoot"]
    for i, f in enumerate(findings):
        if i:
            full.append(r"\midrule")
        full.append(rf"\multicolumn{{2}}{{@{{}}l}}{{\finding{{{tex(f['id'])}}}\quad\textbf{{{tex(f['title'])}}}}} \\* \addlinespace[2pt]")
        for label, key, fmt in fields:
            full.append(rf"{label} & {fmt(f[key])} \\*" if key != "decision" else rf"{label} & {fmt(f[key])} \\")
    full.append(r"\end{longtable}")
    (HERE / "tables" / "evidence_register.tex").write_text("\n".join(full) + "\n", encoding="utf-8")
    print(f"{len(findings)} entries written")


if __name__ == "__main__":
    main()
