"""
scripts/compile_manuscript_pdf.py

Compiles paper/ieee-v2/main.tex using TinyTeX pdflatex and bibtex,
and copies the resulting PDF to paper/ieee-v2/manuscript.pdf.
"""

import os
import sys
import subprocess
import shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAPER_DIR = os.path.join(ROOT, "paper", "ieee-v2")
TINYTEX_BIN = r"C:\Users\ASUS\AppData\Local\Programs\TinyTeX\TinyTeX\bin\windows"

def main():
    print("Compiling IEEE Manuscript V2 PDF...")
    env = os.environ.copy()
    env["PATH"] = TINYTEX_BIN + os.pathsep + env.get("PATH", "")

    pdflatex = os.path.join(TINYTEX_BIN, "pdflatex.exe")
    bibtex = os.path.join(TINYTEX_BIN, "bibtex.exe")

    assert os.path.exists(pdflatex), f"pdflatex not found: {pdflatex}"
    assert os.path.exists(bibtex), f"bibtex not found: {bibtex}"

    # Step 1: pdflatex pass 1
    print("Pass 1: pdflatex...")
    r1 = subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=PAPER_DIR, env=env, capture_output=True, text=True)
    if r1.returncode != 0:
        print("Pass 1 stdout:", r1.stdout[-1000:])
        print("Pass 1 stderr:", r1.stderr[-1000:])

    # Step 2: bibtex
    print("Pass 2: bibtex...")
    r_bib = subprocess.run([bibtex, "main"], cwd=PAPER_DIR, env=env, capture_output=True, text=True)
    if r_bib.returncode != 0:
        print("Bibtex output:", r_bib.stdout[-1000:])

    # Step 3: pdflatex pass 2
    print("Pass 3: pdflatex...")
    subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=PAPER_DIR, env=env, capture_output=True, text=True)

    # Step 4: pdflatex pass 3 (resolve cross-references)
    print("Pass 4: pdflatex...")
    r4 = subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=PAPER_DIR, env=env, capture_output=True, text=True)

    pdf_src = os.path.join(PAPER_DIR, "main.pdf")
    pdf_dst = os.path.join(PAPER_DIR, "manuscript.pdf")

    if os.path.exists(pdf_src):
        shutil.copy2(pdf_src, pdf_dst)
        size = os.path.getsize(pdf_dst)
        print(f"SUCCESS: Generated {pdf_dst} ({size:,} bytes)")
    else:
        print("ERROR: main.pdf not generated!")
        sys.exit(1)

if __name__ == "__main__":
    main()
