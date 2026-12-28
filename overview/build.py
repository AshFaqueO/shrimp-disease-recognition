"""Turns overview.html into "Project Overview.pdf".   python overview/build.py"""
import subprocess, tempfile
from pathlib import Path
R = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
    subprocess.run([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "--headless", "--disable-gpu", f"--user-data-dir={t}", "--no-pdf-header-footer",
                    f"--print-to-pdf={R / 'Project Overview.pdf'}", (R / "overview/overview.html").as_uri()], check=True, capture_output=True, timeout=90)
