# -*- coding: utf-8 -*-
"""
Menjalankan notebook ExportRadar_AI_Final_2017_2024.ipynb sel demi sel menggunakan nbclient,
mencetak progres live, dan menyimpan checkpoint setelah setiap sel selesai.
"""
import sys
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

NB_PATH = Path(r"D:\Coding Vscode\Projek Dataset Eskpor\Notebook\ExportRadar_AI_Final_2017_2024.ipynb")

def main():
    nb = nbformat.read(NB_PATH, as_version=4)
    client = NotebookClient(
        nb,
        timeout=3600,
        kernel_name="myenv_exportradar",
        resources={"metadata": {"path": str(NB_PATH.parent)}},
    )

    t_all = time.time()
    with client.setup_kernel():
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            first_line = ""
            for ln in cell.source.splitlines():
                ln_s = ln.strip()
                if ln_s and not ln_s.startswith("# ==="):
                    first_line = ln_s[:78]
                    break
            print(f"\n>>> [Cell {idx:02d}/{len(nb.cells)-1}] {first_line}", flush=True)
            tc = time.time()
            try:
                client.execute_cell(cell, idx)
            except Exception as e:
                nbformat.write(nb, NB_PATH)
                print(f"!!! ERROR di Cell {idx:02d} setelah {time.time()-tc:.1f}s: {e}", flush=True)
                raise
            # Print concise text outputs from cell
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    txt = out.get("text", "").rstrip()
                    if txt:
                        print(txt, flush=True)
            nbformat.write(nb, NB_PATH)
            print(f"<<< [Cell {idx:02d} DONE in {time.time()-tc:.1f}s]", flush=True)

    print(f"\n=== ALL CELLS EXECUTED SUCCESSFULLY IN {(time.time()-t_all)/60:.2f} MIN ===", flush=True)

if __name__ == "__main__":
    main()
