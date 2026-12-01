"""Batch driver used to generate the FE dataset (cleaned copy of the original script).

For each design point in the DOE table, a Workbench journal (.wbjn) sets the six
thickness parameters, regenerates the geometry, remeshes, solves the transient
thermal -> transient structural chain, and renames the CSV that the APDL
post-processing step writes. Points are run in batches of 50 per Workbench
session to release memory between batches.

Robustness measures that the 1,200-point run needed:
  * every design point is wrapped in try/except inside the journal, and a failed
    point is logged instead of stopping the batch;
  * a watchdog kills Workbench, MAPDL and the meshing server when no new result
    file appears for one hour (frozen solve), then moves on to the next batch.

Changes from the original: absolute paths replaced by command-line arguments,
the start row (hard-coded for a resumed run) made an argument, the keep-awake
helper removed, comments translated, and the watchdog measures idle time from
the start of the current batch at the earliest. The per-point Workbench steps
are unchanged.

Usage:
  python ansys_batch_runner.py --wbpj model.wbpj --doe Master_DOE_1200.csv \
      --out SIM_CSV_DATA --runwb2 "C:/Program Files/ANSYS Inc/ANSYS Student/v252/Framework/bin/Win64/RunWB2.exe"
"""
import argparse
import glob
import os
import subprocess
import time

import pandas as pd

BATCH_SIZE = 50
TIMEOUT_SECONDS = 3600  # no new result file for 1 h -> treat the batch as frozen


def write_journal(path, wbpj, batch_df, out_dir, fail_log):
    tmp_csv = os.path.join(out_dir, "ML_DATA_Extract_Temp.csv")
    with open(path, "w") as f:
        f.write('SetScriptVersion(Version="25.2.143")\n')
        f.write(f'Open(FilePath=r"{wbpj}")\n')
        f.write('system1 = GetAllSystems()[0]\n')
        f.write('geom_comp = system1.GetComponent(Name="Geometry")\n')
        f.write('model_comp = system1.GetComponent(Name="Model")\n')
        f.write('setup1 = system1.GetContainer(ComponentName="Setup")\n')
        for index, row in batch_df.iterrows():
            f.write('try:\n')
            # 1. thickness parameters in mm
            for p in ["P1", "P2", "P3", "P4", "P5", "P6"]:
                f.write(f'    Parameters.GetDesignPoint(Name="0").SetParameterExpression('
                        f'Parameter=Parameters.GetParameter(Name="{p}"), Expression="{row[p]} [mm]")\n')
            # 2. update geometry alone while Mechanical is closed (avoids geometry conflicts)
            f.write('    geom_comp.Update(AllDependencies=True)\n')
            # 3. open Mechanical, import the new geometry, mesh and solve
            f.write('    setup1.Edit()\n')
            f.write('    model_comp.Refresh()\n')
            f.write('    model_comp.Update(AllDependencies=True)\n')
            f.write('    Update()\n')
            # 4. rename the APDL output to the design-point row number
            f.write('    import os\n')
            f.write(f'    old_file = r"{tmp_csv}"\n')
            f.write(f'    new_file = r"{os.path.join(out_dir, f"ML_DATA_Extract_Row_{index + 1}.csv")}"\n')
            f.write('    if os.path.exists(old_file):\n')
            f.write('        if os.path.exists(new_file):\n')
            f.write('            os.remove(new_file)\n')
            f.write('        os.rename(old_file, new_file)\n')
            # 5. close Mechanical to release memory before the next point
            f.write('    setup1.Exit()\n')
            f.write('except Exception as e:\n')
            f.write('    try:\n')
            f.write('        setup1.Exit()\n')
            f.write('    except:\n')
            f.write('        pass\n')
            f.write(f'    log_f = open(r"{fail_log}", "a")\n')
            f.write(f'    log_f.write("Failed at Row {index + 1}: P1={row["P1"]}, P6={row["P6"]} | Error: " + str(e) + "\\n")\n')
            f.write('    log_f.close()\n')
        f.write('Save(Overwrite=True)\n')


def kill_ansys():
    for exe in ["RunWB2.exe", "ANSYS.exe", "AnsMeshingServer.exe"]:
        os.system(f"taskkill /F /IM {exe} /T >nul 2>&1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wbpj", required=True, help="Workbench project file")
    ap.add_argument("--doe", required=True, help="DOE table with columns P1..P6")
    ap.add_argument("--out", required=True, help="folder for result CSVs and Fail_Log.txt")
    ap.add_argument("--runwb2", required=True, help="path to RunWB2.exe")
    ap.add_argument("--start", type=int, default=0, help="row index to resume from")
    a = ap.parse_args()
    # Workbench runs from its own working directory, so every path must be absolute.
    # --out must also be the folder that the APDL post-processing (*CFOPEN) writes
    # ML_DATA_Extract_Temp.csv to; otherwise the rename step finds no file.
    a.wbpj, a.doe, a.out = (os.path.abspath(p) for p in (a.wbpj, a.doe, a.out))

    os.makedirs(a.out, exist_ok=True)
    fail_log = os.path.join(a.out, "Fail_Log.txt")
    df = pd.read_csv(a.doe)
    print(f"{len(df)} design points loaded")

    for start in range(a.start, len(df), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(df))
        print(f"batch {start + 1}-{end}")
        journal = os.path.abspath(f"temp_batch_{start}.wbjn")
        write_journal(journal, a.wbpj, df.iloc[start:end], a.out, fail_log)

        proc = subprocess.Popen(f'"{a.runwb2}" -R "{journal}"', shell=True)
        t0 = time.time()
        while proc.poll() is None:
            time.sleep(60)
            files = glob.glob(os.path.join(a.out, "ML_DATA_Extract_*.csv"))
            last = max((os.path.getctime(p) for p in files), default=t0)
            if time.time() - max(last, t0) > TIMEOUT_SECONDS:
                print("no new result for 1 h: killing Workbench, MAPDL and the mesher")
                kill_ansys()
                with open(fail_log, "a") as lf:
                    lf.write(f"CRITICAL TIMEOUT: batch {start + 1}-{end} froze and was killed.\n")
                break

        os.system("taskkill /F /IM RunWB2.exe /T >nul 2>&1")
        if os.path.exists(journal):
            os.remove(journal)


if __name__ == "__main__":
    main()
