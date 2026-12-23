"""Superviseur du pipeline mensuel : le relance après un plantage jusqu'à ce qu'il se termine proprement.

GDAL peut planter le processus en code natif (violation d'accès dans ntdll) quand des lectures HTTP
sont tronquées en parallèle. Chaque mois étant mis en cache, une relance reprend là où le calcul
s'était arrêté : il suffit de relancer.

    python -m damwatch.pipeline.supervise --workers 2
"""
from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime


def main(max_restarts: int = 30) -> int:
    cmd = [sys.executable, "-u", "-W", "ignore", "-m", "damwatch.pipeline.monthly", *sys.argv[1:]]
    for run in range(1, max_restarts + 1):
        print(f"{datetime.now():%H:%M:%S} lancement {run} : {' '.join(cmd[3:])}", flush=True)
        code = subprocess.call(cmd)
        if code == 0:
            print(f"{datetime.now():%H:%M:%S} pipeline terminé", flush=True)
            return 0
        print(f"{datetime.now():%H:%M:%S} arrêt anormal (code {code}), relance dans 30 s", flush=True)
        time.sleep(30)
    print("trop de relances, abandon", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
