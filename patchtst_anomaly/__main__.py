"""让 ``python -m patchtst_anomaly`` 可以直接运行 CLI。"""
from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
