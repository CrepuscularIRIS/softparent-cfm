"""Report paths shared by the historical update and sensitivity analyses."""

import os
from pathlib import Path

ROOT = Path("outputs/tgrs_temporal_extension_v2")
REPORTS = Path(os.environ.get("SOFTPARENT_REPORTS", ROOT / "reports"))
PAIRED = Path(os.environ.get("SOFTPARENT_PAIRED", "outputs/tgrs_temporal_update_v1/paired"))
