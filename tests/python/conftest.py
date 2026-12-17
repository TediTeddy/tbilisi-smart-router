import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tbilisi_router import load_graphs  # noqa: E402


@pytest.fixture(scope="session")
def graphs():
    return load_graphs()


@pytest.fixture(scope="session")
def fixture():
    return json.loads((ROOT / "tests" / "fixtures" / "parity.json").read_text(encoding="utf-8"))


@pytest.fixture
def blocked():
    """Block roads for one test: blocked(g, [edge ids]). Unblocked again afterwards."""
    touched = []

    def block(g, ids):
        touched.append(g)
        for i in ids:
            g.edges[i].blocked = True

    yield block
    for g in touched:
        g.unblock_all()
