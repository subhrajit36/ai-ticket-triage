import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCHEMA = {
    "categories": ["billing", "verification", "login_access", "technical_issue",
                   "account_closure", "feature_request", "other"],
    "urgency_levels": ["low", "medium", "high"],
}


@pytest.fixture
def schema():
    return {k: list(v) for k, v in SCHEMA.items()}
