from __future__ import annotations

import os

import numpy as np
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from bondengine.calendar import WEEKENDS_ONLY
from bondengine.instrument import TermSheetError
from bondengine.pricing import SettlementError, settlement_view
from bondengine.synth import SyntheticCase, random_bond

# Deterministic by default (derandomize) so CI is reproducible; set
# HYPOTHESIS_PROFILE=explore locally to search fresh examples.
settings.register_profile(
    "ci", max_examples=150, derandomize=True, deadline=None, database=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile("explore", max_examples=2000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


@st.composite
def synthetic_cases(draw) -> SyntheticCase:
    """A random tradable (bond, settlement, yield) drawn from the full convention space."""
    seed = draw(st.integers(min_value=0, max_value=2**32 - 1))
    rng = np.random.default_rng(seed)
    for attempt in range(20):
        try:
            bond = random_bond(rng, attempt)
        except TermSheetError:
            continue
        life = (bond.maturity_date - bond.issue_date).days
        frac = draw(st.floats(min_value=0.0, max_value=0.999))
        from datetime import timedelta

        settle = bond.issue_date + timedelta(days=int(frac * (life - 1)))
        try:
            settlement_view(bond, settle, WEEKENDS_ONLY)
        except (SettlementError, TermSheetError):
            continue
        y = draw(st.floats(min_value=-0.02, max_value=0.40))
        return SyntheticCase(bond, settle, y)
    raise AssertionError("could not draw a tradable case")
