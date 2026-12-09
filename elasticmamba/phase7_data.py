"""Separate fact family ranges for Phase 7."""
from .phase6_data import SEEDS, bank as inherited

ROLES={"train":71103,"calibration":71201,"discovery":71327,"confirmation":71419,"geometry":71503}
SEEDS.update({"p7-"+k:v for k,v in ROLES.items()})


def bank(tok,role,count,mixed=False):
    return inherited(tok,"p7-"+role,count,mixed=mixed)
