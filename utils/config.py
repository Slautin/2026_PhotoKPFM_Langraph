"""Load an experiment YAML into a validated PhKPFMState."""
import yaml

from states.main_state import PhKPFMState
from utils.library import build_library


def load_config(path):
    """Parse the experiment YAML, build the composition grid, return a validated state."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    c = cfg["composition"]                                  # plate spec -> arrays
    cmap, x_gp = build_library(c["lib_type"], c["components"], c["plate"])
    cfg["composition"] = {
        "lib_type": c["lib_type"], "components": c["components"],
        "composition_map": cmap, "X_gp": x_gp,
    }
    return PhKPFMState(**cfg)                                # validates everything
