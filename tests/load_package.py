import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
PACKAGE_NAME = "comfyui_minimax_music3_advanced"


def load_package():
    package = sys.modules.get(PACKAGE_NAME)
    if package is None:
        spec = importlib.util.spec_from_file_location(
            PACKAGE_NAME,
            ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)],
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE_NAME] = package
        spec.loader.exec_module(package)
    return package, sys.modules[f"{PACKAGE_NAME}.nodes"]
