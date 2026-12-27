"""CI entry for H3 Forge inline image fallback tests."""
import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "tests" / "test_h3_forge_inline_images.py"
_SPEC = importlib.util.spec_from_file_location("test_h3_forge_inline_images_shared", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)

for _name, _value in vars(_MODULE).items():
    if _name.startswith("test_"):
        globals()[_name] = _value
