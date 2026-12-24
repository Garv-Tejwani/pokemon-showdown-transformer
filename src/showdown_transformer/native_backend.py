"""Optional local extension. Set SHOWDOWN_NATIVE=off or required before import."""
import os
from importlib import import_module

mode = os.environ.get("SHOWDOWN_NATIVE", "auto").lower()
if mode not in ("auto", "off", "required"):
    raise ValueError("SHOWDOWN_NATIVE must be auto, off or required")
native = None
if mode != "off":
    try:
        native = import_module("showdown_transformer._native")
    except ModuleNotFoundError as err:
        if mode == "required" or err.name != "showdown_transformer._native":
            raise
