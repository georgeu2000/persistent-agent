import importlib
import pkgutil

# Auto-discover and register all competition plugins in this package.
for _info in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_info.name}")
