"""OILRouter public interface."""

__version__ = "36.0.1"
__all__ = ["Router"]


def __getattr__(name):
    if name == "Router":
        from .router import Router

        return Router
    raise AttributeError(name)
