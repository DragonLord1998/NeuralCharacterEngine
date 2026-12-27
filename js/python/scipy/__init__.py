"""The few functions of SciPy that the engine needs, for Python in a browser: the real one would be 14 MB more to load and take seconds to
start. Same names, same numbers: tests/browser.mjs compares them with the real SciPy. Nothing else of SciPy is here."""


def missing(name):
    """whatever else a module asks for when it is loaded: it can be loaded, but not use that"""
    if name.startswith("__"):
        raise AttributeError(name)

    def not_here(*_, **__):
        raise NotImplementedError(f"{name} of SciPy is not there in a browser")

    return not_here
