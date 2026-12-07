"""Minimal pytest-compatible shim (fixtures, parametrize, skipif, raises)
sufficient to run the repository's test_stable_deferred.py without pytest."""
import functools
import inspect
import shutil
import tempfile
import unittest
from pathlib import Path


class RaisesProxy:
    def __init__(self, expected):
        self.expected = expected
        self.match = None

    def __call__(self, expected, *, match=None):
        return RaisesProxy(expected)._set_match(match)

    def _set_match(self, match):
        self.match = match
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError(
                f"{getattr(self.expected, '__name__', self.expected)} not raised"
            )
        if not issubclass(exc_type, self.expected):
            return False
        if self.match is not None and self.match not in str(exc):
            raise AssertionError(
                f"pattern {self.match!r} not found in {str(exc)!r}"
            )
        return True


raises = RaisesProxy(Exception)


def skipif(condition, reason=""):
    def decorator(func):
        if condition:

            @functools.wraps(func)
            def skipped(*args, **kwargs):
                raise unittest.SkipTest(reason)

            return skipped
        return func

    return decorator


def parametrize(arg_name, values):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            for value in values:
                call_kwargs = dict(kwargs)
                call_kwargs[arg_name] = value
                func(self, *args, **call_kwargs)

        return wrapper

    return decorator


class _Mark:
    parametrize = staticmethod(parametrize)
    skipif = staticmethod(skipif)


mark = _Mark()


_FIXTURES = {}


def fixture(func=None, *, scope="function"):
    def register(fn):
        _FIXTURES[fn.__name__] = fn
        return fn

    if func is None:
        return register
    return register(func)


def _build_fixtures(func, tmp_path):
    sig = inspect.signature(func)
    kwargs = {}
    for name in sig.parameters:
        if name == "self":
            continue
        if name == "tmp_path":
            kwargs[name] = tmp_path
        elif name in _FIXTURES:
            fixture_func = _FIXTURES[name]
            fsig = inspect.signature(fixture_func)
            fkwargs = {}
            if "tmp_path" in fsig.parameters:
                fkwargs["tmp_path"] = tmp_path
            kwargs[name] = fixture_func(**fkwargs)
    return kwargs


def run_module(module_name):
    mod = __import__(module_name)
    suite = unittest.TestSuite()

    for attr_name in dir(mod):
        attr = getattr(mod, attr_name)
        if not (isinstance(attr, type) and attr_name.startswith("Test")):
            continue
        for method_name in dir(attr):
            if not method_name.startswith("test_"):
                continue
            if not callable(getattr(attr, method_name)):
                continue

            def make_test(cls, mname):
                def test_case():
                    tmp = Path(tempfile.mkdtemp(prefix="pytest_shim_"))
                    try:
                        m = getattr(cls, mname)
                        kwargs = _build_fixtures(m, tmp)
                        m(cls(), **kwargs)
                    finally:
                        shutil.rmtree(tmp, ignore_errors=True)

                test_case.__name__ = f"{attr_name}.{mname}"
                return test_case

            suite.addTest(
                unittest.FunctionTestCase(
                    make_test(attr, method_name),
                    description=f"{attr_name}.{method_name}",
                )
            )

    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1
