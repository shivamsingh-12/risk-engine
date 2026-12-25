# qre-native

The qre C++ risk engine from Python, through pybind11. It runs the same code as the `qre_run` engine and the `qre_serve` service, in-process, with no subprocess and no HTTP. The GIL is released while the engine computes.

```python
import numpy as np
import qre_native as qn

var, es = qn.var_es(prices, weights, method="fhs", confidence=0.99)      # next-day VaR and ES
bt = qn.rolling_backtest(prices, weights, method="garch_t")             # forecasts, losses, Kupiec, Christoffersen, Basel light
qn.black_scholes(100, [95, 100, 105], 0.04, 0.2, 0.5, call=True)["delta"]
```

- `prices` is a (days × assets) array of positive prices, oldest first.
- `weights` gives one weight per asset, as a fraction of portfolio value (negative means short).
- Losses come back as positive fractions of portfolio value.
- There are nine methods (`qn.METHODS`): historical, parametric, monte_carlo, ewma, fhs, garch, fhs_garch, garch_t and garch_evt.

## Install

From a checkout:

```
pip install ./python_bindings
```

This needs a C++23 compiler (GCC 12+, Clang 17+, Xcode 15+), CMake 3.20 or later, and Eigen 3.4 (`brew install eigen` or `apt install libeigen3-dev`). CI builds wheels for CPython 3.10–3.13 on Linux x86-64 and macOS arm64 with cibuildwheel. There is no sdist, because the engine's headers live outside this folder.

## Tests

```
pip install ./python_reference pytest
pytest -q python_bindings/tests
```

The tests check against the pure-Python reference package `qre`:
- historical, parametric, EWMA and filtered historical agree to 1e-12;
- the GARCH methods agree to the optimizers' tolerance;
- the backtest summary and Black-Scholes prices and Greeks agree;
- bad input raises `ValueError` with the engine's message;
- two threads run in parallel, because the GIL is released.
