"""Graph reciprocal polynomials and mark their verified real roots."""

from dataclasses import dataclass
import math

import numpy as np
import sympy as sp
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sympy.polys.polyerrors import PolynomialError

from reciprocal_solver.equation_solver import (
    MAX_FACTORIZATION_DEGREE,
    FactorizationNotSupportedError,
    NonReciprocalEquationError,
    RootSolution,
    create_verified_root_solutions,
    recognize_polynomial_form,
)
from reciprocal_solver.math_operations import normalize_polynomial


GRAPH_SAMPLE_COUNT = 1_000


class GraphIntervalError(ValueError):
    """Raised when the requested plotting interval is invalid."""


class GraphicalMethodError(ValueError):
    """Raised when the polynomial cannot be graphed reliably."""


@dataclass(frozen=True)
class GraphicalSolution:
    """The plotted polynomial and its exact, verified root analysis."""

    standard_form: str
    function_label: str
    variable: str
    degree: int
    interval: tuple[float, float]
    figure: Figure
    real_roots: tuple[RootSolution, ...]
    complex_roots: tuple[RootSolution, ...]
    roots_in_interval: tuple[RootSolution, ...]
    roots_outside_interval: tuple[RootSolution, ...]


def _sample_function(
    expression: sp.Expr,
    symbol: sp.Symbol,
    x_values: np.ndarray,
) -> np.ndarray:
    function = sp.lambdify(symbol, expression, modules="numpy")
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y_values = np.asarray(function(x_values), dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as error:
        raise GraphicalMethodError(
            "The polynomial values could not be represented for plotting. "
            "Try a narrower interval."
        ) from error

    if y_values.ndim == 0:
        y_values = np.full_like(x_values, y_values, dtype=np.float64)
    if not np.isfinite(y_values).any():
        raise GraphicalMethodError(
            "The polynomial is outside the numeric plotting range throughout "
            "this interval. Try a narrower interval."
        )
    return np.where(np.isfinite(y_values), y_values, np.nan)


def create_graphical_solution(
    input_text: str,
    x_min: float = -10.0,
    x_max: float = 10.0,
    variable: str = "x",
) -> GraphicalSolution:
    """Normalize, validate, solve, and graph a reciprocal polynomial."""
    if not math.isfinite(x_min) or not math.isfinite(x_max) or x_min >= x_max:
        raise GraphIntervalError(
            "Choose finite interval endpoints with the minimum less than the maximum."
        )

    normalized = normalize_polynomial(input_text, variable)
    recognition = recognize_polynomial_form(normalized, variable)
    if not recognition.is_reciprocal:
        raise NonReciprocalEquationError(
            "The graphical method requires a reciprocal polynomial: its "
            "coefficients must match from the beginning and end."
        )
    if normalized.degree > MAX_FACTORIZATION_DEGREE:
        raise FactorizationNotSupportedError(
            f"Graphical root analysis is currently supported through degree "
            f"{MAX_FACTORIZATION_DEGREE}; this polynomial has degree "
            f"{normalized.degree}."
        )

    symbol = sp.Symbol(variable)
    polynomial = sp.Poly(normalized.expression, symbol, domain="QQ")
    try:
        all_roots = polynomial.all_roots()
    except (NotImplementedError, PolynomialError, ValueError) as error:
        raise FactorizationNotSupportedError(
            "SymPy could not calculate the exact roots needed to mark the graph."
        ) from error

    root_multiplicities: dict[sp.Expr, int] = {}
    for root in all_roots:
        root_multiplicities[root] = root_multiplicities.get(root, 0) + 1
    real_roots, complex_roots = create_verified_root_solutions(
        normalized, polynomial, symbol, root_multiplicities
    )

    roots_in_interval = []
    roots_outside_interval = []
    plotted_root_positions = []
    for root in real_roots:
        try:
            position = float(sp.N(root.exact_value, 30))
        except (OverflowError, TypeError, ValueError):
            position = math.inf
        if math.isfinite(position) and x_min <= position <= x_max:
            roots_in_interval.append(root)
            plotted_root_positions.append(position)
        else:
            roots_outside_interval.append(root)

    x_values = np.linspace(x_min, x_max, GRAPH_SAMPLE_COUNT)
    y_values = _sample_function(normalized.expression, symbol, x_values)
    function_label = (
        f"P({variable}) = "
        f"{sp.sstr(normalized.expression).replace('**', '^')}"
    )

    figure = Figure(figsize=(9, 5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(
        x_values,
        y_values,
        color="#2864a5",
        linewidth=2.2,
        label=function_label,
        zorder=2,
    )
    axis.axhline(0, color="#344054", linewidth=1.0, zorder=1)
    axis.axvline(0, color="#667085", linewidth=0.9, zorder=1)
    if plotted_root_positions:
        axis.scatter(
            plotted_root_positions,
            np.zeros(len(plotted_root_positions)),
            color="#c2414b",
            edgecolors="white",
            linewidths=1.0,
            s=75,
            label="SymPy-verified real roots",
            zorder=3,
        )

    axis.set_title(f"Graph of {function_label}")
    axis.set_xlabel(variable)
    axis.set_ylabel(f"P({variable})")
    axis.set_xlim(x_min, x_max)
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")

    return GraphicalSolution(
        standard_form=recognition.standard_form,
        function_label=function_label,
        variable=variable,
        degree=normalized.degree,
        interval=(x_min, x_max),
        figure=figure,
        real_roots=real_roots,
        complex_roots=complex_roots,
        roots_in_interval=tuple(roots_in_interval),
        roots_outside_interval=tuple(roots_outside_interval),
    )
