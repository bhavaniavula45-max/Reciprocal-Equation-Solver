"""Construct and solve reciprocal polynomial models from independent coefficients."""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import sympy as sp

from reciprocal_solver.equation_solver import (
    MAX_FACTORIZATION_DEGREE,
    FactorizationSolution,
    recognize_reciprocal_polynomial,
    solve_reciprocal_equation,
)
from reciprocal_solver.math_operations import (
    PolynomialInputError,
    normalize_polynomial,
)


class EquationModellingInputError(ValueError):
    """Raised when model coefficients or degree are invalid."""


class UnsupportedModelDegreeError(EquationModellingInputError):
    """Raised when the requested model degree is outside solver support."""


@dataclass(frozen=True)
class ReciprocalEquationModel:
    """A reciprocal polynomial built from its independent coefficients."""

    degree: int
    variable: str
    independent_coefficients: tuple[sp.Rational, ...]
    coefficients: tuple[sp.Rational, ...]
    standard_form: str
    is_reciprocal: bool
    verification_pairs: tuple[str, ...]
    steps: tuple[str, ...]


def _parse_rational_coefficient(value: object, index: int) -> sp.Rational:
    source = "".join(str(value).split())
    if not source:
        raise EquationModellingInputError(
            f"Enter a value for independent coefficient a_{index}."
        )
    try:
        fraction = Fraction(source)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise EquationModellingInputError(
            f"Coefficient a_{index} must be a finite integer, decimal, or "
            "rational number such as 3/2."
        ) from error
    return sp.Rational(fraction.numerator, fraction.denominator)


def _coefficient_pairs(
    coefficients: tuple[sp.Rational, ...], degree: int, variable: str
) -> tuple[str, ...]:
    pair_count = (degree + 1) // 2
    pairs = []
    for index in range(pair_count):
        high_power = degree - index
        low_power = index
        high_value = coefficients[index]
        low_value = coefficients[-index - 1]
        high_term = variable if high_power == 1 else f"{variable}^{high_power}"
        low_term = (
            "1"
            if low_power == 0
            else variable
            if low_power == 1
            else f"{variable}^{low_power}"
        )
        pairs.append(
            f"Coefficient of {high_term}: {sp.sstr(high_value)}; "
            f"coefficient of {low_term}: {sp.sstr(low_value)} "
            f"({'match' if high_value == low_value else 'do not match'})."
        )
    if degree % 2 == 0:
        middle_power = degree // 2
        middle_term = (
            variable
            if middle_power == 1
            else f"{variable}^{middle_power}"
        )
        pairs.append(
            f"Middle coefficient of {middle_term} is its own mirror "
            f"({sp.sstr(coefficients[middle_power])})."
        )
    return tuple(pairs)


def build_reciprocal_model(
    degree: int,
    independent_coefficients: Sequence[object],
    variable: str = "x",
) -> ReciprocalEquationModel:
    """Mirror independent coefficients to construct a reciprocal polynomial."""
    if not isinstance(degree, int) or isinstance(degree, bool):
        raise UnsupportedModelDegreeError("Choose a whole-number polynomial degree.")
    if not 1 <= degree <= MAX_FACTORIZATION_DEGREE:
        raise UnsupportedModelDegreeError(
            f"Equation modelling supports degrees from 1 through "
            f"{MAX_FACTORIZATION_DEGREE}."
        )
    try:
        normalize_polynomial("1", variable)
    except PolynomialInputError as error:
        raise EquationModellingInputError(str(error)) from error

    if isinstance(independent_coefficients, (str, bytes)) or not isinstance(
        independent_coefficients, Sequence
    ):
        raise EquationModellingInputError(
            "Enter the independent coefficients as a list of numeric values."
        )
    values = tuple(independent_coefficients)

    expected_count = degree // 2 + 1
    if len(values) != expected_count:
        raise EquationModellingInputError(
            f"Degree {degree} requires {expected_count} independent coefficient(s); "
            f"received {len(values)}."
        )

    independent = tuple(
        _parse_rational_coefficient(value, index)
        for index, value in enumerate(values)
    )
    if independent[0] == 0:
        raise EquationModellingInputError(
            "The leading coefficient must be nonzero to keep the selected degree."
        )

    if degree % 2 == 0:
        coefficients = independent + tuple(reversed(independent[:-1]))
    else:
        coefficients = independent + tuple(reversed(independent))

    symbol = sp.Symbol(variable)
    polynomial = sp.Poly.from_list(coefficients, gens=symbol, domain="QQ")
    equation = f"{sp.sstr(polynomial.as_expr()).replace('**', '^')} = 0"
    try:
        recognition = recognize_reciprocal_polynomial(equation, variable)
    except PolynomialInputError as error:
        raise EquationModellingInputError(str(error)) from error

    if not recognition.is_reciprocal:
        raise EquationModellingInputError(
            "The generated coefficients failed the reciprocal symmetry check."
        )

    verification_pairs = _coefficient_pairs(
        recognition.coefficients, degree, variable
    )
    steps = (
        f"Select degree {degree}; a reciprocal polynomial of this degree needs "
        f"{expected_count} independent coefficient(s).",
        "Assign each entered coefficient to a power and its mirror power; for "
        "even degree, the middle coefficient is unpaired.",
        f"Build the descending coefficient list "
        f"[{', '.join(sp.sstr(value) for value in recognition.coefficients)}] "
        "by copying those values into the mirrored positions.",
        f"Write the resulting equation as {recognition.standard_form}.",
        "Verify reciprocity by checking each coefficient against its reverse-order "
        "partner; all mirrored pairs match.",
    )
    return ReciprocalEquationModel(
        degree=degree,
        variable=variable,
        independent_coefficients=independent,
        coefficients=recognition.coefficients,
        standard_form=recognition.standard_form,
        is_reciprocal=recognition.is_reciprocal,
        verification_pairs=verification_pairs,
        steps=steps,
    )


def solve_reciprocal_model(
    model: ReciprocalEquationModel,
) -> FactorizationSolution:
    """Solve a generated model with the existing exact reciprocal solver."""
    if not isinstance(model, ReciprocalEquationModel):
        raise EquationModellingInputError(
            "Generate a reciprocal equation model before solving it."
        )
    if not model.is_reciprocal:
        raise EquationModellingInputError(
            "Only a model that passes the reciprocal check can be solved."
        )
    return solve_reciprocal_equation(model.standard_form, model.variable)
