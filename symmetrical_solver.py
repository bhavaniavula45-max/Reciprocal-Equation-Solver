"""Solve reciprocal polynomials by exposing their coefficient symmetry."""

from dataclasses import dataclass

import sympy as sp

from reciprocal_solver.equation_solver import (
    NonReciprocalEquationError,
    RootSolution,
    recognize_polynomial_form,
)
from reciprocal_solver.math_operations import normalize_polynomial
from reciprocal_solver.substitution_solver import (
    SubstitutionNotSuitableError,
    YValue,
    solve_by_substitution,
)


class SymmetricalMethodNotApplicableError(ValueError):
    """Raised when the symmetrical reduction cannot be applied."""


@dataclass(frozen=True)
class SymmetricalSolution:
    """Symmetry derivation and verified exact roots for a reciprocal equation."""

    standard_form: str
    variable: str
    degree: int
    coefficients: tuple[sp.Expr, ...]
    symmetric_decomposition: str
    reduced_even_form: str
    paired_reduced_form: str
    y_equation: str | None
    y_factorized_form: str | None
    y_values: tuple[YValue, ...]
    steps: tuple[str, ...]
    note: str | None
    real_roots: tuple[RootSolution, ...]
    complex_roots: tuple[RootSolution, ...]


def _power_text(variable: str, power: int, reciprocal: bool = False) -> str:
    if reciprocal:
        if power == 1:
            return f"1/{variable}"
        return f"1/{variable}^{power}"
    if power == 0:
        return "1"
    if power == 1:
        return variable
    return f"{variable}^{power}"


def _format_signed_sum(terms: list[tuple[sp.Expr, str]]) -> str:
    formatted_terms = []
    for coefficient, term in terms:
        if coefficient == 0:
            continue
        magnitude = abs(coefficient)
        body = term if magnitude == 1 else f"{sp.sstr(magnitude)}*{term}"
        if not formatted_terms:
            formatted_terms.append(("-" if coefficient < 0 else "") + body)
        else:
            sign = "-" if coefficient < 0 else "+"
            formatted_terms.append(f" {sign} {body}")
    return "".join(formatted_terms) if formatted_terms else "0"


def _original_decomposition(
    coefficients: tuple[sp.Expr, ...], degree: int, variable: str
) -> str:
    terms = []
    pair_count = (degree + 1) // 2
    for index in range(pair_count):
        high_power = degree - index
        low_power = index
        high_term = _power_text(variable, high_power)
        low_term = _power_text(variable, low_power)
        terms.append(
            (coefficients[index], f"({high_term} + {low_term})")
        )

    if degree % 2 == 0:
        middle_power = degree // 2
        terms.append(
            (
                coefficients[middle_power],
                _power_text(variable, middle_power),
            )
        )
    return _format_signed_sum(terms)


def _paired_quotient_form(polynomial: sp.Poly, variable: str) -> str:
    degree = polynomial.degree()
    if degree == 0:
        return sp.sstr(polynomial.as_expr()).replace("**", "^")

    half_degree = degree // 2
    coefficients = polynomial.all_coeffs()
    terms = []
    for index in range(half_degree):
        power = half_degree - index
        positive_power = _power_text(variable, power)
        reciprocal_power = _power_text(variable, power, reciprocal=True)
        terms.append(
            (coefficients[index], f"({positive_power} + {reciprocal_power})")
        )
    terms.append(
        (coefficients[half_degree], _power_text(variable, 0))
    )
    return _format_signed_sum(terms)


def solve_by_symmetry(
    input_text: str, variable: str = "x"
) -> SymmetricalSolution:
    """Show symmetric coefficient pairing and solve the reciprocal equation."""
    normalized = normalize_polynomial(input_text, variable)
    recognition = recognize_polynomial_form(normalized, variable)
    if not recognition.is_reciprocal:
        raise NonReciprocalEquationError(
            "The symmetrical method requires matching coefficients from the "
            "beginning and end of the polynomial."
        )

    try:
        substitution_solution = solve_by_substitution(input_text, variable)
    except SubstitutionNotSuitableError as error:
        raise SymmetricalMethodNotApplicableError(str(error)) from error

    symbol = sp.Symbol(variable)
    polynomial = sp.Poly(normalized.expression, symbol, domain="QQ")
    reduced_polynomial = polynomial
    steps = [
        f"Normalize the equation to {recognition.standard_form}. "
        f"The polynomial has degree {normalized.degree}.",
        "Reciprocal symmetry means each coefficient equals its mirror. "
        f"From highest power to constant, the coefficients are "
        f"[{', '.join(sp.sstr(value) for value in normalized.coefficients)}].",
        f"Pair the mirrored terms to write P({variable}) = "
        f"{_original_decomposition(normalized.coefficients, normalized.degree, variable)}.",
    ]

    if normalized.degree % 2:
        quotient, remainder = sp.div(
            polynomial, sp.Poly(symbol + 1, symbol, domain="QQ")
        )
        if not remainder.is_zero:
            raise SymmetricalMethodNotApplicableError(
                f"The odd-degree polynomial does not have the required "
                f"({variable} + 1) factor."
            )
        reduced_polynomial = quotient
        steps.append(
            f"Because the degree is odd, the two powers in each mirrored pair "
            f"have opposite parity, so P(-1) = 0. Factor "
            f"P({variable}) = ({variable} + 1)"
            f"({sp.sstr(quotient.as_expr()).replace('**', '^')}); keep "
            f"{variable} = -1 as a root."
        )
        steps.append(
            f"The remaining quotient is reciprocal: "
            f"R({variable}) = "
            f"{sp.sstr(quotient.as_expr()).replace('**', '^')}."
        )

    if reduced_polynomial.degree() > 0:
        half_degree = reduced_polynomial.degree() // 2
        substitution_variable = substitution_solution.substitution_variable
        steps.append(
            f"Divide the even-degree reciprocal polynomial by "
            f"{variable}^{half_degree}. Its paired form is "
            f"{_paired_quotient_form(reduced_polynomial, variable)}."
        )
        steps.append(
            f"Each pair is unchanged by replacing {variable} with "
            f"1/{variable}. Set {substitution_variable} = "
            f"{variable} + 1/{variable}; the symmetric pairs follow "
            f"S_0 = 2, S_1 = {substitution_variable}, and "
            f"S_k = {substitution_variable}*S_(k-1) - S_(k-2)."
        )
        steps.append(
            f"These identities reduce the paired equation to "
            f"{substitution_solution.y_equation}; its factorized form is "
            f"{substitution_solution.y_factorized_form}."
        )

    for step in substitution_solution.steps:
        if step.startswith(
            (
                "Solve for ",
                "Back-substitute ",
                "For ",
                "Substitute each exact root",
            )
        ):
            steps.append(step)
    if substitution_solution.y_equation is None and substitution_solution.note:
        steps.append(substitution_solution.note)

    return SymmetricalSolution(
        standard_form=recognition.standard_form,
        variable=variable,
        degree=normalized.degree,
        coefficients=normalized.coefficients,
        symmetric_decomposition=_original_decomposition(
            normalized.coefficients, normalized.degree, variable
        ),
        reduced_even_form=substitution_solution.reduced_even_form,
        paired_reduced_form=_paired_quotient_form(reduced_polynomial, variable),
        y_equation=substitution_solution.y_equation,
        y_factorized_form=substitution_solution.y_factorized_form,
        y_values=substitution_solution.y_values,
        steps=tuple(steps),
        note=substitution_solution.note,
        real_roots=substitution_solution.real_roots,
        complex_roots=substitution_solution.complex_roots,
    )
