"""Substitution-method solver for reciprocal polynomial equations."""

from dataclasses import dataclass

import sympy as sp
from sympy.polys.polyerrors import PolynomialError

from reciprocal_solver.equation_solver import (
    MAX_FACTORIZATION_DEGREE,
    FactorizationNotSupportedError,
    NonReciprocalEquationError,
    RootSolution,
    create_verified_root_solutions,
    recognize_polynomial_form,
)
from reciprocal_solver.math_operations import PolynomialForm, normalize_polynomial


class SubstitutionNotSuitableError(ValueError):
    """Raised when reciprocal substitution cannot be used for this input."""


@dataclass(frozen=True)
class YValue:
    """An exact solution of the transformed equation in the substitution variable."""

    exact_value: sp.Expr
    multiplicity: int
    approximation: sp.Expr


@dataclass(frozen=True)
class SubstitutionSolution:
    """Substitution steps and verified roots of a reciprocal equation."""

    standard_form: str
    variable: str
    substitution_variable: str
    degree: int
    reduced_even_form: str
    y_equation: str | None
    y_factorized_form: str | None
    y_values: tuple[YValue, ...]
    steps: tuple[str, ...]
    note: str | None
    real_roots: tuple[RootSolution, ...]
    complex_roots: tuple[RootSolution, ...]


def _symmetric_power(power: int, substitution: sp.Symbol) -> sp.Expr:
    """Return x^power + x^-power as a polynomial in x + 1/x."""
    if power == 0:
        return sp.Integer(2)
    if power == 1:
        return substitution

    previous = sp.Integer(2)
    current = substitution
    for _ in range(2, power + 1):
        previous, current = current, sp.expand(substitution * current - previous)
    return current


def _first_mismatch(coefficients: tuple[sp.Expr, ...]):
    for index in range(len(coefficients) // 2):
        opposite_index = len(coefficients) - index - 1
        if coefficients[index] != coefficients[opposite_index]:
            return index, coefficients[index], coefficients[opposite_index]
    return None


def _make_y_polynomial(
    polynomial: sp.Poly, substitution: sp.Symbol
) -> sp.Poly:
    """Convert an even reciprocal polynomial into Q(y), where y=x+1/x."""
    degree = polynomial.degree()
    if degree % 2:
        raise SubstitutionNotSuitableError(
            "The polynomial remaining after odd-degree handling must have even degree."
        )

    half_degree = degree // 2
    coefficients = polynomial.all_coeffs()
    transformed = coefficients[half_degree]
    for index in range(half_degree):
        paired_power = half_degree - index
        transformed += coefficients[index] * _symmetric_power(
            paired_power, substitution
        )
    return sp.Poly(sp.expand(transformed), substitution, domain="QQ")


def _accumulate_root(
    root_multiplicities: dict[sp.Expr, int],
    root_realness: dict[sp.Expr, bool],
    root: sp.Expr,
    multiplicity: int,
    is_real: bool,
) -> None:
    exact_root = sp.simplify(root)
    root_multiplicities[exact_root] = (
        root_multiplicities.get(exact_root, 0) + multiplicity
    )
    if exact_root in root_realness and root_realness[exact_root] != is_real:
        raise FactorizationNotSupportedError(
            f"SymPy produced conflicting real/complex classifications for "
            f"{sp.sstr(exact_root)}."
        )
    root_realness[exact_root] = is_real


def solve_by_substitution(
    input_text: str, variable: str = "x"
) -> SubstitutionSolution:
    """Solve a reciprocal equation using y = x + 1/x."""
    normalized = normalize_polynomial(input_text, variable)
    recognition = recognize_polynomial_form(normalized, variable)
    if not recognition.is_reciprocal:
        raise NonReciprocalEquationError(
            "The substitution method requires a reciprocal polynomial: its "
            "coefficients must match from the beginning and end."
        )
    if normalized.degree == 0:
        raise SubstitutionNotSuitableError(
            "A nonzero constant equation has no roots and no substitution variable."
        )
    if normalized.degree > MAX_FACTORIZATION_DEGREE:
        raise FactorizationNotSupportedError(
            f"Substitution solving is currently supported through degree "
            f"{MAX_FACTORIZATION_DEGREE}; this polynomial has degree "
            f"{normalized.degree}."
        )

    symbol = sp.Symbol(variable)
    original_polynomial = sp.Poly(normalized.expression, symbol, domain="QQ")
    reduced_polynomial = original_polynomial
    root_multiplicities: dict[sp.Expr, int] = {}
    root_realness: dict[sp.Expr, bool] = {}
    steps = [
        f"Normalize the input to {recognition.standard_form}. "
        f"Its degree is {normalized.degree}."
    ]
    note = None

    if normalized.degree % 2:
        if sp.simplify(original_polynomial.eval(-1)) != 0:
            raise SubstitutionNotSuitableError(
                f"The odd-degree reciprocal polynomial must have "
                f"({variable} + 1) as a factor."
            )
        quotient, remainder = sp.div(
            original_polynomial, sp.Poly(symbol + 1, symbol, domain="QQ")
        )
        if not remainder.is_zero:
            raise SubstitutionNotSuitableError(
                f"The odd-degree reciprocal polynomial does not have the required "
                f"factor ({variable} + 1)."
            )

        _accumulate_root(
            root_multiplicities, root_realness, sp.Integer(-1), 1, True
        )
        reduced_polynomial = quotient
        quotient_coefficients = tuple(quotient.all_coeffs())
        if _first_mismatch(quotient_coefficients) is not None:
            raise SubstitutionNotSuitableError(
                f"After removing the required ({variable} + 1) factor, the "
                "remaining polynomial is not reciprocal."
            )
        quotient_text = sp.sstr(quotient.as_expr()).replace("**", "^")
        steps.append(
            f"The degree is odd. Check {variable} = -1: reciprocal symmetry "
            f"gives a zero there, so factor P({variable}) = ({variable} + 1) "
            f"({quotient_text}). Record {variable} = -1 as a root."
        )
        steps.append(
            f"The quotient R({variable}) = {quotient_text} is even-degree and "
            "reciprocal, so the substitution applies to this quotient."
        )
        if quotient.degree() > 0:
            steps.append(
                f"Divide R({variable}) by {variable}^{quotient.degree() // 2} "
                "and pair its opposite powers."
            )
    else:
        coefficients_text = ", ".join(
            sp.sstr(value) for value in normalized.coefficients
        )
        steps.append(
            f"The degree is even and the coefficients "
            f"[{coefficients_text}] are symmetric, so divide by "
            f"{variable}^{normalized.degree // 2} and pair opposite powers."
        )

    reduced_form = (
        f"{sp.sstr(reduced_polynomial.as_expr()).replace('**', '^')} = 0"
    )
    substitution_name = next(
        candidate for candidate in ("y", "u", "t", "z") if candidate != variable
    )
    substitution = sp.Symbol(substitution_name)
    substitution_explanation = (
        f"Set {substitution_name} = {variable} + 1/{variable}. "
        f"Rewrite opposite powers using S_0 = 2, S_1 = {substitution_name}, "
        f"and S_k = {substitution_name}*S_(k-1) - S_(k-2)."
    )
    if substitution_name != "y":
        substitution_explanation += (
            f" The letter {substitution_name} avoids confusing the substitution "
            f"variable with the original variable {variable}."
        )
    steps.append(substitution_explanation)

    if reduced_polynomial.degree() == 0:
        y_polynomial = None
        y_roots = ()
        y_factorized = None
        y_equation = None
        note = (
            f"After taking out ({variable} + 1), the quotient is a nonzero "
            "constant, so the only root is -1."
        )
        steps.append(note)
    else:
        try:
            y_polynomial = _make_y_polynomial(reduced_polynomial, substitution)
            if y_polynomial.degree() != reduced_polynomial.degree() // 2:
                raise SubstitutionNotSuitableError(
                    "The transformed equation did not retain the expected degree."
                )
            y_roots = y_polynomial.all_roots()
            y_factorized = sp.factor(y_polynomial.as_expr())
        except (NotImplementedError, PolynomialError, ValueError) as error:
            if isinstance(error, SubstitutionNotSuitableError):
                raise
            raise FactorizationNotSupportedError(
                "SymPy could not form or solve the transformed equation in the "
                "supported rational-coefficient form."
            ) from error

        grouped_y_roots: dict[sp.Expr, int] = {}
        for y_root in y_roots:
            grouped_y_roots[y_root] = grouped_y_roots.get(y_root, 0) + 1
        expected_y_degree = reduced_polynomial.degree() // 2
        if sum(grouped_y_roots.values()) != expected_y_degree:
            raise FactorizationNotSupportedError(
                "SymPy did not return the complete transformed root set."
            )

        y_values = tuple(
            YValue(
                exact_value=y_root,
                multiplicity=multiplicity,
                approximation=sp.N(y_root, 12),
            )
            for y_root, multiplicity in grouped_y_roots.items()
        )
        y_equation = (
            f"{sp.sstr(y_polynomial.as_expr()).replace('**', '^')} = 0"
        )
        y_factorized = sp.sstr(y_factorized).replace("**", "^")
        steps.append(
            f"The equation becomes Q({substitution_name}) = 0, namely "
            f"{y_equation}; its factorized form is {y_factorized}."
        )
        steps.append(
            f"Solve for {substitution_name}: "
            + ", ".join(
                f"{substitution_name} = {sp.sstr(value.exact_value)}"
                + (
                    f" (multiplicity {value.multiplicity})"
                    if value.multiplicity > 1
                    else ""
                )
                for value in y_values
            )
            + "."
        )

        back_substitution_steps = []
        for y_root, multiplicity in grouped_y_roots.items():
            discriminant = sp.simplify(y_root**2 - 4)
            if y_root.is_real is None:
                raise FactorizationNotSupportedError(
                    f"SymPy could not classify the transformed root "
                    f"{sp.sstr(y_root)} as real or complex."
                )
            if discriminant == 0:
                repeated_root = sp.simplify(y_root / 2)
                _accumulate_root(
                    root_multiplicities,
                    root_realness,
                    repeated_root,
                    2 * multiplicity,
                    True,
                )
                note = (
                    f"When {substitution_name} = {sp.sstr(y_root)}, the "
                    "back-substitution quadratic has a repeated root; its "
                    "multiplicity doubles."
                )
                back_substitution_steps.append(
                    f"For {substitution_name} = {sp.sstr(y_root)}, "
                    f"{variable}^2 - ({sp.sstr(y_root)})*{variable} + 1 = 0 "
                    f"gives {variable} = {sp.sstr(repeated_root)} with "
                    f"multiplicity {2 * multiplicity}."
                )
            else:
                if not y_root.is_real:
                    x_roots_are_real = False
                elif discriminant.is_positive:
                    x_roots_are_real = True
                elif discriminant.is_negative:
                    x_roots_are_real = False
                else:
                    sign_positive = sp.ask(sp.Q.positive(discriminant))
                    sign_negative = sp.ask(sp.Q.negative(discriminant))
                    if sign_positive is True:
                        x_roots_are_real = True
                    elif sign_negative is True:
                        x_roots_are_real = False
                    else:
                        raise FactorizationNotSupportedError(
                            f"SymPy could not determine the sign of the "
                            f"back-substitution discriminant for "
                            f"{sp.sstr(y_root)}."
                        )
                square_root = sp.sqrt(discriminant)
                positive_root = sp.simplify((y_root + square_root) / 2)
                negative_root = sp.simplify((y_root - square_root) / 2)
                _accumulate_root(
                    root_multiplicities,
                    root_realness,
                    positive_root,
                    multiplicity,
                    x_roots_are_real,
                )
                _accumulate_root(
                    root_multiplicities,
                    root_realness,
                    negative_root,
                    multiplicity,
                    x_roots_are_real,
                )
                back_substitution_steps.append(
                    f"For {substitution_name} = {sp.sstr(y_root)}, "
                    f"{variable}^2 - ({sp.sstr(y_root)})*{variable} + 1 = 0 "
                    f"gives {variable} = {sp.sstr(positive_root)} and "
                    f"{variable} = {sp.sstr(negative_root)} "
                    f"(each multiplicity {multiplicity})."
                )
        steps.append(
            f"Back-substitute every {substitution_name}-value by solving "
            f"{variable}^2 - ({substitution_name})*{variable} + 1 = 0."
        )
        steps.extend(back_substitution_steps)

    if y_polynomial is None:
        y_values = ()

    if sum(root_multiplicities.values()) != normalized.degree:
        raise FactorizationNotSupportedError(
            "The substitution did not produce the complete root set with "
            "multiplicities."
        )

    real_roots, complex_roots = create_verified_root_solutions(
        normalized,
        original_polynomial,
        symbol,
        root_multiplicities,
        root_realness,
    )
    steps.append(
        "Substitute each exact root into the original equation. The two sides "
        "agree for every root."
    )

    return SubstitutionSolution(
        standard_form=recognition.standard_form,
        variable=variable,
        substitution_variable=substitution_name,
        degree=normalized.degree,
        reduced_even_form=reduced_form,
        y_equation=y_equation,
        y_factorized_form=y_factorized,
        y_values=y_values,
        steps=tuple(steps),
        note=note,
        real_roots=real_roots,
        complex_roots=complex_roots,
    )
