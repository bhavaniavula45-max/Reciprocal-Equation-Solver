"""Recognition and factorization routines for reciprocal polynomials."""

from dataclasses import dataclass

import sympy as sp
from sympy.polys.polyerrors import PolynomialError

from reciprocal_solver.math_operations import (
    PolynomialForm,
    normalize_polynomial,
)


MAX_FACTORIZATION_DEGREE = 12


class NonReciprocalEquationError(ValueError):
    """Raised when the reciprocal-equation solver receives a non-reciprocal input."""


class FactorizationNotSupportedError(ValueError):
    """Raised when exact factorization or root analysis is unsupported."""


@dataclass(frozen=True)
class ReciprocalRecognition:
    """The normalized polynomial and the result of its coefficient check."""

    standard_form: str
    variable: str
    coefficients: tuple[sp.Expr, ...]
    degree: int
    is_reciprocal: bool
    first_mismatch: tuple[int, sp.Expr, sp.Expr] | None


@dataclass(frozen=True)
class RootSolution:
    """An exact root, its multiplicity, classification, and numeric approximation."""

    exact_value: sp.Expr
    multiplicity: int
    is_real: bool
    approximation: sp.Expr
    verification: str


@dataclass(frozen=True)
class FactorizationSolution:
    """The factorization steps and verified roots for a reciprocal equation."""

    standard_form: str
    factorized_form: str
    variable: str
    degree: int
    coefficients: tuple[sp.Expr, ...]
    steps: tuple[str, ...]
    note: str | None
    real_roots: tuple[RootSolution, ...]
    complex_roots: tuple[RootSolution, ...]


def recognize_polynomial_form(
    polynomial: PolynomialForm, variable: str
) -> ReciprocalRecognition:
    """Classify an already normalized polynomial by its coefficient symmetry."""
    coefficients = polynomial.coefficients
    mismatch = None

    for index in range(len(coefficients) // 2):
        opposite_index = len(coefficients) - index - 1
        if coefficients[index] != coefficients[opposite_index]:
            mismatch = (index, coefficients[index], coefficients[opposite_index])
            break

    return ReciprocalRecognition(
        standard_form=f"{sp.sstr(polynomial.expression).replace('**', '^')} = 0",
        variable=variable,
        coefficients=coefficients,
        degree=polynomial.degree,
        is_reciprocal=mismatch is None,
        first_mismatch=mismatch,
    )


def recognize_reciprocal_polynomial(
    input_text: str, variable: str = "x"
) -> ReciprocalRecognition:
    """Check whether a polynomial's coefficients are symmetric."""
    return recognize_polynomial_form(
        normalize_polynomial(input_text, variable), variable
    )


def _factorized_text(unit: sp.Expr, factors: list[tuple[sp.Expr, int]]) -> str:
    parts = []
    if unit != 1 or not factors:
        parts.append(sp.sstr(unit))

    for factor, multiplicity in factors:
        factor_text = f"({sp.sstr(factor).replace('**', '^')})"
        if multiplicity > 1:
            factor_text += f"^{multiplicity}"
        parts.append(factor_text)

    return " × ".join(parts)


def verify_root_by_substitution(
    polynomial: sp.Poly,
    original_left: sp.Expr,
    original_right: sp.Expr,
    variable: sp.Symbol,
    root: sp.Expr,
) -> str:
    """Substitute in both input sides, reducing exactly when needed."""
    defining_polynomial = getattr(root, "poly", None)
    if defining_polynomial is not None and hasattr(defining_polynomial, "as_expr"):
        try:
            root_polynomial = sp.Poly(
                defining_polynomial.as_expr(), variable, domain="QQ"
            )
        except (PolynomialError, TypeError, ValueError):
            root_polynomial = None
        if (
            root_polynomial is not None
            and root_polynomial.degree() > 0
            and polynomial.rem(root_polynomial).is_zero
        ):
            return "substitution reduced by the root's minimal polynomial"

    left_value = sp.simplify(original_left.subs(variable, root))
    right_value = sp.simplify(original_right.subs(variable, root))
    residual = sp.simplify(left_value - right_value)
    if residual == 0:
        return "original equation sides substituted directly"

    try:
        minimal_expression = sp.minimal_polynomial(root, variable)
        minimal_polynomial = sp.Poly(minimal_expression, variable, domain="QQ")
    except (NotImplementedError, PolynomialError, ValueError) as error:
        raise FactorizationNotSupportedError(
            f"Could not verify the exact root {sp.sstr(root)} by substitution."
        ) from error

    if polynomial.rem(minimal_polynomial).is_zero:
        return "substitution reduced by the root's minimal polynomial"

    raise FactorizationNotSupportedError(
        f"Root verification failed for {sp.sstr(root)}; the result was not accepted."
    )


def create_verified_root_solutions(
    normalized: PolynomialForm,
    polynomial: sp.Poly,
    variable: sp.Symbol,
    root_multiplicities: dict[sp.Expr, int],
    root_realness: dict[sp.Expr, bool] | None = None,
) -> tuple[tuple[RootSolution, ...], tuple[RootSolution, ...]]:
    """Classify, approximate, and verify a complete set of roots."""
    if sum(root_multiplicities.values()) != normalized.degree:
        raise FactorizationNotSupportedError(
            "SymPy did not return the complete root set with multiplicities."
        )

    real_roots = []
    complex_roots = []
    for root, multiplicity in root_multiplicities.items():
        is_real = (
            root_realness[root]
            if root_realness is not None and root in root_realness
            else root.is_real
        )
        if is_real is None:
            raise FactorizationNotSupportedError(
                f"SymPy could not determine whether {sp.sstr(root)} is real or complex."
            )

        verification = verify_root_by_substitution(
            polynomial,
            normalized.original_left,
            normalized.original_right,
            variable,
            root,
        )
        root_solution = RootSolution(
            exact_value=root,
            multiplicity=multiplicity,
            is_real=bool(is_real),
            approximation=sp.N(root, 12),
            verification=verification,
        )
        if root_solution.is_real:
            real_roots.append(root_solution)
        else:
            complex_roots.append(root_solution)

    return tuple(real_roots), tuple(complex_roots)


def solve_reciprocal_equation(
    input_text: str, variable: str = "x"
) -> FactorizationSolution:
    """Factor a reciprocal polynomial over the rationals and find all its roots."""
    normalized = normalize_polynomial(input_text, variable)
    recognition = recognize_polynomial_form(normalized, variable)
    if not recognition.is_reciprocal:
        raise NonReciprocalEquationError(
            "This method only solves reciprocal polynomials. The coefficients "
            "must match from the beginning and end."
        )

    if normalized.degree > MAX_FACTORIZATION_DEGREE:
        raise FactorizationNotSupportedError(
            f"Exact root analysis is currently supported through degree "
            f"{MAX_FACTORIZATION_DEGREE}; this polynomial has degree "
            f"{normalized.degree}. The recognition result is still valid."
        )

    symbol = sp.Symbol(variable)
    polynomial = sp.Poly(normalized.expression, symbol, domain="QQ")
    try:
        unit, factors = sp.factor_list(polynomial.as_expr(), symbol)
        all_roots = polynomial.all_roots()
    except (NotImplementedError, PolynomialError, ValueError) as error:
        raise FactorizationNotSupportedError(
            "SymPy could not factor and compute exact roots for this polynomial "
            "in the supported rational-coefficient form."
        ) from error

    factorized_form = _factorized_text(unit, factors)
    grouped_roots: dict[sp.Expr, int] = {}
    for root in all_roots:
        grouped_roots[root] = grouped_roots.get(root, 0) + 1
    real_roots, complex_roots = create_verified_root_solutions(
        normalized, polynomial, symbol, grouped_roots
    )

    note = None
    if (
        len(factors) == 1
        and factors[0][1] == 1
        and sp.Poly(factors[0][0], symbol).degree() == normalized.degree
    ):
        note = (
            "SymPy found no lower-degree factors over the rational numbers. "
            "The exact algebraic roots are still provided."
        )

    standard_form = recognition.standard_form
    steps = (
        f"Normalize the input to {standard_form}. Its degree is {normalized.degree}.",
        "Check reciprocity: the coefficient list is "
        f"[{', '.join(sp.sstr(value) for value in normalized.coefficients)}]; "
        "each coefficient matches its mirror.",
        f"Factor over rational coefficients: P({variable}) = {factorized_form}.",
        "Set each factor equal to zero. Factor powers give the root "
        "multiplicities shown below.",
        "Substitute every exact root into the original equation; the left and "
        "right sides agree for each root.",
    )

    return FactorizationSolution(
        standard_form=standard_form,
        factorized_form=factorized_form,
        variable=variable,
        degree=normalized.degree,
        coefficients=normalized.coefficients,
        steps=steps,
        note=note,
        real_roots=real_roots,
        complex_roots=complex_roots,
    )
