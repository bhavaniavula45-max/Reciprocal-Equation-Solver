"""Polynomial parsing and normalization helpers."""

import ast
import keyword
from dataclasses import dataclass

import sympy as sp


MAX_INPUT_LENGTH = 2_000
MAX_POLYNOMIAL_DEGREE = 500


class PolynomialInputError(ValueError):
    """Raised when input is not a supported single-variable polynomial."""


@dataclass(frozen=True)
class PolynomialForm:
    """A normalized polynomial and its coefficients in descending degree order."""

    expression: sp.Expr
    original_left: sp.Expr
    original_right: sp.Expr
    coefficients: tuple[sp.Expr, ...]
    degree: int


def _check_degree(polynomial: sp.Poly) -> sp.Poly:
    if not polynomial.is_zero and polynomial.degree() > MAX_POLYNOMIAL_DEGREE:
        raise PolynomialInputError(
            f"Polynomials are limited to degree {MAX_POLYNOMIAL_DEGREE} or less."
        )
    return polynomial


def _parse_polynomial_expression(source: str, symbol: sp.Symbol) -> sp.Poly:
    """Parse a small arithmetic grammar without evaluating arbitrary Python code."""
    try:
        syntax_tree = ast.parse(source.replace("^", "**"), mode="eval")
    except SyntaxError as error:
        raise PolynomialInputError(
            "Could not read that expression. Use standard polynomial notation, "
            "such as x^2 + 2*x + 1."
        ) from error

    def convert(node: ast.AST) -> sp.Poly:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.Poly(sp.Rational(str(node.value)), symbol, domain="QQ")

        if isinstance(node, ast.Name):
            if node.id != symbol.name:
                raise PolynomialInputError(
                    f"Use only the variable '{symbol.name}' in this polynomial."
                )
            return sp.Poly(symbol, symbol, domain="QQ")

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            polynomial = convert(node.operand)
            return polynomial if isinstance(node.op, ast.UAdd) else -polynomial

        if isinstance(node, ast.BinOp):
            left = convert(node.left)
            right = convert(node.right)

            if isinstance(node.op, ast.Add):
                return _check_degree(left + right)
            if isinstance(node.op, ast.Sub):
                return _check_degree(left - right)
            if isinstance(node.op, ast.Mult):
                if not left.is_zero and not right.is_zero:
                    if left.degree() + right.degree() > MAX_POLYNOMIAL_DEGREE:
                        raise PolynomialInputError(
                            f"Polynomials are limited to degree "
                            f"{MAX_POLYNOMIAL_DEGREE} or less."
                        )
                return _check_degree(left * right)
            if isinstance(node.op, ast.Div):
                if right.is_zero or right.degree() != 0:
                    raise PolynomialInputError(
                        "Division is supported only by a non-zero constant."
                    )
                return _check_degree(left.mul_ground(1 / right.nth(0)))
            if isinstance(node.op, ast.Pow):
                exponent_value = right.as_expr()
                if (
                    right.degree() != 0
                    or not exponent_value.is_Integer
                    or exponent_value < 0
                ):
                    raise PolynomialInputError(
                        "Powers must be non-negative whole numbers."
                    )
                exponent = int(exponent_value)
                if (
                    not left.is_zero
                    and exponent
                    and left.degree() * exponent > MAX_POLYNOMIAL_DEGREE
                ):
                    raise PolynomialInputError(
                        f"Polynomials are limited to degree "
                        f"{MAX_POLYNOMIAL_DEGREE} or less."
                    )
                return _check_degree(left**exponent)

        raise PolynomialInputError(
            "Unsupported expression. Use numbers, the selected variable, "
            "parentheses, +, -, *, / by a constant, and non-negative whole-number powers."
        )

    return convert(syntax_tree.body)


def normalize_polynomial(input_text: str, variable: str = "x") -> PolynomialForm:
    """Convert a polynomial or equation into a normalized polynomial form."""
    if not isinstance(input_text, str) or not input_text.strip():
        raise PolynomialInputError("Enter a polynomial or equation first.")
    if len(input_text) > MAX_INPUT_LENGTH:
        raise PolynomialInputError(
            f"Input is too long. Keep it under {MAX_INPUT_LENGTH} characters."
        )
    if (
        not isinstance(variable, str)
        or not variable.isidentifier()
        or keyword.iskeyword(variable)
    ):
        raise PolynomialInputError("Choose a valid variable name.")

    equation = input_text.strip()
    if equation.count("=") > 1 or "==" in equation:
        raise PolynomialInputError(
            "Enter a single equation using one '=' sign, or enter a polynomial."
        )

    symbol = sp.Symbol(variable)
    if "=" in equation:
        left_text, right_text = equation.split("=", maxsplit=1)
        if not left_text.strip() or not right_text.strip():
            raise PolynomialInputError(
                "Both sides of the equation must contain an expression."
            )
        left = _parse_polynomial_expression(left_text.strip(), symbol)
        right = _parse_polynomial_expression(right_text.strip(), symbol)
        polynomial = _check_degree(left - right)
        original_left = left.as_expr()
        original_right = right.as_expr()
    else:
        polynomial = _parse_polynomial_expression(equation, symbol)
        original_left = polynomial.as_expr()
        original_right = sp.Integer(0)

    if polynomial.is_zero:
        raise PolynomialInputError(
            "The equation simplifies to 0 = 0, so it has no unique polynomial "
            "degree to check."
        )

    return PolynomialForm(
        expression=polynomial.as_expr(),
        original_left=original_left,
        original_right=original_right,
        coefficients=tuple(polynomial.all_coeffs()),
        degree=int(polynomial.degree()),
    )


def simplify_expression(expression: str) -> str:
    """Simplify an expression.

    This general-purpose operation is reserved for a later milestone.
    """
    raise NotImplementedError("General expression simplification has not been added yet.")
