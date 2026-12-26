"""Streamlit entry point for the Reciprocal Equation Solver and Visualizer."""

import sympy as sp
import streamlit as st

from reciprocal_solver.equation_modelling import (
    EquationModellingInputError,
    build_reciprocal_model,
    solve_reciprocal_model,
)
from reciprocal_solver.equation_solver import (
    MAX_FACTORIZATION_DEGREE,
    FactorizationNotSupportedError,
    NonReciprocalEquationError,
    recognize_reciprocal_polynomial,
    solve_reciprocal_equation,
)
from reciprocal_solver.graphical_solver import (
    GraphicalMethodError,
    GraphIntervalError,
    create_graphical_solution,
)
from reciprocal_solver.math_operations import (
    PolynomialInputError,
    normalize_polynomial,
)
from reciprocal_solver.substitution_solver import (
    SubstitutionNotSuitableError,
    solve_by_substitution,
)
from reciprocal_solver.symmetrical_solver import (
    SymmetricalMethodNotApplicableError,
    solve_by_symmetry,
)


st.set_page_config(
    page_title="Reciprocal Equation Solver",
    page_icon="∿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f5f8fd 0%, #edf3fb 100%);
        color: #1d2b40;
    }
    .block-container {
        padding-top: 0.5rem;
        padding-bottom: 2.6rem;
    }
    .hero {
        padding: 2rem 2.25rem;
        border-radius: 20px;
        color: white;
        background: linear-gradient(118deg, #14345f 0%, #245a96 58%, #347ab5 100%);
        box-shadow: 0 14px 34px rgba(23, 59, 112, 0.16);
        margin-bottom: 1.35rem;
    }
    .hero .eyebrow {
        color: #c7dcf6;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        margin-bottom: 0.55rem;
        text-transform: uppercase;
    }
    .hero h1 {
        color: #fff;
        font-size: clamp(1.8rem, 3vw, 2.5rem);
        letter-spacing: -0.025em;
        margin: 0;
    }
    .hero p {
        color: #e1edfb;
        font-size: 1.05rem;
        margin: 0.55rem 0 0;
    }
    .info-card {
        background: white;
        border: 1px solid #dce6f2;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        height: 100%;
    }
    .info-card h3 { margin-top: 0; color: #173b70; }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: #dce6f2 !important;
        border-radius: 14px !important;
    }
    [data-testid="stTabs"] [role="tablist"] {
        align-items: stretch;
        border-bottom: 1px solid #d9e3f0;
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 0.45rem !important;
        height: auto !important;
        overflow: visible !important;
        padding: 0.3rem 0.15rem 0.65rem;
    }
    [data-testid="stTabs"] [role="tab"] {
        background: #fff !important;
        border: 1px solid #d9e3f0 !important;
        border-radius: 10px !important;
        color: #24466f !important;
        flex: 1 1 125px !important;
        height: auto !important;
        line-height: 1.2 !important;
        margin: 0 !important;
        max-width: 220px;
        min-height: 2.8rem !important;
        min-width: 108px !important;
        overflow-wrap: anywhere;
        padding: 0.65rem 0.8rem !important;
        text-align: center;
        white-space: normal !important;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background: #173b70 !important;
        border-color: #173b70 !important;
        color: #fff !important;
        font-weight: 700 !important;
    }
    [data-testid="stTabs"] [role="tab"]:hover:not([aria-selected="true"]) {
        background: #edf4fc !important;
        border-color: #9eb8d6 !important;
        color: #173b70 !important;
    }
    [data-testid="stTabs"] [role="tab"]:focus-visible {
        outline: 3px solid #78a9df !important;
        outline-offset: 2px;
    }
    [data-testid="stTabs"] [role="tabpanel"] {
        padding-top: 1rem;
    }
    [data-testid="stTabsScrollLeft"],
    [data-testid="stTabsScrollRight"] {
        display: none !important;
    }
    @media (max-width: 640px) {
        [data-testid="stTabs"] [role="tab"] {
            flex: 0 1 calc(50% - 0.45rem) !important;
            max-width: none;
            min-width: 0 !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_equation_latex(equation: str, variable: str) -> None:
    """Render a normalized polynomial equation using SymPy's LaTeX formatter."""
    polynomial = normalize_polynomial(equation, variable)
    st.latex(rf"{sp.latex(polynomial.expression)} = 0")


def render_roots(title, roots):
    st.markdown(f"#### {title}")
    if not roots:
        st.write("No roots in this category.")
        return

    for root in roots:
        st.latex(
            rf"{sp.latex(root.exact_value)}"
            rf"\quad\text{{(multiplicity {root.multiplicity})}}"
        )
        st.caption(
            f"Numerical approximation: {sp.sstr(root.approximation)} · "
            f"Verified by substitution ({root.verification})."
        )


def clear_equation_model():
    st.session_state.equation_model_result = None
    st.session_state.equation_model_error = None
    st.session_state.equation_model_solution = None
    st.session_state.equation_model_solve_error = None


with st.sidebar:
    st.title("∿ Reciprocal Solver")
    st.caption("Linear Algebra Essentials · Module 9")
    st.divider()
    st.markdown("### Project status")
    st.success("Recognition and equation-solving methods are ready.")
    st.markdown("### Available tools")
    st.markdown(
        "- Reciprocal recognition\n"
        "- Factorization and root analysis\n"
        "- Reciprocal substitution\n"
        "- Graphical method\n"
        "- Symmetrical method\n"
        "- Equation modelling"
    )

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">BTech Academic Demonstration · Linear Algebra Essentials · Module 9</div>
        <h1>Reciprocal Equation Solver</h1>
        <p>Recognize, solve, visualize, and model reciprocal polynomial equations.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "A guided study of coefficient symmetry, exact algebraic methods, "
    "verified roots, and polynomial graphs."
)

(
    overview_tab,
    recognition_tab,
    factorization_tab,
    substitution_tab,
    graphical_tab,
    symmetrical_tab,
    equation_modelling_tab,
) = st.tabs(
    [
        "Step 1 · Overview",
        "Step 2 · Recognition",
        "Step 3 · Factorization",
        "Step 4 · Substitution",
        "Step 5 · Graphical",
        "Step 6 · Symmetrical",
        "Step 7 · Modelling",
    ]
)

with overview_tab:
    overview_column, principle_column = st.columns([1.45, 1], gap="large")
    with overview_column:
        st.subheader("Academic overview")
        st.write(
            "A reciprocal polynomial has coefficients that are symmetric "
            "from highest power to constant term. This project guides students "
            "from recognition through exact solving, graph interpretation, "
            "and equation construction."
        )
        st.markdown("**Core coefficient property**")
        st.latex(
            r"P(x)=a_0x^n+a_1x^{n-1}+\cdots+a_n,"
            r"\qquad a_k=a_{n-k}"
        )
    with principle_column:
        with st.container(border=True):
            st.markdown("#### What the solver provides")
            st.markdown(
                "- Exact roots and decimal approximations\n"
                "- Separate real and non-real solutions\n"
                "- Root multiplicities and verification\n"
                "- A graph marked only with verified real roots"
            )

    st.markdown("### Sample equations")
    reciprocal_sample, nonreciprocal_sample = st.columns(2, gap="large")
    with reciprocal_sample:
        with st.container(border=True):
            st.markdown("**Reciprocal example**")
            st.latex(r"x^4+3x^3+5x^2+3x+1=0")
            st.caption("The coefficient list [1, 3, 5, 3, 1] reads the same in reverse.")
    with nonreciprocal_sample:
        with st.container(border=True):
            st.markdown("**Non-reciprocal example**")
            st.latex(r"x^3+2x^2+3x+4=0")
            st.caption("The leading and constant coefficients do not match.")

    st.divider()
    st.markdown("### Seven-step learning path")
    st.markdown(
        "1. Project structure and Streamlit interface  \n"
        "2. Recognize reciprocal coefficient symmetry  \n"
        "3. Factor and solve with exact roots  \n"
        r"4. Substitute with $y=x+\frac{1}{x}$ and back-substitute  " "\n"
        "5. Graph the polynomial and mark verified real roots  \n"
        "6. Show the symmetrical algebraic reduction  \n"
        "7. Construct reciprocal equations from independent coefficients"
    )
    st.info(
        "Choose a step tab to work through an example. Solving tools check "
        "reciprocity first and report exact roots, approximations, and "
        "verification separately."
    )

if "recognition_result" not in st.session_state:
    st.session_state.recognition_result = None
if "recognition_error" not in st.session_state:
    st.session_state.recognition_error = None

with recognition_tab:
    input_column, results_column = st.columns([1.1, 0.9], gap="large")

    with input_column:
        st.subheader("Polynomial workspace")
        with st.container(border=True):
            with st.form("recognition_form"):
                equation_text = st.text_area(
                    "Polynomial or equation",
                    value="x^4 + 3*x^3 + 5*x^2 + 3*x + 1",
                    height=105,
                    help=(
                        "Use ^ or ** for powers and * for multiplication. "
                        "For an equation, use one '=' sign."
                    ),
                )
                variable = st.selectbox("Variable", options=["x", "y", "z"])
                submitted = st.form_submit_button(
                    "Check reciprocal symmetry",
                    type="primary",
                    use_container_width=True,
                )

            st.caption(
                "Supported: numbers, the selected variable, parentheses, +, -, *, "
                "division by a non-zero constant, and non-negative integer powers."
            )
            st.caption(
                "Try: `x^4 + 3*x^3 + 5*x^2 + 3*x + 1` or "
                "`x^3 + 2*x^2 + 3*x + 4`."
            )

    if submitted:
        try:
            st.session_state.recognition_result = recognize_reciprocal_polynomial(
                equation_text, variable
            )
            st.session_state.recognition_error = None
        except PolynomialInputError as error:
            st.session_state.recognition_result = None
            st.session_state.recognition_error = str(error)

    with results_column:
        st.subheader("Recognition result")
        with st.container(border=True):
            if st.session_state.recognition_error:
                st.error(st.session_state.recognition_error)
            elif st.session_state.recognition_result is None:
                st.info("Enter a polynomial and select **Check reciprocal symmetry**.")
            else:
                result = st.session_state.recognition_result
                if result.is_reciprocal:
                    st.success("Reciprocal polynomial")
                    st.write(
                        "The coefficients are symmetric: reading them from the "
                        "beginning or the end gives the same sequence."
                    )
                else:
                    st.warning("Non-reciprocal polynomial")
                    index, left_coefficient, right_coefficient = result.first_mismatch
                    left_power = result.degree - index
                    right_power = index
                    st.write(
                        f"The coefficient of {result.variable}^{left_power} is "
                        f"**{sp.sstr(left_coefficient)}**, but the coefficient of "
                        f"{result.variable}^{right_power} is "
                        f"**{sp.sstr(right_coefficient)}**. These mirrored "
                        "coefficients must match."
                    )

                st.markdown("**Standard polynomial form**")
                render_equation_latex(result.standard_form, result.variable)
                st.caption(f"Copyable form: `{result.standard_form}`")
                coefficient_latex = r",\;".join(
                    sp.latex(coefficient) for coefficient in result.coefficients
                )
                st.markdown("**Coefficients (highest power to constant term)**")
                st.latex(r"\left[" + coefficient_latex + r"\right]")
                st.caption(f"Degree: {result.degree}")

    st.subheader("How recognition works")
    card_one, card_two, card_three = st.columns(3, gap="medium")
    with card_one:
        st.markdown(
            '<div class="info-card"><h3>1. Normalize</h3>'
            "<p>Collect the equation into a single polynomial equal to zero.</p></div>",
            unsafe_allow_html=True,
        )
    with card_two:
        st.markdown(
            '<div class="info-card"><h3>2. Read coefficients</h3>'
            "<p>List coefficients from the highest power down to the constant.</p></div>",
            unsafe_allow_html=True,
        )
    with card_three:
        st.markdown(
            '<div class="info-card"><h3>3. Compare pairs</h3>'
            "<p>Compare each coefficient with its mirror at the other end.</p></div>",
            unsafe_allow_html=True,
        )

if "factorization_result" not in st.session_state:
    st.session_state.factorization_result = None
if "factorization_error" not in st.session_state:
    st.session_state.factorization_error = None

with factorization_tab:
    solve_column, solution_column = st.columns([1.0, 1.0], gap="large")

    with solve_column:
        st.subheader("Factorization method")
        with st.container(border=True):
            with st.form("factorization_form"):
                solve_input = st.text_area(
                    "Reciprocal equation",
                    value="x^4 - 2*x^2 + 1",
                    height=105,
                    help=(
                        "Enter a polynomial as P(x), or an equation using one '=' sign. "
                        "The solver rearranges it to P(x) = 0."
                    ),
                )
                solve_variable = st.selectbox(
                    "Equation variable", options=["x", "y", "z"]
                )
                solve_submitted = st.form_submit_button(
                    "Factor and solve", type="primary", use_container_width=True
                )
        st.caption(
            f"Exact rational-coefficient polynomials through degree "
            f"{MAX_FACTORIZATION_DEGREE} are supported. Non-reciprocal inputs are rejected."
        )

    if solve_submitted:
        try:
            st.session_state.factorization_result = solve_reciprocal_equation(
                solve_input, solve_variable
            )
            st.session_state.factorization_error = None
        except (
            PolynomialInputError,
            NonReciprocalEquationError,
            FactorizationNotSupportedError,
        ) as error:
            st.session_state.factorization_result = None
            st.session_state.factorization_error = str(error)

    with solution_column:
        st.subheader("Factorization and roots")
        with st.container(border=True):
            if st.session_state.factorization_error:
                st.error(st.session_state.factorization_error)
            elif st.session_state.factorization_result is None:
                st.info("Enter a reciprocal equation and select **Factor and solve**.")
            else:
                solution = st.session_state.factorization_result
                st.markdown("**Standard form**")
                render_equation_latex(solution.standard_form, solution.variable)
                st.metric("Polynomial degree", solution.degree)

                st.markdown("**Factorization steps**")
                st.markdown(
                    "\n".join(
                        f"{index}. {step}"
                        for index, step in enumerate(solution.steps, start=1)
                    )
                )

                st.markdown("**Factorized form over the rational numbers**")
                polynomial = sp.Poly.from_list(
                    solution.coefficients, gens=sp.Symbol(solution.variable)
                )
                st.latex(
                    rf"P({solution.variable}) = "
                    rf"{sp.latex(sp.factor(polynomial.as_expr()))}"
                )
                st.caption(f"Factor form: `{solution.factorized_form}`")
                if solution.note:
                    st.info(solution.note)

                st.markdown("---")
                render_roots("Real roots", solution.real_roots)
                st.markdown("---")
                render_roots("Non-real complex roots", solution.complex_roots)

if "substitution_result" not in st.session_state:
    st.session_state.substitution_result = None
if "substitution_error" not in st.session_state:
    st.session_state.substitution_error = None

with substitution_tab:
    substitution_input_column, substitution_result_column = st.columns(
        [1.0, 1.0], gap="large"
    )

    with substitution_input_column:
        st.subheader("Substitution method")
        with st.container(border=True):
            with st.form("substitution_form"):
                substitution_input = st.text_area(
                    "Equation for substitution",
                    value="x^4 - 2*x^3 - x^2 - 2*x + 1",
                    height=105,
                    help=(
                        "Enter a polynomial or an equation using one '=' sign. "
                        "Use ^ or ** for powers."
                    ),
                )
                substitution_variable = st.selectbox(
                    "Substitution equation variable", options=["x", "y", "z"]
                )
                substitution_submitted = st.form_submit_button(
                    "Solve by substitution",
                    type="primary",
                    use_container_width=True,
                )
        st.caption(
            "Even degrees use y = x + 1/x. Odd degrees first require a "
            "(variable + 1) factor; the extracted root -1 is kept."
        )
        st.latex(r"y=x+\frac{1}{x},\qquad x^2-yx+1=0")
        st.caption(
            f"Exact rational-coefficient equations through degree "
            f"{MAX_FACTORIZATION_DEGREE} are supported. Constant and "
            "non-reciprocal equations need a different method."
        )

    if substitution_submitted:
        try:
            st.session_state.substitution_result = solve_by_substitution(
                substitution_input, substitution_variable
            )
            st.session_state.substitution_error = None
        except (
            PolynomialInputError,
            NonReciprocalEquationError,
            FactorizationNotSupportedError,
            SubstitutionNotSuitableError,
        ) as error:
            st.session_state.substitution_result = None
            st.session_state.substitution_error = str(error)

    with substitution_result_column:
        st.subheader("Substitution steps and roots")
        with st.container(border=True):
            if st.session_state.substitution_error:
                st.error(st.session_state.substitution_error)
            elif st.session_state.substitution_result is None:
                st.info(
                    "Enter a reciprocal equation and select **Solve by substitution**."
                )
            else:
                solution = st.session_state.substitution_result
                st.markdown("**Standard equation**")
                render_equation_latex(solution.standard_form, solution.variable)
                st.markdown("**Even-degree polynomial used for substitution**")
                render_equation_latex(
                    solution.reduced_even_form, solution.variable
                )
                st.metric("Original polynomial degree", solution.degree)

                st.markdown("**Mathematical steps**")
                st.markdown(
                    "\n".join(
                        f"{index}. {step}"
                        for index, step in enumerate(solution.steps, start=1)
                    )
                )

                if solution.y_equation is not None:
                    st.markdown(
                        f"**Equation in {solution.substitution_variable}**"
                    )
                    render_equation_latex(
                        solution.y_equation, solution.substitution_variable
                    )
                    st.markdown("**Factorized transformed equation**")
                    render_equation_latex(
                        solution.y_factorized_form,
                        solution.substitution_variable,
                    )
                    st.markdown("**Exact transformed-variable values**")
                    for y_value in solution.y_values:
                        st.latex(
                            rf"{sp.latex(y_value.exact_value)}"
                            rf"\quad\text{{(multiplicity "
                            rf"{y_value.multiplicity})}}"
                        )
                        st.caption(
                            "Numerical approximation: "
                            f"{sp.sstr(y_value.approximation)}"
                        )
                if solution.note:
                    st.info(solution.note)

                st.markdown("---")
                render_roots("Real roots", solution.real_roots)
                st.markdown("---")
                render_roots("Non-real complex roots", solution.complex_roots)

if "graphical_result" not in st.session_state:
    st.session_state.graphical_result = None
if "graphical_error" not in st.session_state:
    st.session_state.graphical_error = None

with graphical_tab:
    graph_input_column, graph_result_column = st.columns(
        [0.9, 1.1], gap="large"
    )

    with graph_input_column:
        st.subheader("Graphical method")
        with st.container(border=True):
            with st.form("graphical_form"):
                graph_input = st.text_area(
                    "Reciprocal polynomial or equation",
                    value="x^4 - 6*x^3 + 9*x^2 - 6*x + 1",
                    height=105,
                    help=(
                        "Enter a polynomial or an equation using one '=' sign. "
                        "Equations are rearranged to P(x) = 0 before plotting."
                    ),
                )
                graph_variable = st.selectbox(
                    "Graph variable", options=["x", "y", "z"]
                )
                interval_column_one, interval_column_two = st.columns(2)
                with interval_column_one:
                    graph_x_min = st.number_input(
                        "Minimum x",
                        value=-10.0,
                        step=1.0,
                        format="%.4f",
                    )
                with interval_column_two:
                    graph_x_max = st.number_input(
                        "Maximum x",
                        value=10.0,
                        step=1.0,
                        format="%.4f",
                    )
                graph_submitted = st.form_submit_button(
                    "Plot and analyze",
                    type="primary",
                    use_container_width=True,
                )

        st.caption(
            f"SymPy calculates and verifies roots before any real root is marked. "
            f"Exact root analysis supports reciprocal polynomials through degree "
            f"{MAX_FACTORIZATION_DEGREE}."
        )
        st.caption(
            "The curve is the normalized polynomial P(x) = left side − right side. "
            "Adjust the interval to explore roots beyond the default view."
        )

    if graph_submitted:
        try:
            st.session_state.graphical_result = create_graphical_solution(
                graph_input,
                graph_x_min,
                graph_x_max,
                graph_variable,
            )
            st.session_state.graphical_error = None
        except (
            PolynomialInputError,
            NonReciprocalEquationError,
            FactorizationNotSupportedError,
            GraphIntervalError,
            GraphicalMethodError,
        ) as error:
            st.session_state.graphical_result = None
            st.session_state.graphical_error = str(error)

    with graph_result_column:
        st.subheader("Polynomial graph and real solutions")
        with st.container(border=True):
            if st.session_state.graphical_error:
                st.error(st.session_state.graphical_error)
            elif st.session_state.graphical_result is None:
                st.info(
                    "Enter a reciprocal equation, choose a plotting interval, "
                    "and select **Plot and analyze**."
                )
            else:
                solution = st.session_state.graphical_result
                st.markdown("**Normalized equation**")
                render_equation_latex(solution.standard_form, solution.variable)
                st.pyplot(solution.figure, use_container_width=True)
                st.caption(
                    f"Graph of {solution.function_label} on "
                    f"[{solution.interval[0]:g}, {solution.interval[1]:g}]. "
                    "The polynomial curve is sampled numerically."
                )

                st.markdown("**SymPy-verified real roots**")
                if not solution.real_roots:
                    st.info(
                        "SymPy found no real roots, so there are no real "
                        "x-intercepts. Complex roots cannot appear as "
                        "x-intercepts on a real 2D graph."
                    )
                else:
                    in_interval = {
                        root.exact_value for root in solution.roots_in_interval
                    }
                    for root in solution.real_roots:
                        is_marked = root.exact_value in in_interval
                        marker_status = (
                            "marked in the selected interval"
                            if is_marked
                            else "outside the selected interval; not marked"
                        )
                        st.markdown(
                            f"**Verified exact root · multiplicity "
                            f"{root.multiplicity}**"
                        )
                        st.latex(
                            sp.latex(root.exact_value)
                        )
                        st.caption(
                            f"Approximate x-intercept: "
                            f"{sp.sstr(root.approximation)} · {marker_status}."
                        )
                    if solution.roots_outside_interval:
                        st.warning(
                            f"{len(solution.roots_outside_interval)} verified "
                            "real root(s) lie outside the selected interval."
                        )

                if solution.complex_roots:
                    st.info(
                        f"SymPy also found {len(solution.complex_roots)} "
                        "non-real root(s). Complex roots are not x-intercepts "
                        "on this real graph."
                    )
                st.caption(
                    "A curve crossing or touching the x-axis is not proof of an "
                    "exact root. Markers are placed only at roots calculated and "
                    "verified symbolically against the original equation."
                )

if "symmetrical_result" not in st.session_state:
    st.session_state.symmetrical_result = None
if "symmetrical_error" not in st.session_state:
    st.session_state.symmetrical_error = None

with symmetrical_tab:
    symmetry_input_column, symmetry_result_column = st.columns(
        [1.0, 1.0], gap="large"
    )

    with symmetry_input_column:
        st.subheader("Symmetrical method")
        with st.container(border=True):
            with st.form("symmetrical_form"):
                symmetry_input = st.text_area(
                    "Reciprocal polynomial or equation",
                    value="x^4 - 2*x^3 - x^2 - 2*x + 1",
                    height=105,
                    help=(
                        "Enter a polynomial or an equation using one '=' sign. "
                        "The equation is normalized before coefficient symmetry "
                        "is checked."
                    ),
                )
                symmetry_variable = st.selectbox(
                    "Symmetry equation variable", options=["x", "y", "z"]
                )
                symmetry_submitted = st.form_submit_button(
                    "Solve by symmetry",
                    type="primary",
                    use_container_width=True,
                )

        st.caption(
            "This method groups mirrored coefficient terms first. It then "
            "rewrites each reciprocal pair using y = x + 1/x and solves the "
            "reduced equation."
        )
        st.latex(r"y=x+\frac{1}{x},\qquad x^k+\frac{1}{x^k}=S_k(y)")
        st.caption(
            f"Exact rational-coefficient equations through degree "
            f"{MAX_FACTORIZATION_DEGREE} are supported. Odd-degree equations "
            "first require the factor (x + 1)."
        )

    if symmetry_submitted:
        try:
            st.session_state.symmetrical_result = solve_by_symmetry(
                symmetry_input, symmetry_variable
            )
            st.session_state.symmetrical_error = None
        except (
            PolynomialInputError,
            NonReciprocalEquationError,
            FactorizationNotSupportedError,
            SymmetricalMethodNotApplicableError,
        ) as error:
            st.session_state.symmetrical_result = None
            st.session_state.symmetrical_error = str(error)

    with symmetry_result_column:
        st.subheader("Symmetry derivation and roots")
        with st.container(border=True):
            if st.session_state.symmetrical_error:
                st.error(st.session_state.symmetrical_error)
            elif st.session_state.symmetrical_result is None:
                st.info(
                    "Enter a reciprocal equation and select **Solve by symmetry**."
                )
            else:
                solution = st.session_state.symmetrical_result
                st.markdown("**Normalized equation**")
                render_equation_latex(solution.standard_form, solution.variable)
                st.markdown(
                    "**Original polynomial grouped by mirrored coefficients**"
                )
                render_equation_latex(
                    solution.symmetric_decomposition, solution.variable
                )
                st.markdown("**Symmetrical algebraic steps**")
                st.markdown(
                    "\n".join(
                        f"{index}. {step}"
                        for index, step in enumerate(solution.steps, start=1)
                    )
                )
                st.markdown("**Even-degree reciprocal form used**")
                render_equation_latex(
                    solution.reduced_even_form, solution.variable
                )
                st.markdown("**Paired form after division by the middle power**")
                st.code(solution.paired_reduced_form, language="text")

                if solution.y_equation is not None:
                    transformed_variable = next(
                        candidate
                        for candidate in ("y", "u", "t", "z")
                        if candidate != solution.variable
                    )
                    st.markdown(
                        f"**Reduced equation in {transformed_variable}**"
                    )
                    render_equation_latex(
                        solution.y_equation, transformed_variable
                    )
                    st.markdown("**Factorized reduced equation**")
                    render_equation_latex(
                        solution.y_factorized_form, transformed_variable
                    )
                    st.markdown("**Exact y-values and decimal approximations**")
                    for y_value in solution.y_values:
                        st.latex(
                            rf"{sp.latex(y_value.exact_value)}"
                            rf"\quad\text{{(multiplicity "
                            rf"{y_value.multiplicity})}}"
                        )
                        st.caption(
                            f"Approximation: {sp.sstr(y_value.approximation)}"
                        )
                if solution.note:
                    st.info(solution.note)

                st.markdown("---")
                render_roots("Real roots", solution.real_roots)
                st.markdown("---")
                render_roots("Non-real complex roots", solution.complex_roots)

if "equation_model_result" not in st.session_state:
    st.session_state.equation_model_result = None
if "equation_model_error" not in st.session_state:
    st.session_state.equation_model_error = None
if "equation_model_solution" not in st.session_state:
    st.session_state.equation_model_solution = None
if "equation_model_solve_error" not in st.session_state:
    st.session_state.equation_model_solve_error = None

with equation_modelling_tab:
    modelling_input_column, modelling_result_column = st.columns(
        [0.9, 1.1], gap="large"
    )

    with modelling_input_column:
        st.subheader("Build a reciprocal polynomial")
        with st.container(border=True):
            model_degree = st.selectbox(
                "Polynomial degree",
                options=range(1, MAX_FACTORIZATION_DEGREE + 1),
                index=3,
                key="equation_model_degree",
                on_change=clear_equation_model,
            )
            model_variable = st.selectbox(
                "Polynomial variable",
                options=["x", "y", "z"],
                key="equation_model_variable",
                on_change=clear_equation_model,
            )
            independent_count = model_degree // 2 + 1
            with st.form("equation_modelling_form"):
                coefficient_inputs = []
                coefficient_columns = st.columns(2)
                for index in range(independent_count):
                    if model_degree % 2 == 0 and index == model_degree // 2:
                        coefficient_label = (
                            f"Middle coefficient a_{index} "
                            f"(coefficient of {model_variable}^{index})"
                        )
                    else:
                        high_power = model_degree - index
                        low_power = index
                        low_term = (
                            "constant term"
                            if low_power == 0
                            else f"{model_variable}^{low_power}"
                        )
                        coefficient_label = (
                            f"Independent coefficient a_{index} "
                            f"(shared by {model_variable}^{high_power} and "
                            f"{low_term})"
                        )
                    with coefficient_columns[index % 2]:
                        coefficient_inputs.append(
                            st.text_input(
                                coefficient_label,
                                value="1" if index == 0 else "0",
                                key=(
                                    f"equation_model_coefficient_"
                                    f"{model_degree}_{index}"
                                ),
                                help="Enter an integer, decimal, or rational such as 3/2.",
                            )
                        )
                model_submitted = st.form_submit_button(
                    "Generate reciprocal equation",
                    type="primary",
                    use_container_width=True,
                )

        st.caption(
            "Enter only the independent coefficients. Their mirrored values are "
            "filled in automatically. Interior coefficients may be zero; the "
            "leading coefficient must be nonzero to keep the selected degree."
        )
        st.caption(
            f"Degrees 1 through {MAX_FACTORIZATION_DEGREE} are supported, matching "
            "the exact root solver."
        )

    if model_submitted:
        try:
            st.session_state.equation_model_result = build_reciprocal_model(
                model_degree,
                coefficient_inputs,
                model_variable,
            )
            st.session_state.equation_model_error = None
            st.session_state.equation_model_solution = None
            st.session_state.equation_model_solve_error = None
        except EquationModellingInputError as error:
            st.session_state.equation_model_result = None
            st.session_state.equation_model_error = str(error)
            st.session_state.equation_model_solution = None
            st.session_state.equation_model_solve_error = None

    with modelling_result_column:
        st.subheader("Model and reciprocal verification")
        with st.container(border=True):
            if st.session_state.equation_model_error:
                st.error(st.session_state.equation_model_error)
            elif st.session_state.equation_model_result is None:
                st.info(
                    "Choose a degree, enter its independent coefficients, and "
                    "select **Generate reciprocal equation**."
                )
            else:
                model = st.session_state.equation_model_result
                st.markdown("**Generated polynomial equation**")
                render_equation_latex(model.standard_form, model.variable)
                st.caption(f"Copyable form: `{model.standard_form}`")
                st.markdown("**Modelling steps**")
                st.markdown(
                    "\n".join(
                        f"{index}. {step}"
                        for index, step in enumerate(model.steps, start=1)
                    )
                )
                st.markdown("**Reciprocal-property verification**")
                if model.is_reciprocal:
                    st.success(
                        "Verified: every coefficient equals its reverse-order partner."
                    )
                    st.code(
                        f"[{', '.join(sp.sstr(value) for value in model.coefficients)}]",
                        language="text",
                    )
                    for pair in model.verification_pairs:
                        st.write(pair)
                else:
                    st.error(
                        "The generated coefficient list is not reciprocal; "
                        "it cannot be solved by this model."
                    )

                st.markdown("**Solve the generated equation**")
                if st.button(
                    "Solve generated equation",
                    type="primary",
                    disabled=not model.is_reciprocal,
                    key="solve_equation_model",
                ):
                    try:
                        st.session_state.equation_model_solution = (
                            solve_reciprocal_model(model)
                        )
                        st.session_state.equation_model_solve_error = None
                    except (
                        EquationModellingInputError,
                        NonReciprocalEquationError,
                        FactorizationNotSupportedError,
                    ) as error:
                        st.session_state.equation_model_solution = None
                        st.session_state.equation_model_solve_error = str(error)

                if st.session_state.equation_model_solve_error:
                    st.error(st.session_state.equation_model_solve_error)
                elif st.session_state.equation_model_solution is not None:
                    solution = st.session_state.equation_model_solution
                    st.markdown("**Exact and approximate solutions**")
                    render_roots("Real roots", solution.real_roots)
                    render_roots("Non-real complex roots", solution.complex_roots)

st.divider()
st.caption(
    "Exact symbolic roots are shown separately from numerical approximations. "
    "Every solving method verifies roots by substituting them into the original equation."
)
