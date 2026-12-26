# Reciprocal Equation Solver and Visualizer

A beginner-friendly Streamlit project for **Module 9: Reciprocal Equations**
from *Linear Algebra Essentials*. It recognizes reciprocal polynomials,
demonstrates four solving/analysis approaches, and constructs reciprocal
equations from student-entered coefficients.

## Module 9 topics and project steps

1. **Project overview** — introduces reciprocal polynomials and the app.
2. **Reciprocal equation recognition** — normalize an equation and compare
   coefficients from highest degree to constant term with their reverse-order
   partners.
3. **Factorization method** — factor over the rationals and report exact roots,
   decimal approximations, root types, multiplicities, and verification.
4. **Substitution method** — reduce an even-degree reciprocal polynomial with
   `y = x + 1/x`; for odd degree, first extract the factor `x + 1`.
5. **Graphical method** — graph the normalized polynomial and mark only
   symbolically calculated, verified real roots in the selected interval.
6. **Symmetrical method** — show coefficient pairing and the algebraic
   reduction to a symmetric equation.
7. **Equation modelling** — create a reciprocal polynomial by mirroring
   independent coefficients, verify it, and solve it.

The app checks coefficient symmetry before applying a reciprocal solving
method. Exact symbolic roots are distinguished from numerical approximations.
Repeated roots retain their multiplicities, and calculated roots are checked
against the original equation. Complex roots are reported separately and are
not shown as real-graph x-intercepts.

## Technologies

- Python
- Streamlit
- SymPy
- NumPy
- Matplotlib

## Project structure

```text
Reciprocal_Equation_Solver/
├── main.py
├── requirements.txt
├── README.md
├── reciprocal_solver/
│   ├── __init__.py
│   ├── equation_modelling.py
│   ├── equation_solver.py
│   ├── graphical_solver.py
│   ├── math_operations.py
│   ├── substitution_solver.py
│   └── symmetrical_solver.py
└── tests/
    ├── test_equation_modelling.py
    ├── test_graphical_method.py
    ├── test_reciprocal_factorization.py
    ├── test_reciprocal_recognition.py
    ├── test_substitution_method.py
    └── test_symmetrical_method.py
```

`main.py` defines the seven Streamlit tabs and connects them to the modular
solvers. The tab navigation wraps into additional rows on narrow screens so
all seven steps remain visible; important equations and root values use
mathematical LaTeX rendering. `math_operations.py` safely parses and
normalizes polynomial input.
`equation_solver.py` handles reciprocal recognition, exact factorization, root
classification, multiplicities, and verification. The remaining solver
modules implement the graphical, substitution, symmetrical, and modelling
methods. Each feature has focused tests under `tests/`.

## Input and mathematical conventions

Enter either a polynomial `P(x)` or an equation such as `left = right`. An
equation is normalized by subtracting its right-hand side from its left-hand
side to form `P(x) = 0`. The input parser accepts rational numeric constants,
one selected variable, parentheses, `+`, `-`, `*`, division by a non-zero
constant, and non-negative whole-number powers. Use `^` or `**` for powers and
write multiplication explicitly, for example `3*x`. Unsupported syntax,
invalid equations, and unsupported method inputs receive clear error messages.

Reciprocity means the polynomial coefficients are symmetric in descending
degree order. For example, `[1, 3, 5, 3, 1]` is symmetric, while
`[1, 2, 3, 4]` is not.

## How the seven steps work

### Step 1 — Project overview

Use the overview tab to see the purpose and order of the project steps.

### Step 2 — Recognition

The app displays the normalized polynomial, its coefficients, and whether
mirrored coefficients match.

### Step 3 — Factorization

The solver rejects non-reciprocal inputs, factors supported polynomials over
the rational numbers, and finds exact roots. When radicals are impractical,
SymPy may display exact algebraic roots as `CRootOf` values. Roots are grouped
by multiplicity and split into real and non-real categories.

### Step 4 — Substitution

For even degree `2m`, divide by `x^m`, pair opposite powers, and use
`y = x + 1/x`. The identities `S_0 = 2`, `S_1 = y`, and
`S_k = y*S_(k-1) - S_(k-2)` convert each pair into a polynomial in `y`.
Back-substitution solves `x^2 - y*x + 1 = 0`. For odd-degree reciprocal
polynomials, the solver first extracts `x + 1` and retains `x = -1` as a root.
If the back-substitution quadratic has a repeated root, the multiplicity is
preserved.

### Step 5 — Graphical method

The graph plots the original normalized polynomial on an adjustable interval.
SymPy, not visual inspection, determines and verifies real roots. Verified
roots inside the interval are marked; roots outside it are listed but not
marked. The app explains that a graph touch or crossing alone does not prove an
exact root, and complex roots cannot appear as real x-intercepts.

### Step 6 — Symmetrical method

This method displays the mirrored coefficient grouping before reducing
opposite-power pairs using the same recurrence as the substitution method.
For odd degree, it explains why `P(-1) = 0`, extracts `x + 1`, and then reduces
the even-degree quotient. The algebraic derivation is shown separately from
the final verified roots.

### Step 7 — Equation modelling

Choose a degree from 1 through 12 and enter the independent coefficients from
the leading term toward the middle. The app fills mirrored positions, shows
the resulting polynomial, and verifies its coefficient symmetry. The generated
polynomial can then be solved by the existing exact solver. Coefficients may
be integers, decimals, or rational strings such as `3/2`; interior zero
coefficients are valid. The leading coefficient must be nonzero to retain the
selected degree.

## Example equations

| Step | Example | Expected behavior |
| --- | --- | --- |
| 2 · Recognition | `x^4 + 3*x^3 + 5*x^2 + 3*x + 1` | Reciprocal; coefficients `[1, 3, 5, 3, 1]` |
| 2 · Recognition | `x^3 + 2*x^2 + 3*x + 4` | Non-reciprocal |
| 3 · Factorization | `x^4 - 6*x^3 + 11*x^2 - 6*x + 1` | `(x^2 - 3*x + 1)^2`; two real roots, each with multiplicity 2 |
| 4 · Substitution | `x^2 - 3*x + 1 = 0` | Reduced equation `y - 3 = 0`; two exact real roots |
| 5 · Graphical | `x^4 - 8*x^3 + 17*x^2 - 8*x + 1` | Four verified real roots marked when in the interval |
| 6 · Symmetrical | `x^4 - 2*x^3 - x^2 - 2*x + 1` | Shows mirrored pairs and reduces to `y^2 - 2*y - 3 = 0` |
| 7 · Modelling | Degree 4; independent coefficients `1, 3, 5` | Generates `x^4 + 3*x^3 + 5*x^2 + 3*x + 1 = 0` |

## Install and run in Windows PowerShell

Open the project folder in VS Code, then open **Terminal → New Terminal**.
Python 3.11 or newer and the Python launcher (`py`) must be installed and
available.
Create the virtual environment if it does not already exist, activate it, and
install the project requirements:

```powershell
if (-not (Test-Path .venv)) { py -3 -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks script activation, allow it for the current terminal
process and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternatively, use the virtual-environment Python directly without activating:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py
```

In VS Code, select `.venv` as the project interpreter using
**Python: Select Interpreter** from the Command Palette (`Ctrl+Shift+P`).
Stop the running app with `Ctrl+C`.

## Run the tests

From the project root, run the complete unit-test and regression suite using
the project environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The tests cover equation normalization and reciprocal recognition, exact
factorization, substitution and symmetry reductions, graph generation and
root marking, equation construction, invalid inputs, multiplicities, and
root verification. Exact roots are substituted into the original equation
sides; algebraic roots are also verified using their defining minimal
polynomials when direct simplification is not sufficient. The final
integration audit ran the complete suite and browser checks for the seven
tabs, representative solving examples, and validation cases.
