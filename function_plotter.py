#!/usr/bin/env python3
"""Plot polynomials, rational, or trigonometric functions on shared axes.

Examples:
    python3 function_plotter.py "y=2x+1"
    python3 function_plotter.py "y=x^2-3x+2" --xmin -5 --xmax 5
    python3 function_plotter.py "f(x)=-x^2+2x+1" --save parabola.png --no-show
    python3 function_plotter.py "y=x^3-3x+1" --save cubic.png --no-show
    python3 function_plotter.py "y=1/x" --save reciprocal.png --no-show
    python3 function_plotter.py "y=sin(x)" --save sine.png --no-show
    python3 function_plotter.py "y=tan(x)" "y=ctan(x)" --save tangent.png --no-show
    python3 function_plotter.py "y=x^2-3x+2" "y=2x-1" --save compare.png --no-show
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


X = sp.Symbol("x", real=True)
INTERACTIVE_DPI = 100
EXPORT_DPI = 300
MAX_FUNCTIONS = 2
FUNCTION_COLORS = ("#1667d9", "#d1495b")
FUNCTION_COLOR_NAMES = ("蓝色", "红色")
PARSE_TRANSFORMS = standard_transformations + (
    convert_xor,
    implicit_multiplication_application,
)


class ExpressionError(ValueError):
    """Raised when the input cannot be interpreted as a supported function."""


@dataclass(frozen=True)
class FunctionInfo:
    expression: sp.Expr
    kind: str
    degree: int | None
    d: sp.Expr | None
    a: sp.Expr | None
    b: sp.Expr | None
    c: sp.Expr | None
    roots: tuple[sp.Expr, ...]
    vertex: tuple[sp.Expr, sp.Expr] | None
    singularities: tuple[sp.Expr, ...]
    y_intercept: sp.Expr | None
    trig_family: str | None = None


def normalize_input(text: str) -> tuple[str, str | None]:
    """Normalize common Chinese/full-width mathematical symbols."""
    replacements = str.maketrans(
        {
            "＝": "=",
            "＋": "+",
            "－": "-",
            "−": "-",
            "＊": "*",
            "×": "*",
            "／": "/",
            "÷": "/",
            "（": "(",
            "）": ")",
            "，": ",",
            "²": "^2",
            "³": "^3",
            "Ｘ": "x",
            "Ｙ": "y",
            "Ｆ": "f",
        }
    )
    text = text.strip().translate(replacements)

    lhs = None
    rhs = text
    if "=" in text:
        lhs, rhs = text.split("=", 1)
        lhs = re.sub(r"\s+", "", lhs).lower()
        if lhs not in {"y", "f(x)"}:
            raise ExpressionError(
                "等号左边只能写 y 或 f(x)，例如 y=2x+1 或 f(x)=x^2-1。"
            )

    rhs = re.sub(r"\s+", "", rhs).replace("X", "x").lower()
    rhs = re.sub(r"(?:ctan|cotan|ctg)(?=\()", "cot", rhs)
    if not rhs:
        raise ExpressionError("等号右边没有表达式。")
    return rhs, lhs


def _real_solutions(expression: sp.Expr) -> tuple[sp.Expr, ...]:
    """Find the real zeros of a small polynomial expression."""
    try:
        solutions = sp.real_roots(expression)
        if solutions:
            return tuple(dict.fromkeys(solutions))
    except (NotImplementedError, ValueError, sp.PolynomialError):
        pass

    try:
        numeric_roots = sp.nroots(expression, n=30, maxsteps=200)
    except (NotImplementedError, ValueError, sp.PolynomialError):
        return ()
    real_roots = [
        sp.Float(sp.re(root))
        for root in numeric_roots
        if abs(float(sp.im(root))) < 1e-20
    ]
    return tuple(dict.fromkeys(real_roots))


def _has_real_coefficients(polynomial: sp.Poly) -> bool:
    return all(coefficient.is_real is True for coefficient in polynomial.all_coeffs())


def _trig_family(expression: sp.Expr) -> str | None:
    """Return the plain trigonometric function name when it has no transform."""
    for name, function in (
        ("sin", sp.sin),
        ("cos", sp.cos),
        ("tan", sp.tan),
        ("cot", sp.cot),
    ):
        if expression == function(X):
            return name
    return None


def _periodic_points(
    offset: float,
    period: float,
    xmin: float,
    xmax: float,
) -> list[float]:
    """List points offset + k * period strictly inside the visible range."""
    first = math.ceil((xmin - offset) / period)
    last = math.floor((xmax - offset) / period)
    points: list[float] = []
    for k in range(first, last + 1):
        value = offset + k * period
        if xmin < value < xmax:
            points.append(value)
    return points


def parse_function(text: str) -> FunctionInfo:
    """Parse and validate a polynomial, rational, or trigonometric expression."""
    rhs, _ = normalize_input(text)
    rhs_without_trig_calls = re.sub(r"(?:sin|cos|tan|cot)(?=\()", "", rhs)
    if not re.fullmatch(r"[0-9x+\-*/^().]+", rhs_without_trig_calls):
        raise ExpressionError(
            "只支持数字、x、sin/cos/tan/cot（ctan）、括号和 + - * / ^，"
            "例如 y=sin(x) 或 y=x^2-3x+2。"
        )

    try:
        expression = parse_expr(
            rhs,
            local_dict={
                "x": X,
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "cot": sp.cot,
            },
            transformations=PARSE_TRANSFORMS,
            evaluate=True,
        )
        expression = sp.simplify(expression)
    except Exception as exc:
        raise ExpressionError(f"表达式格式不正确：{exc}") from exc

    if expression.free_symbols - {X}:
        raise ExpressionError("表达式里只能使用变量 x。")
    if expression.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise ExpressionError("表达式中存在无定义的结果，请检查分母是否为零。")

    if expression.has(sp.sin, sp.cos, sp.tan, sp.cot):
        y_intercept = None
        value = sp.simplify(expression.subs(X, 0))
        if (
            not value.has(sp.zoo, sp.nan, sp.oo, -sp.oo)
            and value.is_finite is not False
        ):
            y_intercept = value

        return FunctionInfo(
            expression=expression,
            kind="三角函数",
            degree=None,
            d=None,
            a=None,
            b=None,
            c=None,
            roots=(),
            vertex=None,
            singularities=(),
            y_intercept=y_intercept,
            trig_family=_trig_family(expression),
        )

    if expression.is_polynomial(X):
        polynomial = sp.Poly(expression, X)
        degree = polynomial.degree()
        if degree not in (1, 2, 3):
            raise ExpressionError(
                "整式函数最高支持三次，例如 y=x³-3x+1；"
                "分式函数可以写成 y=1/x 或 y=(x+1)/(x-2)。"
            )
        if not _has_real_coefficients(polynomial):
            raise ExpressionError("函数系数必须是实数。")

        d = polynomial.coeff_monomial(X**3)
        a = polynomial.coeff_monomial(X**2)
        b = polynomial.coeff_monomial(X)
        c = polynomial.coeff_monomial(1)
        real_roots = _real_solutions(expression)

        vertex = None
        if degree == 2:
            vertex_x = -b / (2 * a)
            vertex = (
                sp.simplify(vertex_x),
                sp.simplify(expression.subs(X, vertex_x)),
            )

        return FunctionInfo(
            expression=expression,
            kind={1: "一次函数", 2: "二次函数", 3: "三次函数"}[degree],
            degree=degree,
            d=d,
            a=a,
            b=b,
            c=c,
            roots=real_roots,
            vertex=vertex,
            singularities=(),
            y_intercept=c,
        )

    if not expression.is_rational_function(X):
        raise ExpressionError(
            "只支持数字、x、三角函数、括号和 + - * / ^ 组成的函数。"
        )

    numerator, denominator = sp.fraction(sp.cancel(expression))
    try:
        numerator_poly = sp.Poly(numerator, X)
        denominator_poly = sp.Poly(denominator, X)
    except sp.PolynomialError as exc:
        raise ExpressionError("分式中的分子和分母必须是关于 x 的多项式。") from exc

    if numerator_poly.degree() > 3 or denominator_poly.degree() > 3:
        raise ExpressionError("分式的分子和分母最高只能是三次多项式。")
    if not _has_real_coefficients(numerator_poly) or not _has_real_coefficients(
        denominator_poly
    ):
        raise ExpressionError("函数系数必须是实数。")

    roots = tuple(
        root
        for root in _real_solutions(numerator)
        if sp.simplify(denominator.subs(X, root)) != 0
    )
    singularities = _real_solutions(denominator)

    y_intercept = None
    if sp.simplify(denominator.subs(X, 0)) != 0:
        value = sp.simplify(expression.subs(X, 0))
        if value.is_finite is not False:
            y_intercept = value

    return FunctionInfo(
        expression=expression,
        kind="分式函数",
        degree=None,
        d=None,
        a=None,
        b=None,
        c=None,
        roots=roots,
        vertex=None,
        singularities=singularities,
        y_intercept=y_intercept,
    )


def parse_functions(expressions: Sequence[str]) -> tuple[FunctionInfo, ...]:
    """Parse one or two non-empty function expressions for a shared plot."""
    cleaned = [
        expression.strip()
        for expression in expressions
        if expression.strip()
    ]
    if not cleaned:
        raise ExpressionError("请至少输入一个函数。")
    if len(cleaned) > MAX_FUNCTIONS:
        raise ExpressionError(f"同一个图上最多可以绘制 {MAX_FUNCTIONS} 个函数。")
    return tuple(parse_function(expression) for expression in cleaned)


def _number(value: sp.Expr, digits: int = 6) -> str:
    """Format a symbolic or numeric value compactly."""
    approximated = sp.N(value, digits + 3)
    try:
        result = f"{float(approximated):.{digits}g}"
        return "0" if result == "-0" else result
    except (TypeError, ValueError):
        return str(approximated)


def _format_term(coefficient: sp.Expr, variable: str, first: bool) -> str:
    """Format one polynomial term using ordinary mathematical notation."""
    if coefficient == 0:
        return ""

    sign = "-" if coefficient < 0 else ("" if first else "+")
    magnitude = abs(coefficient)
    coefficient_text = "" if magnitude == 1 and variable else _number(magnitude)
    return f"{sign}{coefficient_text}{variable}"


def _format_polynomial(info: FunctionInfo) -> str:
    """Format a polynomial without SymPy's Python-style multiplication signs."""
    if (
        info.d is None
        or info.a is None
        or info.b is None
        or info.c is None
    ):
        return sp.sstr(info.expression)

    terms: list[str] = []
    coefficients: list[tuple[sp.Expr, str]] = []
    if info.degree == 3:
        coefficients.append((info.d, "x³"))
    if info.degree in (2, 3):
        coefficients.append((info.a, "x²"))
    coefficients.extend(((info.b, "x"), (info.c, "")))

    coefficients = [
        (coefficient, variable)
        for coefficient, variable in coefficients
        if coefficient != 0
    ]
    for index, (coefficient, variable) in enumerate(coefficients):
        terms.append(
            _format_term(coefficient, variable, first=index == 0)
        )
    terms = [term for term in terms if term]
    if not terms:
        return "0"

    result = terms[0]
    for term in terms[1:]:
        result += f" {term[0]} {term[1:]}"
    return result


def suggested_x_range(info: FunctionInfo) -> tuple[float, float]:
    """Choose a useful default view around the function's key features."""
    if info.kind == "三角函数":
        half_width = 2 * math.pi
        return -half_width, half_width

    if info.kind == "分式函数":
        if not info.singularities and not info.roots:
            return -10.0, 10.0
        points = [
            0.0,
            *(float(value) for value in info.roots),
            *(float(value) for value in info.singularities),
        ]
        center = (min(points) + max(points)) / 2
        half_width = max(10.0, (max(points) - min(points)) / 2 + 2)
        return center - half_width, center + half_width

    if info.degree == 3:
        if not info.roots:
            return -5.0, 5.0
        root_values = [float(root) for root in info.roots]
        center = (min(root_values) + max(root_values)) / 2
        half_width = max(4.0, (max(root_values) - min(root_values)) / 2 + 2)
        if len(root_values) == 1:
            half_width = max(5.0, half_width)
        return center - half_width, center + half_width

    if info.degree == 1 or info.vertex is None:
        return -10.0, 10.0

    vertex_x = float(info.vertex[0])
    feature_xs = [vertex_x, *(float(root) for root in info.roots)]
    half_width = max(5.0, max(abs(value - vertex_x) for value in feature_xs) + 1.5)
    return vertex_x - half_width, vertex_x + half_width


def suggested_range_for_functions(
    infos: Sequence[FunctionInfo],
) -> tuple[float, float]:
    """Choose one x range that contains useful parts of every function."""
    if not infos:
        raise ValueError("至少需要一个函数才能选择显示范围。")
    if len(infos) == 1:
        return suggested_x_range(infos[0])
    if all(info.kind == "三角函数" for info in infos):
        half_width = 2 * math.pi
        return -half_width, half_width

    feature_xs: list[float] = []
    for info in infos:
        if info.kind == "三角函数":
            feature_xs.extend((-2 * math.pi, 2 * math.pi))
        feature_xs.extend(float(root) for root in info.roots)
        feature_xs.extend(float(value) for value in info.singularities)
        if info.vertex is not None:
            feature_xs.append(float(info.vertex[0]))
        if info.y_intercept is not None:
            feature_xs.append(0.0)

    if not feature_xs:
        return -10.0, 10.0
    center = (min(feature_xs) + max(feature_xs)) / 2
    half_width = max(5.0, (max(feature_xs) - min(feature_xs)) / 2 + 2)
    return center - half_width, center + half_width


def describe(info: FunctionInfo) -> str:
    """Return a concise description of the parsed function."""
    lines = [
        f"解析结果：y = {sp.sstr(info.expression)}",
        f"类型：{info.kind}",
    ]
    if info.degree in (1, 2, 3):
        lines.append(f"标准形式：y = {_format_polynomial(info)}")

    if info.y_intercept is not None:
        lines.append(f"与 y 轴交点：(0, {_number(info.y_intercept)})")
    else:
        lines.append("与 y 轴交点：无（x=0 不在定义域内）")

    if info.kind == "三角函数":
        trig_details = {
            "sin": ("2π", "与 x 轴交点：x = kπ（k 为整数）", None),
            "cos": ("2π", "与 x 轴交点：x = π/2 + kπ（k 为整数）", None),
            "tan": (
                "π",
                "与 x 轴交点：x = kπ（k 为整数）",
                "竖直渐近线：x = π/2 + kπ（k 为整数）",
            ),
            "cot": (
                "π",
                "与 x 轴交点：x = π/2 + kπ（k 为整数）",
                "竖直渐近线：x = kπ（k 为整数）",
            ),
        }.get(info.trig_family)
        if trig_details is not None:
            period, root_text, asymptote_text = trig_details
            lines.append(f"周期：{period}")
            lines.append(root_text)
            if asymptote_text is not None:
                lines.append(asymptote_text)
    elif info.roots:
        root_text = "，".join(
            f"({_number(root)}, 0)" for root in info.roots
        )
        lines.append(f"与 x 轴交点：{root_text}")
    else:
        lines.append("与 x 轴交点：无")

    if info.vertex is not None:
        vertex_x, vertex_y = info.vertex
        lines.append(f"顶点：({_number(vertex_x)}, {_number(vertex_y)})")
        lines.append(f"对称轴：x = {_number(vertex_x)}")
        lines.append(
            "开口方向：向上" if info.a is not None and info.a > 0 else "开口方向：向下"
        )

    if info.singularities:
        singular_text = "，".join(_number(value) for value in info.singularities)
        lines.append(f"无定义点 / 竖直渐近线：x = {singular_text}")

    return "\n".join(lines)


def describe_functions(infos: Sequence[FunctionInfo]) -> str:
    """Describe one or more functions on a shared plot."""
    if len(infos) == 1:
        return describe(infos[0])
    return "\n\n".join(
        f"函数 {index}（{FUNCTION_COLOR_NAMES[index - 1]}）：\n{describe(info)}"
        for index, info in enumerate(infos, start=1)
    )


def _singularities_in_range(
    info: FunctionInfo,
    xmin: float,
    xmax: float,
) -> list[float]:
    if info.trig_family == "tan":
        return _periodic_points(math.pi / 2, math.pi, xmin, xmax)
    if info.trig_family == "cot":
        return _periodic_points(0.0, math.pi, xmin, xmax)
    return sorted(
        float(value)
        for value in info.singularities
        if xmin < float(value) < xmax
    )


def draw_functions(
    ax,
    infos: Sequence[FunctionInfo],
    xmin: float = -10,
    xmax: float = 10,
    *,
    samples: int = 1000,
):
    """Draw functions with one equal display length per x- and y-unit."""
    if xmin >= xmax:
        raise ValueError("--xmin 必须小于 --xmax。")
    if samples < 50:
        raise ValueError("--samples 至少应为 50。")
    if not infos:
        raise ValueError("至少需要一个函数才能绘制图像。")
    if len(infos) > MAX_FUNCTIONS:
        raise ValueError(f"同一个图上最多可以绘制 {MAX_FUNCTIONS} 个函数。")

    import numpy as np
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    ax.clear()
    all_visible_ys: list[float] = []
    visible_y_intercepts: list[float] = []
    asymptote_labelled = False
    vertex_labelled = False

    for function_index, info in enumerate(infos):
        color = FUNCTION_COLORS[function_index]
        func = sp.lambdify(X, info.expression, modules=["numpy"])
        singularities = _singularities_in_range(info, xmin, xmax)
        boundaries = [xmin, *singularities, xmax]
        labelled = False

        # Sample each continuous interval separately so that a vertical
        # asymptote is not connected by an incorrect straight line.
        for left, right in zip(boundaries, boundaries[1:]):
            width = right - left
            if width <= 1e-12:
                continue
            edge_padding = width * 1e-5
            segment_left = left if left == xmin else left + edge_padding
            segment_right = right if right == xmax else right - edge_padding
            segment_samples = max(50, int(samples * width / (xmax - xmin)))
            xs = np.linspace(segment_left, segment_right, segment_samples)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                ys = np.asarray(func(xs), dtype=float)
            if ys.ndim == 0:
                ys = np.full_like(xs, float(ys), dtype=float)

            finite = np.isfinite(ys)
            if finite.any():
                equation_label = (
                    rf"$f_{function_index + 1}: y = {sp.latex(info.expression)}$"
                    if len(infos) > 1
                    else rf"$y = {sp.latex(info.expression)}$"
                )
                segments: list[tuple[np.ndarray, np.ndarray]] = []
                if info.kind == "三角函数":
                    typical = float(np.percentile(np.abs(ys[finite]), 85))
                    jump_limit = max(25.0, typical * 20.0)
                    segment_start = 0
                    for sample_index in range(1, len(xs)):
                        disconnected = (
                            not finite[sample_index]
                            or not finite[sample_index - 1]
                            or (
                                ys[sample_index] * ys[sample_index - 1] < 0
                                and abs(ys[sample_index] - ys[sample_index - 1])
                                > jump_limit
                            )
                        )
                        if disconnected:
                            segment_mask = finite[segment_start:sample_index]
                            if segment_mask.any():
                                segments.append(
                                    (
                                        xs[segment_start:sample_index][segment_mask],
                                        ys[segment_start:sample_index][segment_mask],
                                    )
                                )
                            segment_start = sample_index
                    segment_mask = finite[segment_start:]
                    if segment_mask.any():
                        segments.append(
                            (
                                xs[segment_start:][segment_mask],
                                ys[segment_start:][segment_mask],
                            )
                        )
                else:
                    segments.append((xs[finite], ys[finite]))

                for segment_xs, segment_ys in segments:
                    ax.plot(
                        segment_xs,
                        segment_ys,
                        color=color,
                        linewidth=2.5,
                        label=None if labelled else equation_label,
                    )
                    labelled = True
                    all_visible_ys.extend(segment_ys.tolist())

        for singularity in singularities:
            ax.axvline(
                singularity,
                color=color,
                linestyle="--",
                linewidth=1.3,
                alpha=0.65,
                label=None if asymptote_labelled else "vertical asymptote",
            )
            asymptote_labelled = True

        if info.vertex is not None:
            vertex_x = float(info.vertex[0])
            vertex_y = float(info.vertex[1])
            if xmin <= vertex_x <= xmax:
                ax.axvline(
                    vertex_x,
                    color=color,
                    linestyle=":",
                    linewidth=1.5,
                    label=None if vertex_labelled else "axis of symmetry / vertex",
                )
                ax.scatter(
                    [vertex_x],
                    [vertex_y],
                    color=color,
                    edgecolors="white",
                    linewidths=1.2,
                    zorder=5,
                )
                vertex_labelled = True

        if info.trig_family in {"sin", "tan"}:
            visible_roots = _periodic_points(0.0, math.pi, xmin, xmax)
        elif info.trig_family in {"cos", "cot"}:
            visible_roots = _periodic_points(math.pi / 2, math.pi, xmin, xmax)
        else:
            visible_roots = [
                float(root) for root in info.roots if xmin <= float(root) <= xmax
            ]
        y_intercept_visible = (
            info.y_intercept is not None and xmin <= 0 <= xmax
        )
        if y_intercept_visible:
            visible_y_intercepts.append(float(info.y_intercept))
        origin_is_root = (
            y_intercept_visible
            and abs(float(info.y_intercept)) < 1e-12
            and any(abs(root) < 1e-12 for root in visible_roots)
        )

        if visible_roots:
            ax.scatter(
                visible_roots,
                [0] * len(visible_roots),
                color=color,
                edgecolors="white",
                linewidths=1.6,
                s=65,
                zorder=9,
                clip_on=False,
            )

        if y_intercept_visible and not origin_is_root:
            y_intercept = float(info.y_intercept)
            ax.scatter(
                [0],
                [y_intercept],
                color=color,
                edgecolors="white",
                linewidths=1.6,
                s=65,
                zorder=9,
                clip_on=False,
            )

    # Put the spines, tick marks, and tick labels on the coordinate axes
    # through the origin instead of on the left and bottom plot borders.
    for side in ("left", "bottom"):
        spine = ax.spines[side]
        spine.set_visible(True)
        spine.set_position(("data", 0))
        spine.set_color("#444444")
        spine.set_linewidth(1.2)
        spine.set_zorder(3)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=5,
        width=1,
        colors="#444444",
        pad=4,
    )
    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=20, integer=True, steps=[1, 2, 5, 10])
    )
    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=20, integer=True, steps=[1, 2, 5, 10])
    )
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _position: "" if abs(value) < 1e-12 else f"{value:g}"
        )
    )
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", alpha=0.35)

    ax.margins(y=0.14)
    ax.set_xlim(xmin, xmax)
    if any(info.kind == "三角函数" for info in infos) and all_visible_ys:
        absolute_ys = np.abs(np.asarray(all_visible_ys, dtype=float))
        absolute_ys = absolute_ys[np.isfinite(absolute_ys)]
        robust_amplitude = (
            float(np.percentile(absolute_ys, 85)) if absolute_ys.size else 1.0
        )
        figure_width, figure_height = ax.figure.get_size_inches()
        aspect = max(0.5, float(figure_width) / max(float(figure_height), 1e-6))
        half_height = max(
            (xmax - xmin) / (2 * aspect),
            robust_amplitude * 1.15,
            2.5,
        )
        ax.set_ylim(-half_height, half_height)
    elif any(info.kind == "分式函数" for info in infos) and all_visible_ys:
        low, high = np.percentile(all_visible_ys, [5, 95])
        low = min(float(low), 0.0, *visible_y_intercepts)
        high = max(float(high), 0.0, *visible_y_intercepts)
        span = high - low
        padding = max(span * 0.18, 1.0)
        ax.set_ylim(low - padding, high + padding)

    # Keep one unit on the x-axis exactly as long as one unit on the y-axis.
    # "box" lets Matplotlib resize the plot area instead of changing the scale
    # when a second function needs a taller or shorter y-range.
    ax.set_aspect("equal", adjustable="box", anchor="C")

    if len(infos) == 1:
        title = rf"$y = {sp.latex(infos[0].expression)}$"
    else:
        title = "Two functions on one coordinate system"
    ax.set_title(title, fontsize=16, pad=14)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.annotate(
        "x",
        (xmax, 0),
        xytext=(-5, 7),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=12,
        fontstyle="italic",
        color="#333333",
    )
    ax.annotate(
        "y",
        (0, ax.get_ylim()[1]),
        xytext=(7, -4),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=12,
        fontstyle="italic",
        color="#333333",
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", frameon=False, fontsize=9)
    return ax


def draw_function(
    ax,
    info: FunctionInfo,
    xmin: float = -10,
    xmax: float = 10,
    *,
    samples: int = 1000,
):
    """Draw a single function while preserving the original public API."""
    return draw_functions(ax, (info,), xmin=xmin, xmax=xmax, samples=samples)


def plot_functions(
    infos: Sequence[FunctionInfo],
    xmin: float = -10,
    xmax: float = 10,
    *,
    save_path: str | Path | None = None,
    show: bool = True,
    samples: int = 1000,
):
    """Render one or two functions and optionally save the image."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6), dpi=INTERACTIVE_DPI)
    draw_functions(ax, infos, xmin=xmin, xmax=xmax, samples=samples)
    fig.tight_layout()

    if save_path is not None:
        output = Path(save_path).expanduser()
        if not output.suffix:
            output = output.with_suffix(".png")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            output,
            dpi=EXPORT_DPI,
            bbox_inches="tight",
            facecolor="white",
        )
        print(f"图片已保存到：{output.resolve()}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_function(
    info: FunctionInfo,
    xmin: float = -10,
    xmax: float = 10,
    *,
    save_path: str | Path | None = None,
    show: bool = True,
    samples: int = 1000,
):
    """Render a single function while preserving the original public API."""
    return plot_functions(
        (info,),
        xmin=xmin,
        xmax=xmax,
        save_path=save_path,
        show=show,
        samples=samples,
    )


def launch_tk_gui(
    initial_expressions: Sequence[str] | str | None = None,
) -> None:
    """Open an interactive Tkinter window with an embedded plot."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    if isinstance(initial_expressions, str):
        initial_expressions = [initial_expressions]
    initial_values = list(initial_expressions or ["y=x^2-3x+2"])[:MAX_FUNCTIONS]

    class FunctionPlotterApp:
        def __init__(self, root: tk.Tk) -> None:
            self.root = root
            self.current_infos: tuple[FunctionInfo, ...] = ()
            self.current_range: tuple[float, float] | None = None

            root.title("函数绘图器")
            screen_width = root.winfo_screenwidth()
            screen_height = root.winfo_screenheight()
            window_width = max(720, min(1080, screen_width - 80))
            window_height = max(560, min(760, screen_height - 120))
            window_x = max(0, (screen_width - window_width) // 2)
            window_y = max(0, (screen_height - window_height) // 3)
            root.geometry(
                f"{window_width}x{window_height}+{window_x}+{window_y}"
            )
            root.minsize(
                min(720, window_width),
                min(520, window_height),
            )

            style = ttk.Style(root)
            if "clam" in style.theme_names():
                style.theme_use("clam")

            container = ttk.Frame(root, padding=(18, 14, 18, 16))
            container.grid(row=0, column=0, sticky="nsew")
            root.columnconfigure(0, weight=1)
            root.rowconfigure(0, weight=1)
            container.columnconfigure(0, weight=1)
            container.rowconfigure(2, weight=1)

            ttk.Label(
                container,
                text="函数绘图器（最多同时绘制两个函数）",
                font=("TkDefaultFont", 20, "bold"),
            ).grid(row=0, column=0, sticky="w", pady=(0, 12))

            controls = ttk.LabelFrame(container, text="函数设置", padding=12)
            controls.grid(row=1, column=0, sticky="ew")
            controls.columnconfigure(1, weight=1)

            ttk.Label(controls, text="函数 1：").grid(
                row=0, column=0, sticky="w"
            )
            self.expression_var = tk.StringVar(
                value=initial_values[0]
            )
            self.expression_entry = ttk.Entry(
                controls,
                textvariable=self.expression_var,
                font=("Menlo", 14),
            )
            self.expression_entry.grid(
                row=0, column=1, sticky="ew", padx=(4, 10), ipady=4
            )
            self.expression_entry.bind("<Return>", self.plot)

            ttk.Label(controls, text="函数 2：").grid(
                row=1, column=0, sticky="w", pady=(6, 0)
            )
            self.second_expression_var = tk.StringVar(
                value=initial_values[1] if len(initial_values) > 1 else ""
            )
            self.second_expression_entry = ttk.Entry(
                controls,
                textvariable=self.second_expression_var,
                font=("Menlo", 14),
            )
            self.second_expression_entry.grid(
                row=1, column=1, sticky="ew", padx=(4, 10), pady=(6, 0), ipady=4
            )
            self.second_expression_entry.bind("<Return>", self.plot)

            ttk.Button(
                controls, text="绘制图像", command=self.plot, width=12
            ).grid(row=0, column=2, padx=(0, 6))
            self.save_button = ttk.Button(
                controls, text="保存图片", command=self.save_image, width=12
            )
            self.save_button.grid(row=0, column=3)

            options = ttk.Frame(controls)
            options.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(10, 0))
            ttk.Label(options, text="x 范围：").pack(side="left")
            self.xmin_var = tk.StringVar(value="-10")
            self.xmax_var = tk.StringVar(value="10")
            self.xmin_entry = ttk.Entry(
                options, textvariable=self.xmin_var, width=9
            )
            self.xmin_entry.pack(side="left")
            ttk.Label(options, text=" 到 ").pack(side="left")
            self.xmax_entry = ttk.Entry(
                options, textvariable=self.xmax_var, width=9
            )
            self.xmax_entry.pack(side="left")
            for entry in (self.xmin_entry, self.xmax_entry):
                entry.bind("<Return>", self.plot)

            self.auto_range_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(
                options,
                text="自动选择范围",
                variable=self.auto_range_var,
                command=self.toggle_range,
            ).pack(side="left", padx=(14, 0))

            examples = ttk.Frame(controls)
            examples.grid(row=3, column=0, columnspan=4, sticky="w", pady=(10, 0))
            ttk.Label(examples, text="快速示例：").pack(side="left")
            for label, expression in (
                ("一次函数", "y=2x+1"),
                ("二次函数", "y=x^2-3x+2"),
                ("三次函数", "y=x^3-3x+1"),
                ("1/x", "y=1/x"),
                ("sin", "y=sin(x)"),
                ("cos", "y=cos(x)"),
                ("tan", "y=tan(x)"),
                ("ctan", "y=ctan(x)"),
            ):
                ttk.Button(
                    examples,
                    text=label,
                    command=lambda value=expression: self.use_example(value),
                ).pack(side="left", padx=(0, 6))

            plot_frame = ttk.Frame(container)
            plot_frame.grid(row=2, column=0, sticky="nsew", pady=(12, 8))
            plot_frame.columnconfigure(0, weight=1)
            plot_frame.rowconfigure(0, weight=1)

            self.figure = Figure(
                figsize=(7, 4.2),
                dpi=INTERACTIVE_DPI,
                facecolor="white",
            )
            self.ax = self.figure.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
            self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

            info_frame = ttk.LabelFrame(container, text="函数信息", padding=8)
            info_frame.grid(row=3, column=0, sticky="nsew")
            info_frame.columnconfigure(0, weight=1)
            info_frame.rowconfigure(0, weight=1)
            self.details = tk.Text(
                info_frame,
                height=9,
                wrap="word",
                borderwidth=0,
                padx=8,
                pady=6,
                font=("TkDefaultFont", 11),
            )
            self.details.grid(row=0, column=0, sticky="nsew")
            self.details.configure(state="disabled")

            root.bind("<Control-s>", lambda _event: self.save_image())
            root.bind("<Command-s>", lambda _event: self.save_image())
            self.toggle_range()
            root.after(100, self.plot)

        def toggle_range(self) -> None:
            state = "disabled" if self.auto_range_var.get() else "normal"
            self.xmin_entry.configure(state=state)
            self.xmax_entry.configure(state=state)

        def use_example(self, expression: str) -> None:
            self.expression_var.set(expression)
            self.plot()

        def plot(self, _event=None) -> None:
            try:
                infos = parse_functions(
                    (
                        self.expression_var.get(),
                        self.second_expression_var.get(),
                    )
                )
                if self.auto_range_var.get():
                    xmin, xmax = suggested_range_for_functions(infos)
                    self.xmin_var.set(f"{xmin:g}")
                    self.xmax_var.set(f"{xmax:g}")
                else:
                    xmin = float(self.xmin_var.get())
                    xmax = float(self.xmax_var.get())

                draw_functions(self.ax, infos, xmin=xmin, xmax=xmax)
                self.figure.tight_layout()
                self.canvas.draw_idle()
                self.current_infos = infos
                self.current_range = (xmin, xmax)
                self.set_details(
                    f"{describe_functions(infos)}\n"
                    f"显示范围：x ∈ [{xmin:g}, {xmax:g}]"
                )
            except (ExpressionError, ValueError, TypeError) as exc:
                messagebox.showerror("无法绘制", str(exc), parent=self.root)

        def set_details(self, text: str) -> None:
            self.details.configure(state="normal")
            self.details.delete("1.0", "end")
            self.details.insert("1.0", text)
            self.details.configure(state="disabled")

        def save_image(self) -> None:
            if not self.current_infos:
                messagebox.showinfo("提示", "请先绘制函数。", parent=self.root)
                return
            filename = filedialog.asksaveasfilename(
                parent=self.root,
                title="保存函数图像",
                defaultextension=".png",
                initialfile="function_plot.png",
                filetypes=[
                    ("PNG 图片", "*.png"),
                    ("JPEG 图片", "*.jpg"),
                    ("SVG 矢量图", "*.svg"),
                    ("PDF 文件", "*.pdf"),
                    ("所有文件", "*.*"),
                ],
            )
            if not filename:
                return
            try:
                self.figure.savefig(
                    filename,
                    dpi=EXPORT_DPI,
                    bbox_inches="tight",
                    facecolor="white",
                )
            except OSError as exc:
                messagebox.showerror("保存失败", str(exc), parent=self.root)
                return
            messagebox.showinfo("保存成功", f"图片已保存到：\n{filename}")

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("无法打开图形界面，请确认当前环境支持图形窗口。") from exc

    FunctionPlotterApp(root)
    root.mainloop()


def render_functions_svg(
    infos: Sequence[FunctionInfo],
    xmin: float,
    xmax: float,
    *,
    samples: int = 1000,
) -> str:
    """Render one or two functions to scalable SVG for crisp display."""
    import json
    from html import escape
    from io import BytesIO

    from matplotlib.backends.backend_svg import FigureCanvasSVG
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 6.2), dpi=100, facecolor="white")
    FigureCanvasSVG(figure)
    axes = figure.add_subplot(111)
    draw_functions(axes, infos, xmin=xmin, xmax=xmax, samples=samples)
    figure.tight_layout()
    figure.canvas.draw()

    # Include the data-to-SVG mapping so the browser can turn a click into a
    # coordinate, including after the SVG has been zoomed or panned.
    axes_x, axes_y, axes_width, axes_height = axes.bbox.bounds
    svg_scale = 72 / figure.dpi
    coordinate_metadata = {
        "xmin": float(axes.get_xlim()[0]),
        "xmax": float(axes.get_xlim()[1]),
        "ymin": float(axes.get_ylim()[0]),
        "ymax": float(axes.get_ylim()[1]),
        "bbox": [
            float(axes_x * svg_scale),
            float((figure.bbox.height - axes_y - axes_height) * svg_scale),
            float(axes_width * svg_scale),
            float(axes_height * svg_scale),
        ],
    }

    output = BytesIO()
    figure.savefig(
        output,
        format="svg",
        facecolor="white",
    )
    svg = output.getvalue().decode("utf-8")
    if svg.startswith("<?xml"):
        svg = svg.split("?>", 1)[1].lstrip()
    metadata = (
        '<metadata id="function-plot-metadata">'
        f"{escape(json.dumps(coordinate_metadata), quote=False)}"
        "</metadata>"
    )
    svg = re.sub(
        r"(<svg\b[^>]*>)",
        lambda match: f"{match.group(1)}{metadata}",
        svg,
        count=1,
    )
    return svg


def render_function_svg(
    info: FunctionInfo,
    xmin: float,
    xmax: float,
    *,
    samples: int = 1000,
) -> str:
    """Render a single function while preserving the original public API."""
    return render_functions_svg(
        (info,),
        xmin,
        xmax,
        samples=samples,
    )


def launch_gui(
    initial_expressions: Sequence[str] | str | None = None,
) -> None:
    """Serve the browser-only formula editor and interactive plotter."""
    import json
    import mimetypes
    import threading
    import urllib.parse
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    if isinstance(initial_expressions, str):
        initial_expressions = [initial_expressions]
    initial_values = list(initial_expressions or [])[:MAX_FUNCTIONS]
    web_root = Path(__file__).resolve().with_name("web")

    render_lock = threading.Lock()

    class PlotHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            relative_path = "index.html" if path in {"", "/"} else path.lstrip("/")
            candidate = (web_root / relative_path).resolve()
            if (
                not candidate.is_relative_to(web_root)
                or not candidate.is_file()
            ):
                self.send_error(404)
                return

            content_type = mimetypes.guess_type(candidate.name)[0]
            if content_type is None:
                content_type = "application/octet-stream"
            if content_type.startswith("text/"):
                content_type += "; charset=utf-8"
            content = candidate.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:
            if urllib.parse.urlparse(self.path).path != "/api/plot":
                self.send_error(404)
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 100_000:
                    raise ValueError("请求内容无效。")
                payload = json.loads(self.rfile.read(content_length))
                raw_expressions = payload.get("expressions")
                if not isinstance(raw_expressions, list):
                    raw_expressions = [
                        payload.get("expression", ""),
                        payload.get("expression2", ""),
                    ]
                infos = parse_functions(
                    [str(expression) for expression in raw_expressions]
                )

                if payload.get("xmin") is None or payload.get("xmax") is None:
                    xmin, xmax = suggested_range_for_functions(infos)
                else:
                    xmin = float(payload["xmin"])
                    xmax = float(payload["xmax"])

                with render_lock:
                    svg = render_functions_svg(infos, xmin, xmax)
                response = {
                    "svg": svg,
                    "xmin": xmin,
                    "xmax": xmax,
                    "details": (
                        f"{describe_functions(infos)}\n"
                        f"显示范围：x ∈ [{xmin:g}, {xmax:g}]"
                    ),
                }
                self.send_response(200)
            except (ExpressionError, ValueError, TypeError, json.JSONDecodeError) as exc:
                response = {"error": str(exc)}
                self.send_response(400)
            except Exception as exc:
                response = {"error": f"绘图失败：{exc}"}
                self.send_response(500)

            body = json.dumps(response, ensure_ascii=False).encode("utf-8")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args) -> None:
            return

    class LocalPlotServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = None
    for port in range(8765, 8776):
        try:
            server = LocalPlotServer(("127.0.0.1", port), PlotHandler)
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError("无法启动本地绘图服务，请检查端口是否被占用。")

    query_values = []
    if initial_values:
        query_values.append(
            "expr=" + urllib.parse.quote(initial_values[0])
        )
    if len(initial_values) > 1:
        query_values.append(
            "expr2=" + urllib.parse.quote(initial_values[1])
        )
    query = "?" + "&".join(query_values) if query_values else ""
    url = f"http://127.0.0.1:{server.server_port}/{query}"
    print(f"交互式绘图页面：{url}")
    print("使用完毕后，在本终端按 Ctrl+C 停止服务。")
    webbrowser.open(url)

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n已停止函数绘图器。")
    finally:
        server.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="输入一至两个多项式、分式或三角函数并绘制图像。"
    )
    parser.add_argument(
        "expressions",
        nargs="*",
        metavar="expression",
        help=(
            "可输入一至两个函数，例如 y=x^2-3x+2 y=2x-1；"
            "默认会用它打开交互窗口。"
        ),
    )
    parser.add_argument(
        "--xmin", type=float, help="x 范围最小值，默认根据函数自动选择"
    )
    parser.add_argument(
        "--xmax", type=float, help="x 范围最大值，默认根据函数自动选择"
    )
    parser.add_argument("--samples", type=int, default=1000, help="采样点数，默认 1000")
    parser.add_argument("--save", type=Path, help="保存图片，例如 result.png")
    parser.add_argument(
        "--no-show", action="store_true", help="只保存图片，不打开绘图窗口"
    )
    parser.add_argument(
        "--gui", action="store_true", help="打开交互式绘图页面"
    )
    parser.add_argument(
        "--tk",
        action="store_true",
        help="使用旧版 Tkinter 窗口（在高分屏上可能略模糊）",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    expressions = args.expressions
    if len(expressions) > MAX_FUNCTIONS:
        parser.error(f"最多可以输入 {MAX_FUNCTIONS} 个函数。")
    cli_options_used = any(
        (
            args.xmin is not None,
            args.xmax is not None,
            args.save is not None,
            args.no_show,
            args.samples != 1000,
        )
    )
    should_open_gui = args.gui or not expressions or not cli_options_used

    if should_open_gui:
        try:
            if args.tk:
                launch_tk_gui(expressions)
            else:
                launch_gui(expressions)
            return 0
        except RuntimeError as exc:
            print(f"错误：{exc}")
            if expressions:
                return 1

    if not expressions:
        try:
            expressions = [input(
                "请输入函数，例如 y=x^3-3x+1 或 y=1/x：\n> "
            )]
        except EOFError:
            return 1

    try:
        infos = parse_functions(expressions)
        print(describe_functions(infos))
        default_xmin, default_xmax = suggested_range_for_functions(infos)
        plot_functions(
            infos,
            xmin=args.xmin if args.xmin is not None else default_xmin,
            xmax=args.xmax if args.xmax is not None else default_xmax,
            save_path=args.save,
            show=not args.no_show,
            samples=args.samples,
        )
    except (ExpressionError, ValueError) as exc:
        print(f"错误：{exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
