#!/usr/bin/env python3
"""Plot a polynomial of degree up to three or a simple rational function.

Examples:
    python3 function_plotter.py "y=2x+1"
    python3 function_plotter.py "y=x^2-3x+2" --xmin -5 --xmax 5
    python3 function_plotter.py "f(x)=-x^2+2x+1" --save parabola.png --no-show
    python3 function_plotter.py "y=x^3-3x+1" --save cubic.png --no-show
    python3 function_plotter.py "y=1/x" --save reciprocal.png --no-show
"""

from __future__ import annotations

import argparse
import re
import sys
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

    rhs = re.sub(r"\s+", "", rhs).replace("X", "x")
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


def parse_function(text: str) -> FunctionInfo:
    """Parse and validate a linear, quadratic, or simple rational expression."""
    rhs, _ = normalize_input(text)
    if not re.fullmatch(r"[0-9x+\-*/^().]+", rhs):
        raise ExpressionError(
            "只支持数字、x、括号和 + - * / ^，例如 y=2x+1 或 y=x^2-3x+2。"
        )

    try:
        expression = parse_expr(
            rhs,
            local_dict={"x": X},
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
            "只支持由数字、x、括号和 + - * / ^ 组成的整式或简单分式函数。"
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

    if info.roots:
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


def draw_function(
    ax,
    info: FunctionInfo,
    xmin: float = -10,
    xmax: float = 10,
    *,
    samples: int = 1000,
):
    """Draw the function on an existing Matplotlib axes."""
    if xmin >= xmax:
        raise ValueError("--xmin 必须小于 --xmax。")
    if samples < 50:
        raise ValueError("--samples 至少应为 50。")

    import numpy as np
    from matplotlib.ticker import FuncFormatter

    ax.clear()
    func = sp.lambdify(X, info.expression, modules=["numpy"])

    singularities = sorted(
        float(value)
        for value in info.singularities
        if xmin < float(value) < xmax
    )
    boundaries = [xmin, *singularities, xmax]
    all_visible_ys: list[float] = []
    labelled = False

    # Sample and draw each continuous interval separately so that vertical
    # asymptotes are not connected by an incorrect straight line.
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
            ax.plot(
                xs[finite],
                ys[finite],
                color="#1667d9",
                linewidth=2.5,
                label=None if labelled else "function",
            )
            labelled = True
            all_visible_ys.extend(ys[finite].tolist())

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
    ax.xaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _position: "" if abs(value) < 1e-12 else f"{value:g}"
        )
    )
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", alpha=0.35)

    for index, singularity in enumerate(singularities):
        ax.axvline(
            singularity,
            color="#777777",
            linestyle="--",
            linewidth=1.4,
            alpha=0.8,
            label="vertical asymptote" if index == 0 else None,
        )

    if info.vertex is not None:
        vertex_x = float(info.vertex[0])
        vertex_y = float(info.vertex[1])
        if xmin <= vertex_x <= xmax:
            ax.axvline(
                vertex_x,
                color="#d94841",
                linestyle=":",
                linewidth=1.5,
                label="axis of symmetry",
            )
            ax.scatter(
                [vertex_x],
                [vertex_y],
                color="#d94841",
                edgecolors="white",
                linewidths=1.2,
                zorder=5,
                label="vertex",
            )

    visible_root_exprs = [
        root for root in info.roots if xmin <= float(root) <= xmax
    ]
    visible_roots = [float(root) for root in visible_root_exprs]
    y_intercept_visible = (
        info.y_intercept is not None and xmin <= 0 <= xmax
    )
    shared_origin = (
        y_intercept_visible
        and abs(float(info.y_intercept)) < 1e-12
        and any(abs(root) < 1e-12 for root in visible_roots)
    )

    if visible_roots:
        ax.scatter(
            visible_roots,
            [0] * len(visible_roots),
            color="#e09f1f",
            edgecolors="white",
            linewidths=1.6,
            s=65,
            zorder=9,
            clip_on=False,
            label="x-axis point(s)",
        )

    x_center = (xmin + xmax) / 2
    for index, (root_value, root_expression) in enumerate(
        zip(visible_roots, visible_root_exprs)
    ):
        horizontal_offset = 8 if root_value <= x_center else -8
        vertical_offset = 9 if index % 2 == 0 else -17
        if shared_origin and abs(root_value) < 1e-12:
            coordinate_text = "(0, 0)\nx / y-intercept"
        else:
            coordinate_text = f"({_number(root_expression, 5)}, 0)"
        ax.annotate(
            coordinate_text,
            (root_value, 0),
            xytext=(horizontal_offset, vertical_offset),
            textcoords="offset points",
            ha="left" if horizontal_offset > 0 else "right",
            va="bottom" if vertical_offset > 0 else "top",
            fontsize=9,
            color="#7a5700",
            zorder=10,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.8,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "#a87c10",
                "linewidth": 0.8,
                "shrinkA": 2,
                "shrinkB": 4,
            },
        )

    if y_intercept_visible and not shared_origin:
        ax.scatter(
            [0],
            [float(info.y_intercept)],
            color="#3a9d5d",
            edgecolors="white",
            linewidths=1.6,
            s=65,
            zorder=9,
            clip_on=False,
            label="y-axis point",
        )
        ax.annotate(
            f"(0, {_number(info.y_intercept, 5)})",
            (0, float(info.y_intercept)),
            xytext=(8, 22),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=9,
            color="#1f6f3d",
            zorder=10,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.8,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "#368b55",
                "linewidth": 0.8,
                "shrinkA": 2,
                "shrinkB": 4,
            },
        )

    ax.margins(y=0.14)
    ax.set_xlim(xmin, xmax)
    if info.kind == "分式函数" and all_visible_ys:
        low, high = np.percentile(all_visible_ys, [5, 95])
        low = min(float(low), 0.0)
        high = max(float(high), 0.0)
        if y_intercept_visible:
            low = min(low, float(info.y_intercept))
            high = max(high, float(info.y_intercept))
        span = high - low
        padding = max(span * 0.18, 1.0)
        ax.set_ylim(low - padding, high + padding)
    ax.set_title(rf"$y = {sp.latex(info.expression)}$", fontsize=16, pad=14)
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
        ax.legend(loc="best", frameon=False)
    return ax


def plot_function(
    info: FunctionInfo,
    xmin: float = -10,
    xmax: float = 10,
    *,
    save_path: str | Path | None = None,
    show: bool = True,
    samples: int = 1000,
):
    """Render the function and optionally save it to an image."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6), dpi=INTERACTIVE_DPI)
    draw_function(ax, info, xmin=xmin, xmax=xmax, samples=samples)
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


def launch_tk_gui(initial_expression: str | None = None) -> None:
    """Open an interactive Tkinter window with an embedded plot."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    class FunctionPlotterApp:
        def __init__(self, root: tk.Tk) -> None:
            self.root = root
            self.current_info: FunctionInfo | None = None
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
                text="一次 / 二次 / 三次 / 分式函数绘图器",
                font=("TkDefaultFont", 20, "bold"),
            ).grid(row=0, column=0, sticky="w", pady=(0, 12))

            controls = ttk.LabelFrame(container, text="函数设置", padding=12)
            controls.grid(row=1, column=0, sticky="ew")
            controls.columnconfigure(1, weight=1)

            ttk.Label(controls, text="函数：").grid(row=0, column=0, sticky="w")
            self.expression_var = tk.StringVar(
                value=initial_expression or "y=x^2-3x+2"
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

            ttk.Button(
                controls, text="绘制图像", command=self.plot, width=12
            ).grid(row=0, column=2, padx=(0, 6))
            self.save_button = ttk.Button(
                controls, text="保存图片", command=self.save_image, width=12
            )
            self.save_button.grid(row=0, column=3)

            options = ttk.Frame(controls)
            options.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(10, 0))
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
            examples.grid(row=2, column=0, columnspan=4, sticky="w", pady=(10, 0))
            ttk.Label(examples, text="快速示例：").pack(side="left")
            for label, expression in (
                ("一次函数", "y=2x+1"),
                ("二次函数", "y=x^2-3x+2"),
                ("三次函数", "y=x^3-3x+1"),
                ("1/x", "y=1/x"),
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
                height=5,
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
                info = parse_function(self.expression_var.get())
                if self.auto_range_var.get():
                    xmin, xmax = suggested_x_range(info)
                    self.xmin_var.set(f"{xmin:g}")
                    self.xmax_var.set(f"{xmax:g}")
                else:
                    xmin = float(self.xmin_var.get())
                    xmax = float(self.xmax_var.get())

                draw_function(self.ax, info, xmin=xmin, xmax=xmax)
                self.figure.tight_layout()
                self.canvas.draw_idle()
                self.current_info = info
                self.current_range = (xmin, xmax)
                self.set_details(
                    f"{describe(info)}\n显示范围：x ∈ [{xmin:g}, {xmax:g}]"
                )
            except (ExpressionError, ValueError, TypeError) as exc:
                messagebox.showerror("无法绘制", str(exc), parent=self.root)

        def set_details(self, text: str) -> None:
            self.details.configure(state="normal")
            self.details.delete("1.0", "end")
            self.details.insert("1.0", text)
            self.details.configure(state="disabled")

        def save_image(self) -> None:
            if self.current_info is None:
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


def render_function_svg(
    info: FunctionInfo,
    xmin: float,
    xmax: float,
    *,
    samples: int = 1000,
) -> str:
    """Render a function to scalable SVG for crisp on-screen display."""
    from io import BytesIO

    from matplotlib.backends.backend_svg import FigureCanvasSVG
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 6.2), dpi=100, facecolor="white")
    FigureCanvasSVG(figure)
    axes = figure.add_subplot(111)
    draw_function(axes, info, xmin=xmin, xmax=xmax, samples=samples)
    figure.tight_layout()

    output = BytesIO()
    figure.savefig(
        output,
        format="svg",
        bbox_inches="tight",
        facecolor="white",
    )
    svg = output.getvalue().decode("utf-8")
    if svg.startswith("<?xml"):
        svg = svg.split("?>", 1)[1].lstrip()
    return svg


def launch_gui(initial_expression: str | None = None) -> None:
    """Open a local browser UI that displays the plot as crisp SVG."""
    import json
    import threading
    import urllib.parse
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    page = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>函数绘图器</title>
  <style>
    :root {
      color-scheme: light;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC",
                   "Microsoft YaHei", sans-serif;
      color: #1e2933;
      background: #eef2f5;
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-width: 720px; }
    main {
      height: 100vh;
      display: grid;
      grid-template-rows: auto auto minmax(0, 1fr) auto;
      gap: 6px;
      padding: 8px 14px 8px;
    }
    header { display: flex; justify-content: space-between; align-items: center; }
    h1 { margin: 0; font-size: 18px; letter-spacing: .01em; }
    header p { margin: 1px 0 0; color: #667784; font-size: 11.5px; }
    .badge {
      padding: 3px 9px;
      border-radius: 999px;
      color: #17633d;
      background: #dff3e7;
      font-size: 11px;
      font-weight: 600;
    }
    .controls, .plot-card, .info {
      background: white;
      border: 1px solid #dce3e8;
      border-radius: 10px;
      box-shadow: 0 2px 8px rgba(30, 41, 51, .05);
    }
    .controls { padding: 6px 10px; }
    .expression-row {
      display: grid;
      grid-template-columns: auto minmax(240px, 1fr) auto auto;
      align-items: center;
      gap: 6px;
    }
    label { font-size: 13px; color: #526570; }
    input[type="text"], input[type="number"] {
      height: 32px;
      border: 1px solid #cbd7df;
      border-radius: 8px;
      padding: 0 10px;
      font: 14px ui-monospace, "SFMono-Regular", Menlo, monospace;
      color: #17242c;
      background: #fbfdfe;
      outline: none;
    }
    input[type="text"]:focus, input[type="number"]:focus {
      border-color: #2d7dd2;
      box-shadow: 0 0 0 3px rgba(45, 125, 210, .13);
    }
    input[type="number"] { width: 82px; }
    input:disabled { color: #8796a0; background: #eef2f4; }
    button {
      height: 32px;
      padding: 0 12px;
      border: 1px solid #c9d4dc;
      border-radius: 8px;
      background: #fff;
      color: #24343e;
      font: inherit;
      cursor: pointer;
    }
    button:hover { background: #f2f7fb; }
    button:disabled { opacity: .5; cursor: default; }
    button.primary { color: white; background: #1769c2; border-color: #1769c2; }
    button.primary:hover { background: #1058a5; }
    .options {
      margin-top: 5px;
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .check { display: inline-flex; align-items: center; gap: 5px; }
    .examples { display: flex; align-items: center; gap: 6px; margin-left: auto; }
    .examples button { height: 25px; padding: 0 8px; font-size: 11px; }
    .plot-card {
      min-height: 0;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    #status {
      padding: 4px 10px;
      color: #62737d;
      border-bottom: 1px solid #edf1f3;
      font-size: 12px;
    }
    #status.error { color: #b42318; background: #fff2f0; }
    #plot {
      flex: 1;
      min-height: 0;
      padding: 2px;
      background: white;
    }
    #plot svg { display: block; width: 100%; height: 100%; }
    .info {
      min-height: 40px;
      max-height: 58px;
      overflow: auto;
      padding: 6px 10px;
      color: #435660;
      font-size: 12px;
      line-height: 1.4;
      white-space: pre-wrap;
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>交互式函数绘图器</h1>
        <p>支持一次、二次、三次和简单分式函数；坐标点绘制在坐标轴上。</p>
      </div>
      <div class="badge">SVG 矢量显示</div>
    </header>

    <section class="controls">
      <div class="expression-row">
        <label for="expression">函数</label>
        <input id="expression" type="text" value="y=x^3-3x+1"
               spellcheck="false" autocomplete="off">
        <button id="draw" class="primary">绘制图像</button>
        <button id="save" disabled>保存 SVG</button>
      </div>
      <div class="options">
        <label class="check">
          <input id="auto" type="checkbox" checked> 自动范围
        </label>
        <label>x 最小 <input id="xmin" type="number" value="-4" step="any" disabled></label>
        <label>x 最大 <input id="xmax" type="number" value="4" step="any" disabled></label>
        <div class="examples">
          <span>示例：</span>
          <button data-expr="y=2x+1">一次</button>
          <button data-expr="y=x^2-3x+2">二次</button>
          <button data-expr="y=x^3-3x+1">三次</button>
          <button data-expr="y=1/x">1/x</button>
        </div>
      </div>
    </section>

    <section class="plot-card">
      <div id="status">准备绘制</div>
      <div id="plot"></div>
    </section>

    <section id="details" class="info">函数信息会显示在这里。</section>
  </main>

  <script>
    const expressionInput = document.getElementById("expression");
    const autoRange = document.getElementById("auto");
    const xminInput = document.getElementById("xmin");
    const xmaxInput = document.getElementById("xmax");
    const plotBox = document.getElementById("plot");
    const statusBox = document.getElementById("status");
    const detailsBox = document.getElementById("details");
    const saveButton = document.getElementById("save");
    let currentSvg = "";

    function setAutoRangeState() {
      const disabled = autoRange.checked;
      xminInput.disabled = disabled;
      xmaxInput.disabled = disabled;
    }

    function setStatus(message, isError = false) {
      statusBox.textContent = message;
      statusBox.classList.toggle("error", isError);
    }

    async function drawPlot() {
      setStatus("正在生成矢量图像…");
      saveButton.disabled = true;
      const payload = {
        expression: expressionInput.value,
        xmin: autoRange.checked ? null : Number(xminInput.value),
        xmax: autoRange.checked ? null : Number(xmaxInput.value)
      };
      try {
        const response = await fetch("/api/plot", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "绘制失败");
        currentSvg = data.svg;
        plotBox.innerHTML = currentSvg;
        xminInput.value = data.xmin;
        xmaxInput.value = data.xmax;
        detailsBox.textContent = data.details;
        saveButton.disabled = false;
        setStatus("绘制完成");
      } catch (error) {
        setStatus(error.message, true);
      }
    }

    document.getElementById("draw").addEventListener("click", drawPlot);
    expressionInput.addEventListener("keydown", event => {
      if (event.key === "Enter") drawPlot();
    });
    autoRange.addEventListener("change", setAutoRangeState);
    document.querySelectorAll("[data-expr]").forEach(button => {
      button.addEventListener("click", () => {
        expressionInput.value = button.dataset.expr;
        drawPlot();
      });
    });
    saveButton.addEventListener("click", () => {
      if (!currentSvg) return;
      const blob = new Blob([currentSvg], {type: "image/svg+xml"});
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "function_plot.svg";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    });

    const initialExpression = new URLSearchParams(location.search).get("expr");
    if (initialExpression) expressionInput.value = initialExpression;
    setAutoRangeState();
    drawPlot();
  </script>
</body>
</html>
"""

    render_lock = threading.Lock()

    class PlotHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path in {"/", "/index.html"}:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page.encode("utf-8"))
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if urllib.parse.urlparse(self.path).path != "/api/plot":
                self.send_error(404)
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 100_000:
                    raise ValueError("请求内容无效。")
                payload = json.loads(self.rfile.read(content_length))
                info = parse_function(str(payload.get("expression", "")))

                if payload.get("xmin") is None or payload.get("xmax") is None:
                    xmin, xmax = suggested_x_range(info)
                else:
                    xmin = float(payload["xmin"])
                    xmax = float(payload["xmax"])

                with render_lock:
                    svg = render_function_svg(info, xmin, xmax)
                response = {
                    "svg": svg,
                    "xmin": xmin,
                    "xmax": xmax,
                    "details": (
                        f"{describe(info)}\n"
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

    query = ""
    if initial_expression:
        query = "?expr=" + urllib.parse.quote(initial_expression)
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
        description="输入最高三次的多项式或简单分式函数并绘制图像。"
    )
    parser.add_argument(
        "expression",
        nargs="?",
        help="例如 y=x^3-3x+1 或 y=1/x；默认会用它打开交互窗口。",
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
    args = build_parser().parse_args()
    expression = args.expression
    cli_options_used = any(
        (
            args.xmin is not None,
            args.xmax is not None,
            args.save is not None,
            args.no_show,
            args.samples != 1000,
        )
    )
    should_open_gui = args.gui or expression is None or not cli_options_used

    if should_open_gui:
        try:
            if args.tk:
                launch_tk_gui(expression)
            else:
                launch_gui(expression)
            return 0
        except RuntimeError as exc:
            print(f"错误：{exc}")
            if expression is not None:
                return 1

    if expression is None:
        try:
            expression = input(
                "请输入函数，例如 y=x^3-3x+1 或 y=1/x：\n> "
            )
        except EOFError:
            return 1

    try:
        info = parse_function(expression)
        print(describe(info))
        default_xmin, default_xmax = suggested_x_range(info)
        plot_function(
            info,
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
