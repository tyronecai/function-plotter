import json
import math
import unittest
from pathlib import Path
from xml.etree import ElementTree

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from function_plotter import (
    ExpressionError,
    FUNCTION_COLORS,
    draw_functions,
    parse_functions,
    render_functions_svg,
    suggested_range_for_functions,
)


class FunctionParsingTests(unittest.TestCase):
    def test_parse_two_functions(self):
        infos = parse_functions(["y=x^2-3x+2", "y=2x-1"])

        self.assertEqual(
            [info.kind for info in infos],
            ["二次函数", "一次函数"],
        )

    def test_blank_second_function_is_ignored(self):
        infos = parse_functions(["y=x^2", "   "])

        self.assertEqual(len(infos), 1)
        self.assertEqual(str(infos[0].expression), "x**2")

    def test_more_than_two_functions_is_rejected(self):
        with self.assertRaises(ExpressionError):
            parse_functions(["y=x", "y=x^2", "y=x^3"])

    def test_shared_range_includes_features_from_both_functions(self):
        infos = parse_functions(["y=x^2-3x+2", "y=2x-1"])

        xmin, xmax = suggested_range_for_functions(infos)

        self.assertLessEqual(xmin, 0.5)
        self.assertGreaterEqual(xmax, 2)

    def test_parse_trigonometric_functions_and_ctan_alias(self):
        infos = parse_functions(["y=sin(x)", "y=ctan(x)"])

        self.assertEqual(
            [info.kind for info in infos],
            ["三角函数", "三角函数"],
        )
        self.assertEqual(str(infos[0].expression), "sin(x)")
        self.assertEqual(infos[0].trig_family, "sin")
        self.assertEqual(str(infos[1].expression), "cot(x)")
        self.assertEqual(infos[1].trig_family, "cot")
        self.assertIsNone(infos[1].y_intercept)

    def test_trigonometric_default_range_uses_two_periods(self):
        infos = parse_functions(["y=cos(x)"])

        xmin, xmax = suggested_range_for_functions(infos)

        self.assertAlmostEqual(xmin, -2 * math.pi)
        self.assertAlmostEqual(xmax, 2 * math.pi)


class SvgRenderingTests(unittest.TestCase):
    def test_two_functions_use_distinct_colors_in_svg(self):
        infos = parse_functions(["y=x^2-3x+2", "y=2x-1"])

        svg = render_functions_svg(infos, -4, 6)

        for color in FUNCTION_COLORS:
            self.assertIn(color, svg)
        self.assertIn("Two functions on one coordinate system", svg)

    def test_intersection_coordinates_are_not_preannotated(self):
        infos = parse_functions(["y=x^2-3x+2", "y=2x-1"])
        figure = Figure(figsize=(8, 6), dpi=100)
        FigureCanvasAgg(figure)
        axes = figure.add_subplot(111)
        draw_functions(axes, infos, -4, 6)
        figure.canvas.draw()

        annotation_text = "\n".join(text.get_text() for text in axes.texts)
        self.assertNotIn("(1, 0)", annotation_text)
        self.assertNotIn("(0, -1)", annotation_text)
        self.assertNotIn("x / y-intercept", annotation_text)

    def test_svg_contains_click_coordinate_metadata(self):
        infos = parse_functions(["y=1/x"])
        svg = render_functions_svg(infos, -10, 10)
        root = ElementTree.fromstring(svg)
        metadata_element = next(
            element
            for element in root
            if element.tag.endswith("metadata")
            and element.attrib.get("id") == "function-plot-metadata"
        )
        metadata = json.loads(metadata_element.text)

        self.assertEqual(metadata["xmin"], -10.0)
        self.assertEqual(metadata["xmax"], 10.0)
        self.assertGreater(metadata["bbox"][2], 0)
        self.assertGreater(metadata["bbox"][3], 0)

    def test_x_and_y_units_keep_the_same_display_ratio(self):
        ratios = []
        for expressions in (
            ["y=x^2-3x+2"],
            ["y=x^2-3x+2", "y=2x-1"],
        ):
            infos = parse_functions(expressions)
            figure = Figure(figsize=(8, 6), dpi=100)
            FigureCanvasAgg(figure)
            axes = figure.add_subplot(111)
            draw_functions(axes, infos, -4, 6)
            figure.canvas.draw()

            origin = axes.transData.transform((0, 0))
            x_unit = axes.transData.transform((1, 0))
            y_unit = axes.transData.transform((0, 1))
            x_length = abs(x_unit[0] - origin[0])
            y_length = abs(y_unit[1] - origin[1])
            ratios.append(x_length / y_length)

        self.assertAlmostEqual(ratios[0], 1.0, places=6)
        self.assertAlmostEqual(ratios[1], ratios[0], places=6)

    def test_axes_use_integer_ticks(self):
        for expressions in (
            ["y=1/x"],
            ["y=x^2-3x+2", "y=2x-1"],
        ):
            figure = Figure(figsize=(8, 6), dpi=100)
            FigureCanvasAgg(figure)
            axes = figure.add_subplot(111)
            draw_functions(axes, parse_functions(expressions), -10, 10)
            figure.canvas.draw()

            for ticks in (axes.get_xticks(), axes.get_yticks()):
                for tick in ticks:
                    self.assertAlmostEqual(tick, round(tick), places=9)

    def test_reciprocal_x_axis_uses_unit_ticks(self):
        figure = Figure(figsize=(8, 6), dpi=100)
        FigureCanvasAgg(figure)
        axes = figure.add_subplot(111)
        draw_functions(axes, parse_functions(["y=1/x"]), -10, 10)
        figure.canvas.draw()

        x_ticks = axes.get_xticks()
        self.assertAlmostEqual(x_ticks[1] - x_ticks[0], 1.0, places=9)
        self.assertIn(1.0, x_ticks)

    def test_tangent_is_split_at_vertical_asymptotes(self):
        figure = Figure(figsize=(8, 6), dpi=100)
        FigureCanvasAgg(figure)
        axes = figure.add_subplot(111)
        draw_functions(
            axes,
            parse_functions(["y=tan(x)"]),
            -2 * math.pi,
            2 * math.pi,
        )
        figure.canvas.draw()

        curves = [line for line in axes.lines if len(line.get_xdata()) > 2]
        asymptotes = [
            -3 * math.pi / 2,
            -math.pi / 2,
            math.pi / 2,
            3 * math.pi / 2,
        ]
        self.assertEqual(len(curves), 5)
        for curve in curves:
            xs = curve.get_xdata()
            for asymptote in asymptotes:
                self.assertFalse(xs.min() < asymptote < xs.max())


class BrowserFrontendTests(unittest.TestCase):
    def test_browser_frontend_uses_local_supported_libraries(self):
        web_root = Path(__file__).resolve().parents[1] / "web"
        index = (web_root / "index.html").read_text()
        app = (web_root / "app.js").read_text()
        styles = (web_root / "styles.css").read_text()

        self.assertIn("<math-field", index)
        self.assertIn("浏览器内解析、计算和绘制", index)
        self.assertIn("公式可以像文字一样直接编辑。", index)
        self.assertIn("MathLive · math.js · JSXGraph", index)
        self.assertIn("<br>", index)
        self.assertIn(">绘制图像</button>", index)
        self.assertNotIn("快速输入", index)
        self.assertNotIn("clear-second", index)
        self.assertNotIn("data-insert", index)
        self.assertNotIn("data-template", index)
        self.assertIn("vendor/mathlive/mathlive.min.js", index)
        self.assertIn("vendor/mathjs/math.js", index)
        self.assertIn("vendor/jsxgraph/jsxgraphcore.js", index)
        self.assertIn("functiongraph", app)
        self.assertIn("getUsrCoordsOfMouse", app)
        self.assertIn("findCriticalPoints", app)
        self.assertIn("analyzeFunction", app)
        self.assertIn("fittedHalfWidth", app)
        self.assertIn(
            'const ALLOWED_FUNCTIONS = new Set(["sin", "cos", "tan", "cot"]);',
            app,
        )
        self.assertIn('data-example="sin(x)"', index)
        self.assertIn('data-example="cos(x)"', index)
        self.assertIn('data-example="tan(x)"', index)
        self.assertIn('data-example="ctan(x)"', index)
        self.assertIn(
            "grid-template-columns: auto 190px minmax(0, 1fr) auto",
            styles,
        )
        self.assertIn(
            "return [-halfWidth, halfHeight, halfWidth, -halfHeight]",
            app,
        )
        self.assertIn("const labelText = `(${xText},${yText})`;", app)
        self.assertIn("const targetFormula = activeFormulaField", app)
        self.assertGreater(
            index.index('id="draw"'),
            index.index('id="formula2"'),
        )
        self.assertLess(index.index("函数绘图器"), index.index('id="auto-range"'))
        self.assertLess(index.index('id="auto-range"'), index.index('id="formula1"'))
        self.assertLess(index.index('id="formula1"'), index.index('id="draw"'))
        self.assertNotIn("/api/plot", app)
        self.assertTrue((web_root / "vendor" / "mathlive" / "LICENSE.txt").is_file())
        self.assertTrue((web_root / "vendor" / "mathjs" / "LICENSE").is_file())
        self.assertTrue(
            (web_root / "vendor" / "jsxgraph" / "LICENSE.MIT").is_file()
        )


if __name__ == "__main__":
    unittest.main()
