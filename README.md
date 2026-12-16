# 函数绘图器

小朋友二次函数学的不好，所以做了这个运行在浏览器中的交互式函数绘图工具，帮助他直观的看到各种函数在几何上的差异。公式输入、解析、计算和绘图全部由
JavaScript 在本地完成，支持一次函数、二次函数、三次函数、简单分式函数和常见三角函数。

## 使用

直接启动本地页面：

```bash
python3 function_plotter.py
```

也可以直接用浏览器打开 `web/index.html`。所有前端依赖均已放在
`web/vendor` 中，不需要联网或 CDN。

预先填入公式：

```bash
python3 function_plotter.py "y=x^2-3x+2"
python3 function_plotter.py "y=x^2-3x+2" "y=2x-1"
```

## 最终功能

### 公式输入

- 使用 MathLive 数学公式编辑器，支持外部“数学键盘”。
- 支持两个函数，第二个函数可以留空。
- 支持隐式乘法，例如 `2x`、`2(x+1)`、`(x+1)(x-2)`。
- 支持 `x^2`、`x²` 和简单分式，例如 `1/x`。
- 支持 `sin(x)`、`cos(x)`、`tan(x)`、`cot(x)`，也接受 `ctan(x)` 或 `cotan(x)` 写法。
- 示例按钮会根据当前聚焦的公式框填入内容。

### 页面布局

- 标题、自动范围、公式输入和绘制按钮位于同一顶部工具栏。
- “函数绘图器”标题包含简短说明和所用 JavaScript 组件名称。
- 标题区域和整体公式输入区域使用独立圆角框。
- 公式输入区域会随页面宽度自适应，其他控件保持固定尺寸。
- “绘制图像”按钮紧邻公式输入框右侧。

### 绘图规则

- x 轴和 y 轴使用相同的单位比例。
- 每次绘制都以原点为中心，并根据关键点自动调整缩放。
- 坐标轴使用整数刻度，不显示 `2.5` 等小数刻度。
- 网格线为浅色虚线，坐标轴为深蓝色实线并使用短刻度。
- 自动标记最低点、最高点和坐标轴交点。
- 自动标记只显示坐标，例如 `(-1,3)`，不显示“交点”“最高点”等文字。
- 正切和余切函数会在渐近线处自动断开，不连接错误的竖线。
- 坐标文字紧贴对应圆点，同时避开坐标轴和曲线。
- 点击绘图区显示鼠标位置的 `(x,y)` 坐标。

### 交互

- 鼠标滚轮缩放、拖动平移。
- 支持放大、缩小和恢复适应范围。
- SVG 矢量缩放，放大后曲线、刻度和文字保持清晰。
- 可保存当前 SVG。

## 支持的公式

```text
2x+3
3x-1
x^2
x^2-4
-2x^2+4x+1
(x+1)(x-3)
x^3-3x+1
x^3-x
1/x
(x+1)/(x-2)
sin(x)
cos(x)
tan(x)
cot(x)
ctan(x)
```

等号可以省略。整式最高支持三次；分式的分子和分母最高支持三次多项式；
三角函数支持 `sin`、`cos`、`tan`、`cot`，其中余切也可写成 `ctan` 或 `cotan`。

## 命令行导出

命令行模式继续使用 Python 和 Matplotlib，可导出 PNG、JPEG、SVG 或 PDF：

```bash
python3 function_plotter.py "y=x^2-3x+2" --save parabola.png --no-show
python3 function_plotter.py "y=1/x" --save reciprocal.png --no-show
python3 function_plotter.py "y=sin(x)" --save sine.png --no-show
python3 function_plotter.py "y=tan(x)" "y=ctan(x)" --save tangent.png --no-show
python3 function_plotter.py "y=x^2-3x+2" "y=2x-1" --save compare.png --no-show
```

安装 Python 依赖：

```bash
python3 -m pip install -r requirements.txt
```

## 测试

```bash
python3 -m unittest discover -s tests -v
```

## 浏览器端依赖

| 组件 | 用途 | 许可证 |
| --- | --- | --- |
| [MathLive](https://github.com/arnog/mathlive) | 数学公式编辑 | MIT |
| [math.js](https://github.com/josdejong/mathjs) | 公式解析和计算 | Apache-2.0 |
| [JSXGraph](https://github.com/jsxgraph/jsxgraph) | SVG 交互绘图 | MIT |

许可证原文位于 `web/vendor` 对应目录。

## License

本项目使用 Apache License 2.0，详情见 `LICENSE`。
