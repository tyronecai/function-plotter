# Function Plotter

为了帮助小朋友理解二次函数长什么样，做了一个使用 Python 开发的交互式函数绘图工具，支持一次函数、二次函数、
三次函数和简单分式函数。 全部代码基于Codex Cli + DS-4.1-Flash 完成。

输入 `y=x^3-3x+1`、`y=1/x` 等表达式，即可绘制函数图像，并自动标注
与 x 轴、y 轴的交点、二次函数顶点、对称轴和竖直渐近线。

浏览器界面使用 SVG 矢量渲染，在高分辨率屏幕上仍然清晰；命令行模式支持
导出高清 PNG、SVG 和 PDF 图片。项目使用 Python、SymPy、NumPy 和
Matplotlib 构建。

![Function Plotter 示例](function_plot.svg)

## 安装

```bash
python3 -m pip install -r requirements.txt
```

## 交互式使用

```bash
python3 function_plotter.py
```

程序会启动一个仅监听本机的绘图服务，并在浏览器中打开交互页面。
浏览器直接显示 SVG 矢量图像，因此在高分屏显示器上曲线、文字和刻度也会保持清晰。
页面关闭后，在终端按 `Ctrl+C` 停止本地服务。

界面支持：

- 一次函数、二次函数、三次函数和简单分式函数
- 自动选择合适的 x 范围，也可以手动输入范围
- 交点以实心圆点直接绘制在 x 轴或 y 轴上，并在点旁标出坐标
- 二次函数的顶点、对称轴，以及分式函数的竖直渐近线
- 命令行模式可保存 300 DPI 的 PNG/JPEG，或 SVG/PDF 矢量图

浏览器页面中的“保存 SVG”按钮可以直接下载当前矢量图。

也可以预先填入表达式：

```bash
python3 function_plotter.py "y=2x+1"
python3 function_plotter.py "y=x^3-3x+1"
python3 function_plotter.py "y=1/x"
```

## 命令行保存图片

指定 `--save` 后会使用命令行模式，不会打开交互窗口：

```bash
python3 function_plotter.py "y=x^2-2x-3" --save parabola.png --no-show
python3 function_plotter.py "y=1/x" --save reciprocal.png --no-show
python3 function_plotter.py "y=x^2-3x+2" --xmin -5 --xmax 5 --save quadratic.png
```

`--no-show` 表示保存图片但不打开 Matplotlib 绘图窗口。

如果确实需要使用旧的 Tkinter 窗口，可以运行：

```bash
python3 function_plotter.py --tk
```

旧窗口在部分 macOS Retina 屏幕上可能略模糊，默认的浏览器 SVG 模式没有这个问题。

支持的输入示例：

```text
y=2x+3
f(x)=3x-1
y=x^2
y=x^2-4
y=-2x^2+4x+1
y=(x+1)(x-3)
y=x^3-3x+1
y=x^3-x
y=1/x
y=(x+1)/(x-2)
```

`2x`、`2(x+1)`、`x²` 和 `x^2` 都可以识别。等号可以省略，直接输入
`x^2-2x+1` 也可以。整式和分式的分子、分母最高支持三次多项式。

## License

This project is licensed under the Apache License 2.0.
See [LICENSE](LICENSE) for the full license text.
