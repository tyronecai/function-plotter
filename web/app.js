(() => {
  "use strict";

  const COLORS = ["#1769c2", "#d1495b"];
  const COLOR_NAMES = ["蓝色", "红色"];
  const DEFAULT_X_RANGE = [-10, 10];
  const ALLOWED_FUNCTIONS = new Set(["sin", "cos", "tan", "cot"]);

  const formulaFields = [
    document.getElementById("formula1"),
    document.getElementById("formula2"),
  ];
  const drawButton = document.getElementById("draw");
  const mathKeyboardButton = document.getElementById("math-keyboard");
  const autoRangeInput = document.getElementById("auto-range");
  const xminInput = document.getElementById("xmin");
  const xmaxInput = document.getElementById("xmax");
  const statusBox = document.getElementById("status");
  const coordinateBox = document.getElementById("coordinate");
  const boardContainer = document.getElementById("board");
  const zoomInButton = document.getElementById("zoom-in");
  const zoomOutButton = document.getElementById("zoom-out");
  const zoomFitButton = document.getElementById("zoom-fit");
  const saveSvgButton = document.getElementById("save-svg");

  let board = null;
  let plottedObjects = [];
  let coordinateObjects = [];
  let activeFormulaField = formulaFields[0];
  let currentRange = [...DEFAULT_X_RANGE];
  let pointerStart = null;
  let tickUpdateFrame = 0;
  let resizeFrame = 0;

  function setStatus(message, isError = false) {
    statusBox.textContent = message;
    statusBox.classList.toggle("error", isError);
  }

  function setCoordinate(message) {
    coordinateBox.textContent = message;
  }

  function setAutoRangeState() {
    const disabled = autoRangeInput.checked;
    xminInput.disabled = disabled;
    xmaxInput.disabled = disabled;
  }

  function normalizeExpression(value) {
    return value
      .replaceAll("−", "-")
      .replaceAll("–", "-")
      .replaceAll("—", "-")
      .replaceAll("×", "*")
      .replaceAll("÷", "/")
      .replaceAll("²", "^2")
      .replaceAll("³", "^3")
      .replaceAll("**", "^")
      .replace(/\s+/g, "")
      .replace(/^(?:y|f\(x\))=/i, "")
      .replace(/\\operatorname\{([a-z]+)\}/gi, "$1")
      .replace(/\\(sin|cos|tan|cot|ctan|cotan|ctg)/gi, "$1")
      .replace(/(?:ctan|cotan|ctg)(?=\()/gi, "cot")
      .toLowerCase();
  }

  function toRealNumber(value) {
    if (typeof value === "number") return Number.isFinite(value) ? value : NaN;
    if (
      value &&
      typeof value.re === "number" &&
      typeof value.im === "number" &&
      Math.abs(value.im) < 1e-12
    ) {
      return Number.isFinite(value.re) ? value.re : NaN;
    }
    return NaN;
  }

  function parseFormula(field, index) {
    const ascii = field.getValue("ascii-math");
    const expression = normalizeExpression(ascii);
    if (!expression) return null;
    if (!/^[0-9a-z+\-*/^().]+$/.test(expression)) {
      throw new Error(
        `函数 ${index + 1} 只支持 x、sin、cos、tan、cot（或 ctan）以及数字、括号和 + - * / ^。`
      );
    }

    let node;
    try {
      node = window.math.parse(expression);
    } catch (error) {
      throw new Error(`函数 ${index + 1} 公式格式不正确：${error.message}`);
    }

    const validateNode = child => {
      if (child.isFunctionNode) {
        if (
          !child.fn?.isSymbolNode ||
          !ALLOWED_FUNCTIONS.has(child.fn.name)
        ) {
          throw new Error(
            `函数 ${index + 1} 只支持 sin、cos、tan、cot（或 ctan）。`
          );
        }
        if (child.args.length !== 1) {
          throw new Error(`函数 ${index + 1} 中的三角函数只能接受一个自变量。`);
        }
        validateNode(child.args[0]);
        return;
      }
      if (child.isSymbolNode) {
        if (child.name !== "x") {
          throw new Error(`函数 ${index + 1} 里只能使用变量 x。`);
        }
        return;
      }
      if (child.isConstantNode) return;
      if (child.isOperatorNode) {
        child.args.forEach(validateNode);
        return;
      }
      if (child.isParenthesisNode) {
        validateNode(child.content);
        return;
      }
      throw new Error(
        `函数 ${index + 1} 只支持 x、sin、cos、tan、cot（或 ctan）以及基本四则运算。`
      );
    };
    validateNode(node);

    const compiled = node.compile();
    const evaluate = x => {
      try {
        return toRealNumber(compiled.evaluate({x}));
      } catch (_error) {
        return NaN;
      }
    };
    let derivativeEvaluate = () => NaN;
    try {
      const derivative = window.math.derivative(node, "x").compile();
      derivativeEvaluate = x => {
        try {
          return toRealNumber(derivative.evaluate({x}));
        } catch (_error) {
          return NaN;
        }
      };
    } catch (_error) {
      // Numerical critical-point detection is skipped if differentiation fails.
    }
    const probeValues = [-2, -0.5, 0.5, 2].map(evaluate);
    if (!probeValues.some(Number.isFinite)) {
      throw new Error(`函数 ${index + 1} 在当前范围内没有可绘制的值。`);
    }

    return {
      index,
      expression,
      latex: field.getValue("latex"),
      evaluate,
      derivativeEvaluate,
    };
  }

  function readFunctions() {
    const functions = [];
    formulaFields.forEach((field, index) => {
      const parsed = parseFormula(field, index);
      if (parsed) functions.push(parsed);
    });
    if (!functions.length) throw new Error("请至少输入一个函数。");
    return functions;
  }

  function findRoots(evaluate, xmin, xmax) {
    const roots = [];
    const samples = 900;
    let previousX = xmin;
    let previousY = evaluate(previousX);

    for (let index = 1; index <= samples; index += 1) {
      const x = xmin + (xmax - xmin) * index / samples;
      const y = evaluate(x);
      if (Number.isFinite(y) && Math.abs(y) < 1e-8) {
        if (!roots.some(root => Math.abs(root - x) < 1e-5)) roots.push(x);
      }
      if (
        Number.isFinite(previousY) &&
        Number.isFinite(y) &&
        Math.sign(previousY) !== Math.sign(y) &&
        Math.max(Math.abs(previousY), Math.abs(y)) < 50
      ) {
        let left = previousX;
        let right = x;
        let leftY = previousY;
        let root = null;
        for (let iteration = 0; iteration < 45; iteration += 1) {
          const middle = (left + right) / 2;
          const middleY = evaluate(middle);
          if (!Number.isFinite(middleY) || Math.abs(middleY) > 100) break;
          if (Math.abs(middleY) < 1e-9) {
            root = middle;
            break;
          }
          if (right - left < 1e-10) {
            root = (left + right) / 2;
            break;
          }
          if (Math.sign(leftY) !== Math.sign(middleY)) right = middle;
          else {
            left = middle;
            leftY = middleY;
          }
        }
        if (root !== null) {
          roots.push(root);
        }
      }
      previousX = x;
      previousY = y;
    }
    return [...new Set(
      roots
        .filter(Number.isFinite)
        .sort((left, right) => left - right)
        .map(root => Number(root.toPrecision(10)))
    )];
  }

  function findCriticalPoints(fn, xmin, xmax) {
    const criticalRoots = findRoots(
      fn.derivativeEvaluate,
      xmin,
      xmax
    );
    const width = xmax - xmin;
    const margin = width * 0.002;
    const step = Math.max(width / 2000, 1e-7);
    const points = [];

    for (const x of criticalRoots) {
      if (x <= xmin + margin || x >= xmax - margin) continue;
      const y = fn.evaluate(x);
      const left = fn.evaluate(x - step);
      const right = fn.evaluate(x + step);
      if (![y, left, right].every(Number.isFinite)) continue;

      let kind = null;
      if (y <= left && y <= right && (y < left || y < right)) {
        kind = "minimum";
      } else if (y >= left && y >= right && (y > left || y > right)) {
        kind = "maximum";
      }
      if (kind) points.push({x, y, kind});
    }
    return points;
  }

  function analyzeFunction(fn, xmin, xmax) {
    const features = new Map();
    const keyValue = value => Math.abs(value) < 5e-6 ? 0 : value;
    const addFeature = (x, y, label, placement = "below") => {
      const key = `${keyValue(x).toFixed(5)}:${keyValue(y).toFixed(5)}`;
      if (!features.has(key)) {
        features.set(key, {
          x: keyValue(x),
          y: keyValue(y),
          labels: [],
          placement,
        });
      }
      const feature = features.get(key);
      if (!feature.labels.includes(label)) feature.labels.push(label);
      if (label === "最高点") feature.placement = "above";
      if (label === "最低点") feature.placement = "below";
    };

    for (const root of findRoots(fn.evaluate, xmin, xmax)) {
      addFeature(root, 0, "x 轴交点", "below");
    }

    for (const point of findCriticalPoints(fn, xmin, xmax)) {
      const label = point.kind === "minimum" ? "最低点" : "最高点";
      if (Math.abs(point.y) < 1e-7) {
        addFeature(point.x, 0, "x 轴交点", "below");
      }
      addFeature(
        point.x,
        point.y,
        label,
        point.kind === "minimum" ? "below" : "above"
      );
    }

    if (xmin <= 0 && xmax >= 0) {
      const yIntercept = fn.evaluate(0);
      if (Number.isFinite(yIntercept)) {
        addFeature(0, yIntercept, "y 轴交点", "right");
      }
    }

    return [...features.values()]
      .sort((left, right) => left.x - right.x);
  }

  function suggestXRange(functions) {
    const roots = functions.flatMap(fn =>
      findRoots(fn.evaluate, ...DEFAULT_X_RANGE)
    );
    if (!roots.length) return [...DEFAULT_X_RANGE];
    const low = Math.min(...roots);
    const high = Math.max(...roots);
    const center = (low + high) / 2;
    const halfWidth = Math.max(5, (high - low) / 2 + 2.5);
    return [center - halfWidth, center + halfWidth];
  }

  function chooseRange(functions) {
    if (autoRangeInput.checked) {
      const range = suggestXRange(functions);
      xminInput.value = formatNumber(range[0], 4);
      xmaxInput.value = formatNumber(range[1], 4);
      return range;
    }
    const xmin = Number(xminInput.value);
    const xmax = Number(xmaxInput.value);
    if (!Number.isFinite(xmin) || !Number.isFinite(xmax) || xmin >= xmax) {
      throw new Error("x 范围无效，最小值必须小于最大值。");
    }
    return [xmin, xmax];
  }

  function formatNumber(value, digits = 3) {
    const rounded = Number(value.toFixed(digits));
    return String(Object.is(rounded, -0) ? 0 : rounded);
  }

  function centeredBoundingBox(range) {
    const aspect = Math.max(
      0.25,
      board.canvasWidth / Math.max(1, board.canvasHeight)
    );
    const halfWidth = Math.max(
      0.5,
      Math.abs(range[0]),
      Math.abs(range[1])
    );
    const halfHeight = halfWidth / aspect;
    return [-halfWidth, halfHeight, halfWidth, -halfHeight];
  }

  function fittedHalfWidth(analyses, requestedRange) {
    const aspect = Math.max(
      0.25,
      board.canvasWidth / Math.max(1, board.canvasHeight)
    );
    const rangeHalf = Math.max(
      Math.abs(requestedRange[0]),
      Math.abs(requestedRange[1])
    );
    let maximumFeatureX = 0;
    let maximumFeatureY = 0;

    for (const features of analyses) {
      for (const feature of features) {
        maximumFeatureX = Math.max(maximumFeatureX, Math.abs(feature.x));
        maximumFeatureY = Math.max(maximumFeatureY, Math.abs(feature.y));
      }
    }

    const featureHalfX = maximumFeatureX + 1.5;
    const featureHalfY = Math.max(2.5, maximumFeatureY + 1);
    return Math.max(5, rangeHalf, featureHalfX, featureHalfY * aspect);
  }

  function createBoard() {
    board = JXG.JSXGraph.initBoard("board", {
      boundingbox: [-10, 6, 10, -6],
      axis: true,
      grid: {
        strokeColor: "#cfdae1",
        strokeWidth: 1,
        dash: 2,
      },
      keepaspectratio: true,
      shownavigation: false,
      showcopyright: false,
      keyboard: {enabled: false},
      zoom: {
        enabled: true,
        wheel: true,
        needShift: false,
        factorx: 1.25,
        factory: 1.25,
        center: "auto",
        min: 0.05,
        max: 200,
      },
      pan: {
        enabled: true,
        needShift: false,
      },
      defaultAxes: {
        x: {
          strokeColor: "#173f5f",
          strokeWidth: 1.6,
          ticks: {
            insertTicks: false,
            ticksDistance: 1,
            minorTicks: 0,
            drawZero: false,
            strokeColor: "#31566f",
            strokeOpacity: 0.9,
            majorHeight: 7,
            label: {fontSize: 12},
          },
        },
        y: {
          strokeColor: "#173f5f",
          strokeWidth: 1.6,
          ticks: {
            insertTicks: false,
            ticksDistance: 1,
            minorTicks: 0,
            drawZero: true,
            strokeColor: "#31566f",
            strokeOpacity: 0.9,
            majorHeight: 7,
            label: {fontSize: 12},
          },
        },
      },
    });

    board.on("boundingbox", scheduleIntegerTicks);
    boardContainer.addEventListener("pointerdown", event => {
      pointerStart = {x: event.clientX, y: event.clientY};
    }, {capture: true});
    boardContainer.addEventListener("pointerup", event => {
      if (!pointerStart) return;
      const moved = Math.hypot(
        event.clientX - pointerStart.x,
        event.clientY - pointerStart.y
      );
      pointerStart = null;
      if (moved > 4) return;
      const coordinates = board.getUsrCoordsOfMouse(event);
      if (!coordinates || coordinates.length < 2) return;
      const x = coordinates.length >= 3 ? coordinates[1] : coordinates[0];
      const y = coordinates.length >= 3 ? coordinates[2] : coordinates[1];
      showCoordinate(x, y);
    }, {capture: true});
    scheduleIntegerTicks();
  }

  function niceIntegerStep(span) {
    const rough = span / 22;
    if (rough <= 1) return 1;
    if (rough <= 2) return 2;
    if (rough <= 5) return 5;
    const power = 10 ** Math.floor(Math.log10(rough));
    for (const multiplier of [1, 2, 5, 10]) {
      const candidate = multiplier * power;
      if (candidate >= rough) return candidate;
    }
    return 10 * power;
  }

  function scheduleIntegerTicks() {
    if (tickUpdateFrame) return;
    tickUpdateFrame = requestAnimationFrame(() => {
      tickUpdateFrame = 0;
      updateIntegerTicks();
    });
  }

  function updateIntegerTicks() {
    if (!board) return;
    const boundingBox = board.getBoundingBox();
    const xStep = niceIntegerStep(Math.abs(boundingBox[2] - boundingBox[0]));
    const yStep = niceIntegerStep(Math.abs(boundingBox[1] - boundingBox[3]));

    for (const [axis, step] of [
      [board.defaultAxes.x, xStep],
      [board.defaultAxes.y, yStep],
    ]) {
      if (!axis?.ticks?.[0]) continue;
      axis.ticks[0].setAttribute({
        insertTicks: false,
        ticksDistance: step,
        minorTicks: 0,
      });
      axis.ticks[0].update();
    }
    if (board.grids?.[0]) {
      board.grids[0].setAttribute({
        gridX: xStep,
        gridY: yStep,
        strokeColor: "#cfdae1",
        strokeWidth: 1,
        dash: 2,
      });
      board.grids[0].update();
    }
  }

  function clearObjects(objects) {
    if (!board) return;
    for (const object of objects) {
      try {
        board.removeObject(object);
      } catch (_error) {
        // The object may already have been removed by JSXGraph.
      }
    }
  }

  function clearCoordinate() {
    clearObjects(coordinateObjects);
    coordinateObjects = [];
    setCoordinate("点击图像显示坐标");
  }

  function showCoordinate(x, y) {
    if (!board) return;
    clearObjects(coordinateObjects);
    const boundingBox = board.getBoundingBox();
    const xText = formatNumber(x, 3);
    const yText = formatNumber(y, 3);
    const labelText = `(${xText},${yText})`;
    const marker = board.create("point", [x, y], {
      fixed: true,
      name: "",
      size: 4,
      color: "#0f4f92",
      fillColor: "#1769c2",
      strokeColor: "#ffffff",
      strokeWidth: 2,
      highlight: false,
    });
    const label = board.create("text", [
      x + (boundingBox[2] - boundingBox[0]) * 0.015,
      y + (boundingBox[1] - boundingBox[3]) * 0.04,
      labelText,
    ], {
      fixed: true,
      fontSize: 13,
      color: "#114f92",
      strokeColor: "#ffffff",
      strokeWidth: 4,
      anchorX: "left",
      anchorY: "bottom",
      highlight: false,
    });
    coordinateObjects = [marker, label];
    setCoordinate(labelText);
    board.update();
  }

  function createAutomaticFeatureObjects(fn, features) {
    if (!features.length) return [];
    const unitX = Math.max(Math.abs(board.unitX), 1e-9);
    const unitY = Math.max(Math.abs(board.unitY), 1e-9);
    const color = COLORS[fn.index];
    const objects = [];

    features.forEach((feature, index) => {
      const xText = formatNumber(feature.x, 3);
      const yText = formatNumber(feature.y, 3);
      const labelText = `(${xText},${yText})`;
      let labelX = feature.x;
      let labelY = feature.y;
      let anchorX = "middle";
      let anchorY = "top";
      const labelGapPixels = 5;

      if (feature.placement === "above") {
        labelY += (labelGapPixels + (index % 2) * 3) / unitY;
        anchorY = "bottom";
      } else if (feature.placement === "right") {
        labelX += labelGapPixels / unitX;
        anchorX = "left";
        anchorY = "middle";
        if (Math.abs(feature.y) * unitY < 12) {
          labelY += 12 / unitY;
          anchorY = "bottom";
        }
      } else {
        labelY -= (labelGapPixels + (index % 2) * 3) / unitY;
      }

      if (anchorX === "middle") {
        const distanceToYAxis = Math.abs(feature.x) * unitX;
        if (distanceToYAxis < 30) {
          const direction = feature.x < 0 ? -1 : 1;
          labelX += direction * (36 - distanceToYAxis) / unitX;
          anchorX = direction > 0 ? "left" : "right";
        }
      }

      objects.push(
        board.create("point", [feature.x, feature.y], {
          fixed: true,
          name: "",
          size: 3,
          color,
          fillColor: color,
          strokeColor: "#ffffff",
          strokeWidth: 1.5,
          highlight: false,
        }),
        board.create("text", [labelX, labelY, labelText], {
          fixed: true,
          fontSize: 11,
          color,
          strokeColor: "#ffffff",
          strokeWidth: 4,
          anchorX,
          anchorY,
          highlight: false,
        })
      );
    });
    return objects;
  }

  function renderPlot() {
    if (!board) return;
    try {
      setStatus("正在解析公式…");
      const functions = readFunctions();
      const requestedRange = chooseRange(functions);
      const analyses = functions.map(fn =>
        analyzeFunction(fn, requestedRange[0], requestedRange[1])
      );
      const halfWidth = fittedHalfWidth(analyses, requestedRange);
      currentRange = [-halfWidth, halfWidth];
      xminInput.value = formatNumber(-halfWidth, 4);
      xmaxInput.value = formatNumber(halfWidth, 4);

      board.suspendUpdate();
      clearObjects(plottedObjects);
      clearCoordinate();
      plottedObjects = [];
      board.setBoundingBox(
        centeredBoundingBox(currentRange),
        true,
        "reset"
      );

      functions.forEach((fn, index) => {
        plottedObjects.push(
          board.create("functiongraph", [fn.evaluate], {
            strokeColor: COLORS[fn.index],
            strokeWidth: 3,
            highlight: false,
            fixed: true,
          })
        );
        plottedObjects.push(
          ...createAutomaticFeatureObjects(
            fn,
            analyses[index]
          )
        );
      });
      board.unsuspendUpdate();
      scheduleIntegerTicks();
      const names = functions
        .map(fn => `${COLOR_NAMES[fn.index]} f${fn.index + 1}`)
        .join("、");
      setStatus(`已绘制 ${names}；滚轮缩放，拖动平移`);
    } catch (error) {
      setStatus(error.message, true);
    }
  }

  function zoomBoard(direction) {
    if (!board) return;
    if (direction > 0) board.zoomIn();
    else board.zoomOut();
    scheduleIntegerTicks();
  }

  function fitBoard() {
    if (!board) return;
    board.setBoundingBox(centeredBoundingBox(currentRange), true, "reset");
    scheduleIntegerTicks();
  }

  function saveSvg() {
    if (!board?.renderer?.svgRoot) return;
    const svg = board.renderer.svgRoot.cloneNode(true);
    svg.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const source = new XMLSerializer().serializeToString(svg);
    const blob = new Blob([source], {type: "image/svg+xml"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "function_plot.svg";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  async function initialize() {
    await customElements.whenDefined("math-field");
    formulaFields.forEach(field => {
      field.smartFence = true;
      field.mathVirtualKeyboardPolicy = "manual";
      const activateField = () => {
        activeFormulaField = field;
      };
      field.addEventListener("focus", activateField);
      field.addEventListener("focusin", activateField);
      field.addEventListener("pointerdown", activateField, {capture: true});
      field.addEventListener("click", activateField);
    });
    document.addEventListener("selectionchange", () => {
      const focusedField = formulaFields.find(field =>
        field.matches(":focus-within")
      );
      if (focusedField) activeFormulaField = focusedField;
    });

    const params = new URLSearchParams(location.search);
    const initial = params.get("expr");
    const initialSecond = params.get("expr2");
    if (initial) formulaFields[0].value = initial.replace(/^y=/i, "");
    if (initialSecond) formulaFields[1].value = initialSecond.replace(/^y=/i, "");

    createBoard();
    setAutoRangeState();
    renderPlot();
  }

  drawButton.addEventListener("click", renderPlot);
  mathKeyboardButton.addEventListener("click", () => {
    if (!activeFormulaField) return;
    activeFormulaField.focus();
    activeFormulaField.executeCommand("toggleVirtualKeyboard");
  });
  autoRangeInput.addEventListener("change", setAutoRangeState);
  xminInput.addEventListener("keydown", event => {
    if (event.key === "Enter") renderPlot();
  });
  xmaxInput.addEventListener("keydown", event => {
    if (event.key === "Enter") renderPlot();
  });
  zoomInButton.addEventListener("click", () => zoomBoard(1));
  zoomOutButton.addEventListener("click", () => zoomBoard(-1));
  zoomFitButton.addEventListener("click", fitBoard);
  saveSvgButton.addEventListener("click", saveSvg);

  document.querySelectorAll("[data-example]").forEach(button => {
    button.addEventListener("click", () => {
      const targetFormula = activeFormulaField || formulaFields[0];
      const targetIndex = formulaFields.indexOf(targetFormula);
      targetFormula.value = button.dataset.example;
      if (button.dataset.example2) {
        const otherFormula = formulaFields[1 - targetIndex];
        otherFormula.value = button.dataset.example2;
      }
      targetFormula.focus();
      renderPlot();
    });
  });

  const resizeObserver = new ResizeObserver(() => {
    if (!board || resizeFrame) return;
    resizeFrame = requestAnimationFrame(() => {
      resizeFrame = 0;
      if (!boardContainer.clientWidth || !boardContainer.clientHeight) return;
      board.resizeContainer(
        boardContainer.clientWidth,
        boardContainer.clientHeight,
        true
      );
      scheduleIntegerTicks();
    });
  });
  resizeObserver.observe(boardContainer);

  initialize().catch(error => {
    setStatus(`绘图引擎初始化失败：${error.message}`, true);
  });
})();
