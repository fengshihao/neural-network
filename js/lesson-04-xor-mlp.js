(function () {
  const {
    plateauAfterStep,
    drawCartesianGrid,
    resizeLossCanvas,
    drawLossHistory,
    lineSearchVectorStep,
    PLATEAU_PATIENCE
  } = window.NNLesson;

  const canvas = document.getElementById("plot");
  const ctx = canvas.getContext("2d");
  const lossCanvas = document.getElementById("lossPlot");
  const lossCtx = lossCanvas.getContext("2d");
  const netCanvas = document.getElementById("netViz");
  const netCtx = netCanvas.getContext("2d");

  const lrRange = document.getElementById("lrRange");
  const speedRange = document.getElementById("speedRange");
  const lrValue = document.getElementById("lrValue");
  const speedValue = document.getElementById("speedValue");
  const lossValue = document.getElementById("lossValue");
  const accValue = document.getElementById("accValue");
  const stepCountEl = document.getElementById("stepCount");
  const gradNormEl = document.getElementById("gradNorm");
  const weightLine = document.getElementById("weightLine");
  const earlyStopText = document.getElementById("earlyStopText");
  const trainToggle = document.getElementById("trainToggle");
  const stepBtn = document.getElementById("stepBtn");
  const clearLossBtn = document.getElementById("clearLossBtn");
  const regenBtn = document.getElementById("regenBtn");
  const resetWBtn = document.getElementById("resetWBtn");

  /** 与第三课一致的世界坐标，四类中心放在四个象限近似 XOR。 */
  const world = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
  const points = [];
  const lossHistory = [];
  const MAX_LOSS_POINTS = 400;

  const N_PARAMS = 9;
  let weights = new Array(N_PARAMS).fill(0);
  /** 上一步训练后各参数的增量，用于网络图高亮变化。 */
  const weightDelta = new Array(N_PARAMS).fill(0);
  let training = false;
  let rafId = 0;
  let trainSteps = 0;
  let lastGrad = null;
  let plateauCount = 0;
  let stoppedByPlateau = false;

  const worldToCanvas = window.NNLesson.makeWorldToCanvas(world, canvas);

  const NET_DESIGN_W = 620;
  const NET_DESIGN_H = 240;

  function resizeNetCanvas() {
    const rect = netCanvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const nw = Math.max(200, Math.floor(rect.width * dpr));
    const nh = Math.floor(240 * dpr);
    if (netCanvas.width !== nw || netCanvas.height !== nh) {
      netCanvas.width = nw;
      netCanvas.height = nh;
    }
  }

  function zeroWeightDelta() {
    for (let i = 0; i < N_PARAMS; i++) weightDelta[i] = 0;
  }

  /**
   * 绘制 2-2-1 MLP：输入 (x,y)、隐层 (tanh×2)、输出 (σ)。
   * 连线粗细 ~ |权重|；颜色区分正负；亮度反映上一步 |Δw|。
   */
  function drawNetwork(theta, delta) {
    const w = netCanvas.width;
    const h = netCanvas.height;
    const sx = w / NET_DESIGN_W;
    const sy = h / NET_DESIGN_H;
    const s = Math.min(sx, sy);
    const rNode = 19 * s;

    const nx = 78;
    const ny0 = 88;
    const ny1 = 158;
    const hx = 308;
    const hy0 = 72;
    const hy1 = 174;
    const ox = 538;
    const oy = 123;

    function clipEdge(ax, ay, bx, by, ra, rb) {
      const dx = bx - ax;
      const dy = by - ay;
      const len = Math.hypot(dx, dy) || 1;
      const ux = dx / len;
      const uy = dy / len;
      return {
        x1: ax + ux * ra,
        y1: ay + uy * ra,
        x2: bx - ux * rb,
        y2: by - uy * rb
      };
    }

    function drawEdge(ax, ay, bx, by, wi) {
      const ew = theta[wi];
      const ed = delta[wi];
      const axs = ax * sx;
      const ays = ay * sy;
      const bxs = bx * sx;
      const bys = by * sy;
      const { x1, y1, x2, y2 } = clipEdge(axs, ays, bxs, bys, rNode, rNode);
      const absW = Math.abs(ew);
      const baseLW = 0.85 + 2.1 * Math.min(absW, 2.5);
      const pulse = Math.min(2.6, Math.abs(ed) * 28);
      const lw = Math.min(6.5, (baseLW + pulse) * Math.sqrt(sx * sy));
      const alphaE = 0.4 + 0.52 * Math.min(1, pulse / 2.4);
      netCtx.beginPath();
      netCtx.moveTo(x1, y1);
      netCtx.lineTo(x2, y2);
      netCtx.strokeStyle =
        ew >= 0 ? `rgba(34,211,238,${alphaE})` : `rgba(249,115,22,${alphaE})`;
      netCtx.lineWidth = lw;
      netCtx.lineCap = "round";
      netCtx.stroke();
    }

    function drawNeuron(cx, cy, mainLabel, subLabel, biasText) {
      const cxs = cx * sx;
      const cys = cy * sy;
      netCtx.beginPath();
      netCtx.arc(cxs, cys, rNode, 0, Math.PI * 2);
      netCtx.fillStyle = "#1e293b";
      netCtx.fill();
      netCtx.strokeStyle = "#475569";
      netCtx.lineWidth = Math.max(1, 1.4 * s);
      netCtx.stroke();
      netCtx.textAlign = "center";
      netCtx.fillStyle = "#e2e8f0";
      netCtx.font = `600 ${Math.round(13 * s)}px system-ui,sans-serif`;
      netCtx.textBaseline = "middle";
      const dyMain = subLabel ? -5 * sy : 0;
      netCtx.fillText(mainLabel, cxs, cys + dyMain);
      if (subLabel) {
        netCtx.fillStyle = "#94a3b8";
        netCtx.font = `${Math.round(10 * s)}px system-ui,sans-serif`;
        netCtx.fillText(subLabel, cxs, cys + 7 * sy);
      }
      if (biasText) {
        netCtx.fillStyle = "#64748b";
        netCtx.font = `${Math.round(9 * s)}px ui-monospace,monospace`;
        netCtx.fillText(biasText, cxs, cys + (subLabel ? 20 * sy : 14 * sy));
      }
    }

    netCtx.setTransform(1, 0, 0, 1, 0, 0);
    netCtx.clearRect(0, 0, w, h);
    netCtx.fillStyle = "#0b1220";
    netCtx.fillRect(0, 0, w, h);
    netCtx.strokeStyle = "#273449";
    netCtx.strokeRect(0.5, 0.5, w - 1, h - 1);

    netCtx.fillStyle = "#64748b";
    netCtx.font = `${Math.round(11 * s)}px system-ui,sans-serif`;
    netCtx.textAlign = "center";
    netCtx.textBaseline = "alphabetic";
    netCtx.fillText("输入 (x,y)", nx * sx, 20 * sy);
    netCtx.fillText("隐层 (tanh)", hx * sx, 20 * sy);
    netCtx.fillText("输出 (σ)", ox * sx, 20 * sy);

    drawEdge(nx, ny0, hx, hy0, 0);
    drawEdge(nx, ny1, hx, hy0, 1);
    drawEdge(nx, ny0, hx, hy1, 3);
    drawEdge(nx, ny1, hx, hy1, 4);
    drawEdge(hx, hy0, ox, oy, 6);
    drawEdge(hx, hy1, ox, oy, 7);

    drawNeuron(nx, ny0, "x", null, null);
    drawNeuron(nx, ny1, "y", null, null);
    drawNeuron(hx, hy0, "h₁", "tanh", `b=${theta[2].toFixed(2)}`);
    drawNeuron(hx, hy1, "h₂", "tanh", `b=${theta[5].toFixed(2)}`);
    drawNeuron(ox, oy, "输出", "σ", `c=${theta[8].toFixed(2)}`);
  }

  function sigmoid(z) {
    if (z >= 0) {
      const ez = Math.exp(-z);
      return 1 / (1 + ez);
    }
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }

  function randomNormal(mean, std) {
    let u = 0;
    for (let i = 0; i < 12; i++) u += Math.random();
    return mean + std * (u - 6);
  }

  function randomIn(a, b) {
    return Math.random() * (b - a) + a;
  }

  /**
   * 展平参数：h_0=tanh(w00 x+w01 y+b0)，h_1=tanh(w10 x+w11 y+b1)，z=v0 h0+v1 h1+c，p=σ(z)。
   * theta = [w00,w01,b0,w10,w11,b1,v0,v1,c]
   */
  function forward(x, y, theta) {
    const w00 = theta[0];
    const w01 = theta[1];
    const b0 = theta[2];
    const w10 = theta[3];
    const w11 = theta[4];
    const b1 = theta[5];
    const v0 = theta[6];
    const v1 = theta[7];
    const c = theta[8];
    const u0 = w00 * x + w01 * y + b0;
    const h0 = Math.tanh(u0);
    const u1 = w10 * x + w11 * y + b1;
    const h1 = Math.tanh(u1);
    const z = v0 * h0 + v1 * h1 + c;
    const p = sigmoid(z);
    return { p, z, h0, h1, u0, u1 };
  }

  function forwardProb(x, y, theta) {
    return forward(x, y, theta).p;
  }

  /** 四个高斯团：(±cx,±cy)，标签为 XOR(cx 符号, cy 符号) 的 0/1。 */
  function generatePoints(nPerLobe = 36) {
    points.length = 0;
    const cx = randomIn(3.2, 5);
    const cy = randomIn(3.2, 5);
    const spread = randomIn(0.55, 0.95);
    const corners = [
      { x: cx, y: cy, cls: 0 },
      { x: cx, y: -cy, cls: 1 },
      { x: -cx, y: cy, cls: 1 },
      { x: -cx, y: -cy, cls: 0 }
    ];
    for (const cen of corners) {
      for (let i = 0; i < nPerLobe; i++) {
        let x = randomNormal(cen.x, spread);
        let y = randomNormal(cen.y, spread);
        x = window.NNLesson.clamp(x, world.minX + 0.4, world.maxX - 0.4);
        y = window.NNLesson.clamp(y, world.minY + 0.4, world.maxY - 0.4);
        points.push({ x, y, cls: cen.cls });
      }
    }
  }

  function bceLoss(theta) {
    if (!points.length) return 0;
    let sum = 0;
    for (const p of points) {
      const { p: ph } = forward(p.x, p.y, theta);
      const y = p.cls;
      const pc = Math.max(1e-12, Math.min(1 - 1e-12, ph));
      sum += -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc));
    }
    return sum / points.length;
  }

  function gradBCE(theta) {
    const g = new Array(N_PARAMS).fill(0);
    const N = points.length;
    if (!N) return g;
    for (const pt of points) {
      const { p, h0, h1 } = forward(pt.x, pt.y, theta);
      const dz = p - pt.cls;
      const t0 = 1 - h0 * h0;
      const t1 = 1 - h1 * h1;
      const du0 = dz * theta[6] * t0;
      const du1 = dz * theta[7] * t1;
      g[0] += du0 * pt.x;
      g[1] += du0 * pt.y;
      g[2] += du0;
      g[3] += du1 * pt.x;
      g[4] += du1 * pt.y;
      g[5] += du1;
      g[6] += dz * h0;
      g[7] += dz * h1;
      g[8] += dz;
    }
    for (let j = 0; j < N_PARAMS; j++) g[j] /= N;
    return g;
  }

  function vecNorm(g) {
    let s = 0;
    for (const v of g) s += v * v;
    return Math.sqrt(s);
  }

  function accuracy(theta) {
    if (!points.length) return 0;
    let c = 0;
    for (const p of points) {
      const pr = forwardProb(p.x, p.y, theta);
      const pred = pr >= 0.5 ? 1 : 0;
      if (pred === p.cls) c++;
    }
    return c / points.length;
  }

  function initWeights() {
    const s = 0.55;
    for (let j = 0; j < N_PARAMS; j++) {
      weights[j] = (Math.random() * 2 - 1) * s;
    }
    zeroWeightDelta();
  }

  function stopTraining() {
    if (!training) return;
    training = false;
    plateauCount = 0;
    stoppedByPlateau = false;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    trainToggle.textContent = "开始自动训练";
    trainToggle.classList.remove("training");
  }

  function drawHeatmap(theta) {
    const gw = 64;
    const gh = Math.max(48, Math.round(gw * (canvas.height / canvas.width)));
    const rx = (world.maxX - world.minX) / gw;
    const ry = (world.maxY - world.minY) / gh;
    for (let iy = 0; iy < gh; iy++) {
      for (let ix = 0; ix < gw; ix++) {
        const x = world.minX + (ix + 0.5) * rx;
        const y = world.minY + (iy + 0.5) * ry;
        const prob = forwardProb(x, y, theta);
        const bl = worldToCanvas(world.minX + ix * rx, world.minY + iy * ry);
        const tr = worldToCanvas(world.minX + (ix + 1) * rx, world.minY + (iy + 1) * ry);
        ctx.fillStyle = prob >= 0.5 ? "rgba(249,115,22,0.13)" : "rgba(56,189,248,0.13)";
        const left = Math.min(bl.x, tr.x);
        const top = Math.min(bl.y, tr.y);
        const w = Math.max(1, Math.abs(tr.x - bl.x));
        const h = Math.max(1, Math.abs(tr.y - bl.y));
        ctx.fillRect(left, top, w, h);
      }
    }
  }

  function drawClassPoints() {
    for (const p of points) {
      const c = worldToCanvas(p.x, p.y);
      ctx.fillStyle = p.cls === 1 ? "#f97316" : "#38bdf8";
      ctx.beginPath();
      ctx.arc(c.x, c.y, 5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function gradientStep() {
    const wBefore = weights.slice();
    const wasAutoTraining = training;
    const L0 = bceLoss(weights);
    const baseLr = Number(lrRange.value);
    const g = gradBCE(weights);
    lastGrad = g;
    const gNorm = vecNorm(g);
    const lr = baseLr / Math.max(1, gNorm);
    const { w: bestW, L } = lineSearchVectorStep(weights, g, lr, 16, bceLoss);
    weights = bestW;
    for (let j = 0; j < N_PARAMS; j++) weightDelta[j] = weights[j] - wBefore[j];
    trainSteps += 1;
    lossHistory.push(L);
    if (lossHistory.length > MAX_LOSS_POINTS) lossHistory.shift();

    const pr = plateauAfterStep(wasAutoTraining, L0, L, plateauCount);
    plateauCount = pr.plateauCount;
    if (pr.shouldStopTraining) {
      training = false;
      stoppedByPlateau = true;
    }
  }

  function weightSummary(theta) {
    const [w00, w01, b0, w10, w11, b1, v0, v1, c] = theta;
    return (
      `隐0:[${w00.toFixed(2)},${w01.toFixed(2)},${b0.toFixed(2)}] ` +
      `隐1:[${w10.toFixed(2)},${w11.toFixed(2)},${b1.toFixed(2)}] ` +
      `out:[${v0.toFixed(2)},${v1.toFixed(2)},${c.toFixed(2)}]`
    );
  }

  function render() {
    lrValue.textContent = Number(lrRange.value).toFixed(3);
    speedValue.textContent = speedRange.value;
    lossValue.textContent = bceLoss(weights).toFixed(4);
    accValue.textContent = (100 * accuracy(weights)).toFixed(1) + "%";
    stepCountEl.textContent = String(trainSteps);
    if (lastGrad) {
      gradNormEl.textContent = vecNorm(lastGrad).toFixed(4);
    } else {
      gradNormEl.textContent = "—";
    }
    weightLine.textContent = weightSummary(weights);

    if (training) {
      earlyStopText.textContent = `训练中：已连续 ${plateauCount}/${PLATEAU_PATIENCE} 步「改进过小」`;
    } else if (stoppedByPlateau) {
      earlyStopText.textContent = "上次已因改进饱和自动停止";
    } else {
      earlyStopText.textContent = "—";
    }

    drawCartesianGrid(ctx, canvas, world);
    drawHeatmap(weights);
    drawClassPoints();
    drawLossHistory(lossCtx, lossCanvas, lossHistory, "训练后显示 BCE 曲线", "BCE");
    drawNetwork(weights, weightDelta);
  }

  function tick() {
    if (!training) return;
    const n = Number(speedRange.value);
    for (let i = 0; i < n; i++) {
      gradientStep();
      if (!training) break;
    }
    render();
    if (training) {
      rafId = requestAnimationFrame(tick);
    } else {
      trainToggle.textContent = "开始自动训练";
      trainToggle.classList.remove("training");
      rafId = 0;
    }
  }

  function startTraining() {
    if (training || !points.length) return;
    plateauCount = 0;
    stoppedByPlateau = false;
    training = true;
    trainToggle.textContent = "暂停训练";
    trainToggle.classList.add("training");
    rafId = requestAnimationFrame(tick);
  }

  lrRange.addEventListener("input", render);
  speedRange.addEventListener("input", render);

  trainToggle.addEventListener("click", () => {
    if (training) stopTraining();
    else startTraining();
    render();
  });

  stepBtn.addEventListener("click", () => {
    if (!points.length) return;
    stopTraining();
    gradientStep();
    render();
  });

  clearLossBtn.addEventListener("click", () => {
    lossHistory.length = 0;
    trainSteps = 0;
    lastGrad = null;
    plateauCount = 0;
    stoppedByPlateau = false;
    render();
  });

  regenBtn.addEventListener("click", () => {
    stopTraining();
    generatePoints();
    lossHistory.length = 0;
    trainSteps = 0;
    lastGrad = null;
    plateauCount = 0;
    stoppedByPlateau = false;
    zeroWeightDelta();
    render();
  });

  resetWBtn.addEventListener("click", () => {
    stopTraining();
    initWeights();
    lastGrad = null;
    plateauCount = 0;
    stoppedByPlateau = false;
    render();
  });

  window.addEventListener("resize", () => {
    resizeLossCanvas(lossCanvas);
    resizeNetCanvas();
    render();
  });

  generatePoints();
  initWeights();
  resizeLossCanvas(lossCanvas);
  resizeNetCanvas();
  render();
})();
