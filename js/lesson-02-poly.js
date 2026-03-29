(function () {
  const {
    clamp,
    randomIn,
    plateauAfterStep,
    drawCartesianGrid,
    drawScatterPoints,
    resizeLossCanvas,
    drawLossHistory,
    lineSearchVectorStep,
    PLATEAU_PATIENCE
  } = window.NNLesson;

  const canvas = document.getElementById("plot");
  const ctx = canvas.getContext("2d");
  const lossCanvas = document.getElementById("lossPlot");
  const lossCtx = lossCanvas.getContext("2d");

  const degRange = document.getElementById("degRange");
  const degValue = document.getElementById("degValue");
  const lrRange = document.getElementById("lrRange");
  const speedRange = document.getElementById("speedRange");
  const lrValue = document.getElementById("lrValue");
  const speedValue = document.getElementById("speedValue");
  const mseValue = document.getElementById("mseValue");
  const stepCountEl = document.getElementById("stepCount");
  const gradNormEl = document.getElementById("gradNorm");
  const weightLine = document.getElementById("weightLine");
  const earlyStopText = document.getElementById("earlyStopText");
  const fitHint = document.getElementById("fitHint");
  const trainToggle = document.getElementById("trainToggle");
  const stepBtn = document.getElementById("stepBtn");
  const clearLossBtn = document.getElementById("clearLossBtn");
  const regenBtn = document.getElementById("regenBtn");
  const resetWBtn = document.getElementById("resetWBtn");

  const world = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
  const points = [];
  const lossHistory = [];
  const MAX_LOSS_POINTS = 400;

  let trueC0 = 0;
  let trueC1 = 0;
  let trueC2 = 0;
  let weights = [0, 0, 0];
  let training = false;
  let rafId = 0;
  let trainSteps = 0;
  let lastGrad = null;
  let plateauCount = 0;
  let stoppedByPlateau = false;

  const worldToCanvas = window.NNLesson.makeWorldToCanvas(world, canvas);

  function getDegree() {
    return Number(degRange.value);
  }

  function polyVal(x, w) {
    if (!w.length) return 0;
    let acc = w[w.length - 1];
    for (let j = w.length - 2; j >= 0; j--) {
      acc = acc * x + w[j];
    }
    return acc;
  }

  function trueY(x) {
    return trueC0 + trueC1 * x + trueC2 * x * x;
  }

  function generatePoints(n = 42) {
    points.length = 0;
    trueC2 = randomIn(-0.1, 0.1);
    trueC1 = randomIn(-1.1, 1.1);
    trueC0 = randomIn(-2.5, 2.5);
    for (let i = 0; i < n; i++) {
      const x = randomIn(world.minX + 1.2, world.maxX - 1.2);
      let y = trueY(x) + randomIn(-0.85, 0.85);
      y = clamp(y, world.minY + 0.6, world.maxY - 0.6);
      points.push({ x, y });
    }
  }

  function mseVec(w) {
    if (!points.length) return 0;
    let s = 0;
    for (const p of points) {
      const e = polyVal(p.x, w) - p.y;
      s += e * e;
    }
    return s / points.length;
  }

  function gradMSE(w) {
    const N = points.length;
    const d = w.length;
    const g = new Array(d).fill(0);
    if (!N) return g;
    for (const p of points) {
      const e = polyVal(p.x, w) - p.y;
      let xp = 1;
      for (let j = 0; j < d; j++) {
        g[j] += e * xp;
        xp *= p.x;
      }
    }
    const scale = 2 / N;
    for (let j = 0; j < d; j++) g[j] *= scale;
    return g;
  }

  function vecNorm(g) {
    let s = 0;
    for (const v of g) s += v * v;
    return Math.sqrt(s);
  }

  function resizeWeightsForDegree(d) {
    const next = new Array(d + 1).fill(0);
    for (let j = 0; j < Math.min(weights.length, next.length); j++) {
      next[j] = weights[j];
    }
    weights = next;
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

  function drawTrueCurve() {
    const steps = 160;
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const x = world.minX + t * (world.maxX - world.minX);
      const y = trueY(x);
      const c = worldToCanvas(x, y);
      if (i === 0) ctx.moveTo(c.x, c.y);
      else ctx.lineTo(c.x, c.y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawFitCurve(w) {
    const steps = 200;
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const x = world.minX + t * (world.maxX - world.minX);
      const y = polyVal(x, w);
      const c = worldToCanvas(x, y);
      if (y < world.minY - 15 || y > world.maxY + 15) {
        started = false;
        continue;
      }
      if (!started) {
        ctx.moveTo(c.x, c.y);
        started = true;
      } else {
        ctx.lineTo(c.x, c.y);
      }
    }
    ctx.stroke();
  }

  function gradientStep() {
    const wasAutoTraining = training;
    const L0 = mseVec(weights);
    const lr = Number(lrRange.value);
    const g = gradMSE(weights);
    lastGrad = g;
    const { w: bestW, L } = lineSearchVectorStep(weights, g, lr, 12, mseVec);
    weights = bestW;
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

  function updateFitHint() {
    const D = getDegree();
    if (D < 2) {
      fitHint.hidden = false;
      fitHint.textContent =
        "提示：真实数据为二次曲线；次数 D=1 时模型只能是直线，容易欠拟合（MSE 常偏高）。试把 D 调到 2 或以上。";
    } else {
      fitHint.hidden = true;
      fitHint.textContent = "";
    }
  }

  function render() {
    const D = getDegree();
    degValue.textContent = String(D);
    lrValue.textContent = Number(lrRange.value).toFixed(3);
    speedValue.textContent = speedRange.value;
    mseValue.textContent = mseVec(weights).toFixed(4);
    stepCountEl.textContent = String(trainSteps);
    if (lastGrad) {
      gradNormEl.textContent = vecNorm(lastGrad).toFixed(4);
    } else {
      gradNormEl.textContent = "—";
    }
    weightLine.textContent = weights.map((wj, j) => `w_${j}=${wj.toFixed(2)}`).join(" · ");

    if (training) {
      earlyStopText.textContent = `训练中：已连续 ${plateauCount}/${PLATEAU_PATIENCE} 步「改进过小」`;
    } else if (stoppedByPlateau) {
      earlyStopText.textContent = "上次已因改进饱和自动停止";
    } else {
      earlyStopText.textContent = "—";
    }

    updateFitHint();
    drawCartesianGrid(ctx, canvas, world);
    drawTrueCurve();
    drawScatterPoints(ctx, worldToCanvas, points);
    drawFitCurve(weights);
    drawLossHistory(lossCtx, lossCanvas, lossHistory, "训练后显示 MSE 曲线");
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

  degRange.addEventListener("input", () => {
    stopTraining();
    resizeWeightsForDegree(getDegree());
    lossHistory.length = 0;
    trainSteps = 0;
    lastGrad = null;
    plateauCount = 0;
    stoppedByPlateau = false;
    render();
  });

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
    render();
  });

  resetWBtn.addEventListener("click", () => {
    stopTraining();
    weights = new Array(getDegree() + 1).fill(0);
    lastGrad = null;
    plateauCount = 0;
    stoppedByPlateau = false;
    render();
  });

  window.addEventListener("resize", () => {
    resizeLossCanvas(lossCanvas);
    render();
  });

  generatePoints();
  resizeWeightsForDegree(getDegree());
  resizeLossCanvas(lossCanvas);
  render();
})();
