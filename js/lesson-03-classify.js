(function () {
  const {
    randomIn,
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

  const world = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
  const points = [];
  const lossHistory = [];
  const MAX_LOSS_POINTS = 400;

  let weights = [0, 0, 0];
  let training = false;
  let rafId = 0;
  let trainSteps = 0;
  let lastGrad = null;
  let plateauCount = 0;
  let stoppedByPlateau = false;

  const worldToCanvas = window.NNLesson.makeWorldToCanvas(world, canvas);

  function sigmoid(z) {
    if (z >= 0) {
      const ez = Math.exp(-z);
      return 1 / (1 + ez);
    }
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }

  function logit(w, x, y) {
    return w[0] + w[1] * x + w[2] * y;
  }

  function randomNormal(mean, std) {
    let u = 0;
    for (let i = 0; i < 12; i++) u += Math.random();
    return mean + std * (u - 6);
  }

  function generatePoints(nPerClass = 35) {
    points.length = 0;
    const cx1 = randomIn(1.5, 4);
    const cy1 = randomIn(0.5, 3.5);
    const cx0 = randomIn(-4, -1.5);
    const cy0 = randomIn(-3.5, -0.5);
    const spread = randomIn(0.9, 1.5);
    for (let i = 0; i < nPerClass; i++) {
      points.push({
        x: randomNormal(cx1, spread),
        y: randomNormal(cy1, spread),
        cls: 1
      });
      points.push({
        x: randomNormal(cx0, spread),
        y: randomNormal(cy0, spread),
        cls: 0
      });
    }
    for (const p of points) {
      p.x = window.NNLesson.clamp(p.x, world.minX + 0.5, world.maxX - 0.5);
      p.y = window.NNLesson.clamp(p.y, world.minY + 0.5, world.maxY - 0.5);
    }
  }

  function bceLoss(w) {
    if (!points.length) return 0;
    let sum = 0;
    for (const p of points) {
      const z = logit(w, p.x, p.y);
      const s = sigmoid(z);
      const y = p.cls;
      const pc = Math.max(1e-12, Math.min(1 - 1e-12, s));
      sum += -(y * Math.log(pc) + (1 - y) * Math.log(1 - pc));
    }
    return sum / points.length;
  }

  function gradBCE(w) {
    const g = [0, 0, 0];
    const N = points.length;
    if (!N) return g;
    for (const p of points) {
      const z = logit(w, p.x, p.y);
      const s = sigmoid(z);
      const d = s - p.cls;
      g[0] += d;
      g[1] += d * p.x;
      g[2] += d * p.y;
    }
    return g.map((v) => v / N);
  }

  function vecNorm(g) {
    let s = 0;
    for (const v of g) s += v * v;
    return Math.sqrt(s);
  }

  function accuracy(w) {
    if (!points.length) return 0;
    let c = 0;
    for (const p of points) {
      const pr = sigmoid(logit(w, p.x, p.y));
      const pred = pr >= 0.5 ? 1 : 0;
      if (pred === p.cls) c++;
    }
    return c / points.length;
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

  function drawClassPoints() {
    for (const p of points) {
      const c = worldToCanvas(p.x, p.y);
      ctx.fillStyle = p.cls === 1 ? "#f97316" : "#38bdf8";
      ctx.beginPath();
      ctx.arc(c.x, c.y, 5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  /** 决策边界：w0+w1*x+w2*y=0，即 P=0.5 */
  function drawDecisionBoundary(w) {
    const w0 = w[0];
    const w1 = w[1];
    const w2 = w[2];
    const { minX, maxX, minY, maxY } = world;
    const samp = [];
    const step = (maxX - minX) / 200;
    if (Math.abs(w2) > 1e-9) {
      for (let x = minX; x <= maxX; x += step) {
        const y = (-w0 - w1 * x) / w2;
        if (y >= minY && y <= maxY) samp.push(worldToCanvas(x, y));
      }
    }
    if (samp.length < 2 && Math.abs(w1) > 1e-9) {
      const x = -w0 / w1;
      if (x >= minX && x <= maxX) {
        samp.length = 0;
        samp.push(worldToCanvas(x, minY), worldToCanvas(x, maxY));
      }
    }
    if (samp.length < 2) return;
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(samp[0].x, samp[0].y);
    ctx.lineTo(samp[samp.length - 1].x, samp[samp.length - 1].y);
    ctx.stroke();
  }

  function gradientStep() {
    const wasAutoTraining = training;
    const L0 = bceLoss(weights);
    const lr = Number(lrRange.value);
    const g = gradBCE(weights);
    lastGrad = g;
    const { w: bestW, L } = lineSearchVectorStep(weights, g, lr, 12, bceLoss);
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
    weightLine.textContent = weights.map((wj, j) => `w_${j}=${wj.toFixed(2)}`).join(" · ");

    if (training) {
      earlyStopText.textContent = `训练中：已连续 ${plateauCount}/${PLATEAU_PATIENCE} 步「改进过小」`;
    } else if (stoppedByPlateau) {
      earlyStopText.textContent = "上次已因改进饱和自动停止";
    } else {
      earlyStopText.textContent = "—";
    }

    drawCartesianGrid(ctx, canvas, world);
    drawClassPoints();
    drawDecisionBoundary(weights);
    drawLossHistory(lossCtx, lossCanvas, lossHistory, "训练后显示 BCE 曲线", "BCE");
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
    render();
  });

  resetWBtn.addEventListener("click", () => {
    stopTraining();
    weights = [0, 0, 0];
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
  resizeLossCanvas(lossCanvas);
  render();
})();
