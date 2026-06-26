(function () {
  const {
    randomIn,
    plateauAfterStep,
    drawCartesianGrid,
    drawScatterPoints,
    resizeLossCanvas,
    drawDualLossHistory,
    lineSearchVectorStep,
    PLATEAU_PATIENCE
  } = window.NNLesson;

  const canvas = document.getElementById("plot");
  const ctx = canvas.getContext("2d");
  const lossCanvas = document.getElementById("lossPlot");
  const lossCtx = lossCanvas.getContext("2d");

  const degRange = document.getElementById("degRange");
  const degValue = document.getElementById("degValue");
  const dataDegRange = document.getElementById("dataDegRange");
  const dataDegValue = document.getElementById("dataDegValue");
  const lambdaRange = document.getElementById("lambdaRange");
  const lambdaValue = document.getElementById("lambdaValue");
  const trainRatioRange = document.getElementById("trainRatioRange");
  const trainRatioValue = document.getElementById("trainRatioValue");
  const lrRange = document.getElementById("lrRange");
  const speedRange = document.getElementById("speedRange");
  const lrValue = document.getElementById("lrValue");
  const speedValue = document.getElementById("speedValue");
  const trainMseValue = document.getElementById("trainMseValue");
  const valMseValue = document.getElementById("valMseValue");
  const totalLossValue = document.getElementById("totalLossValue");
  const l2Value = document.getElementById("l2Value");
  const stepCountEl = document.getElementById("stepCount");
  const gradNormEl = document.getElementById("gradNorm");
  const weightNormEl = document.getElementById("weightNorm");
  const weightLine = document.getElementById("weightLine");
  const earlyStopText = document.getElementById("earlyStopText");
  const fitHint = document.getElementById("fitHint");
  const trainToggle = document.getElementById("trainToggle");
  const stepBtn = document.getElementById("stepBtn");
  const clearLossBtn = document.getElementById("clearLossBtn");
  const regenBtn = document.getElementById("regenBtn");
  const resetWBtn = document.getElementById("resetWBtn");

  const world = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
  const trainPoints = [];
  const valPoints = [];
  const trainMseHistory = [];
  const valMseHistory = [];
  const MAX_LOSS_POINTS = 400;

  let trueCoeffs = [0, 0, 0];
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

  function getDataDegree() {
    return Number(dataDegRange.value);
  }

  function getLambda() {
    return Number(lambdaRange.value);
  }

  function getTrainRatio() {
    return Number(trainRatioRange.value);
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
    return polyVal(x, trueCoeffs);
  }

  function mseOn(pts, w) {
    if (!pts.length) return 0;
    let s = 0;
    for (const p of pts) {
      const e = polyVal(p.x, w) - p.y;
      s += e * e;
    }
    return s / pts.length;
  }

  function l2Penalty(w, lambda) {
    if (lambda <= 0 || w.length <= 1) return 0;
    let s = 0;
    for (let j = 1; j < w.length; j++) s += w[j] * w[j];
    return lambda * s;
  }

  function weightNorm(w) {
    if (w.length <= 1) return 0;
    let s = 0;
    for (let j = 1; j < w.length; j++) s += w[j] * w[j];
    return Math.sqrt(s);
  }

  function totalLoss(w) {
    return mseOn(trainPoints, w) + l2Penalty(w, getLambda());
  }

  function generatePoints(n = 48) {
    trainPoints.length = 0;
    valPoints.length = 0;
    const dataD = getDataDegree();
    trueCoeffs = new Array(dataD + 1).fill(0);
    trueCoeffs[0] = randomIn(-2.5, 2.5);
    if (dataD >= 1) trueCoeffs[1] = randomIn(-1.1, 1.1);
    for (let j = 2; j <= dataD; j++) {
      trueCoeffs[j] = randomIn(-0.22, 0.22);
    }

    const xLo = world.minX + 1.2;
    const xHi = world.maxX - 1.2;
    let maxAbs = 0;
    for (let s = 0; s <= 96; s++) {
      const x = xLo + (s / 96) * (xHi - xLo);
      maxAbs = Math.max(maxAbs, Math.abs(trueY(x)));
    }
    const noiseHalf = 0.85;
    const yLim = Math.min(world.maxY - noiseHalf, Math.abs(world.minY) - noiseHalf);
    if (maxAbs > 1e-9 && maxAbs > yLim * 0.7) {
      const scale = (yLim * 0.7) / maxAbs;
      for (let j = 0; j < trueCoeffs.length; j++) trueCoeffs[j] *= scale;
    }

    const all = [];
    for (let i = 0; i < n; i++) {
      const x = randomIn(xLo, xHi);
      const y = trueY(x) + randomIn(-noiseHalf, noiseHalf);
      all.push({ x, y });
    }
    const ratio = getTrainRatio();
    const nTrain = Math.max(8, Math.min(n - 6, Math.round(n * ratio)));
    for (let i = 0; i < all.length; i++) {
      if (i < nTrain) trainPoints.push(all[i]);
      else valPoints.push(all[i]);
    }
  }

  function gradTotalLoss(w) {
    const N = trainPoints.length;
    const d = w.length;
    const g = new Array(d).fill(0);
    const lambda = getLambda();
    if (!N) return g;
    for (const p of trainPoints) {
      const e = polyVal(p.x, w) - p.y;
      let xp = 1;
      for (let j = 0; j < d; j++) {
        g[j] += e * xp;
        xp *= p.x;
      }
    }
    const scale = 2 / N;
    for (let j = 0; j < d; j++) g[j] *= scale;
    for (let j = 1; j < d; j++) g[j] += 2 * lambda * w[j];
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

  function recordMseHistory() {
    trainMseHistory.push(mseOn(trainPoints, weights));
    valMseHistory.push(mseOn(valPoints, weights));
    if (trainMseHistory.length > MAX_LOSS_POINTS) trainMseHistory.shift();
    if (valMseHistory.length > MAX_LOSS_POINTS) valMseHistory.shift();
  }

  function gradientStep() {
    const wasAutoTraining = training;
    const L0 = totalLoss(weights);
    const baseLr = Number(lrRange.value);
    const g = gradTotalLoss(weights);
    lastGrad = g;
    const gNorm = vecNorm(g);
    const lr = baseLr / Math.max(1, gNorm);
    const { w: bestW, L } = lineSearchVectorStep(weights, g, lr, 16, totalLoss);
    weights = bestW;
    trainSteps += 1;
    recordMseHistory();

    const pr = plateauAfterStep(wasAutoTraining, L0, L, plateauCount);
    plateauCount = pr.plateauCount;
    if (pr.shouldStopTraining) {
      training = false;
      stoppedByPlateau = true;
    }
  }

  function updateFitHint() {
    const D = getDegree();
    const dataD = getDataDegree();
    const lambda = getLambda();
    if (D > dataD + 1 && lambda < 0.002) {
      fitHint.hidden = false;
      fitHint.textContent =
        `提示：D=${D} 远高于真实 ${dataD} 次且 λ≈0，易过拟合训练点；关注验证 MSE 是否明显高于训练 MSE。`;
    } else if (lambda > 0.06 && D >= dataD) {
      fitHint.hidden = false;
      fitHint.textContent = `提示：λ 较大，权重被强压，曲线可能欠拟合（训练与验证 MSE 均偏高）。`;
    } else {
      fitHint.hidden = true;
      fitHint.textContent = "";
    }
  }

  function render() {
    const D = getDegree();
    const dataD = getDataDegree();
    const lambda = getLambda();
    const trMse = mseOn(trainPoints, weights);
    const vaMse = mseOn(valPoints, weights);
    const l2 = l2Penalty(weights, lambda);

    degValue.textContent = String(D);
    dataDegValue.textContent = String(dataD);
    lambdaValue.textContent = lambda.toFixed(3);
    trainRatioValue.textContent = `${Math.round(getTrainRatio() * 100)}%`;
    lrValue.textContent = Number(lrRange.value).toFixed(3);
    speedValue.textContent = speedRange.value;
    trainMseValue.textContent = trMse.toFixed(4);
    valMseValue.textContent = vaMse.toFixed(4);
    totalLossValue.textContent = (trMse + l2).toFixed(4);
    l2Value.textContent = l2.toFixed(4);
    stepCountEl.textContent = String(trainSteps);
    weightNormEl.textContent = weightNorm(weights).toFixed(2);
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
    drawScatterPoints(ctx, worldToCanvas, trainPoints, "#f97316");
    drawScatterPoints(ctx, worldToCanvas, valPoints, "#60a5fa");
    drawFitCurve(weights);
    drawDualLossHistory(
      lossCtx,
      lossCanvas,
      trainMseHistory,
      valMseHistory,
      "训练后显示训练/验证 MSE",
      "训练 MSE",
      "验证 MSE",
      "#a78bfa",
      "#22d3ee"
    );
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
    if (training || !trainPoints.length) return;
    plateauCount = 0;
    stoppedByPlateau = false;
    training = true;
    trainToggle.textContent = "暂停训练";
    trainToggle.classList.add("training");
    rafId = requestAnimationFrame(tick);
  }

  function resetLossState() {
    trainMseHistory.length = 0;
    valMseHistory.length = 0;
    trainSteps = 0;
    lastGrad = null;
    plateauCount = 0;
    stoppedByPlateau = false;
  }

  degRange.addEventListener("input", () => {
    stopTraining();
    resizeWeightsForDegree(getDegree());
    resetLossState();
    render();
  });

  dataDegRange.addEventListener("input", render);

  lambdaRange.addEventListener("input", () => {
    stopTraining();
    render();
  });

  trainRatioRange.addEventListener("input", render);

  lrRange.addEventListener("input", render);
  speedRange.addEventListener("input", render);

  trainToggle.addEventListener("click", () => {
    if (training) stopTraining();
    else startTraining();
    render();
  });

  stepBtn.addEventListener("click", () => {
    if (!trainPoints.length) return;
    stopTraining();
    gradientStep();
    render();
  });

  clearLossBtn.addEventListener("click", () => {
    resetLossState();
    render();
  });

  regenBtn.addEventListener("click", () => {
    stopTraining();
    generatePoints();
    resetLossState();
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
