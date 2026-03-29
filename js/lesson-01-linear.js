(function () {
  const { clamp, randomIn, plateauAfterStep, drawCartesianGrid, drawScatterPoints, resizeLossCanvas, drawLossHistory, lineSearchClampedKB, PLATEAU_PATIENCE } =
    window.NNLesson;

  const canvas = document.getElementById("plot");
  const ctx = canvas.getContext("2d");
  const lossCanvas = document.getElementById("lossPlot");
  const lossCtx = lossCanvas.getContext("2d");

  const kRange = document.getElementById("kRange");
  const bRange = document.getElementById("bRange");
  const lrRange = document.getElementById("lrRange");
  const speedRange = document.getElementById("speedRange");
  const kValue = document.getElementById("kValue");
  const bValue = document.getElementById("bValue");
  const lrValue = document.getElementById("lrValue");
  const speedValue = document.getElementById("speedValue");
  const mseValue = document.getElementById("mseValue");
  const stepCountEl = document.getElementById("stepCount");
  const gkValue = document.getElementById("gkValue");
  const gbValue = document.getElementById("gbValue");
  const regenBtn = document.getElementById("regenBtn");
  const resetBtn = document.getElementById("resetBtn");
  const trainToggle = document.getElementById("trainToggle");
  const stepBtn = document.getElementById("stepBtn");
  const clearLossBtn = document.getElementById("clearLossBtn");
  const boundaryNote = document.getElementById("boundaryNote");
  const earlyStopText = document.getElementById("earlyStopText");

  const world = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
  const points = [];
  const lossHistory = [];
  const MAX_LOSS_POINTS = 400;

  let training = false;
  let rafId = 0;
  let trainSteps = 0;
  let lastGradK = null;
  let lastGradB = null;
  let plateauCount = 0;
  let stoppedByPlateau = false;

  const worldToCanvas = window.NNLesson.makeWorldToCanvas(world, canvas);

  function getKB() {
    return { k: Number(kRange.value), b: Number(bRange.value) };
  }

  function setKB(k, b) {
    kRange.value = String(clamp(k, Number(kRange.min), Number(kRange.max)));
    bRange.value = String(clamp(b, Number(bRange.min), Number(bRange.max)));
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

  function drawLine(k, b) {
    const x1 = world.minX;
    const x2 = world.maxX;
    const y1 = k * x1 + b;
    const y2 = k * x2 + b;
    const p1 = worldToCanvas(x1, y1);
    const p2 = worldToCanvas(x2, y2);
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
  }

  function generatePoints(n = 30) {
    points.length = 0;
    const trueK = randomIn(-2.5, 2.5);
    const trueB = randomIn(-4, 4);
    const noiseAmp = 1.2;
    for (let i = 0; i < n; i++) {
      const x = randomIn(world.minX + 1, world.maxX - 1);
      const y = trueK * x + trueB + randomIn(-noiseAmp, noiseAmp);
      points.push({ x, y });
    }
  }

  function mse(k, b) {
    let sum = 0;
    for (const p of points) {
      const pred = k * p.x + b;
      const err = pred - p.y;
      sum += err * err;
    }
    return points.length ? sum / points.length : 0;
  }

  function gradMSE(k, b) {
    const N = points.length;
    if (!N) return { dk: 0, db: 0 };
    let sEx = 0;
    let sE = 0;
    for (const p of points) {
      const e = k * p.x + b - p.y;
      sEx += e * p.x;
      sE += e;
    }
    const scale = 2 / N;
    return { dk: scale * sEx, db: scale * sE };
  }

  function gradientStep() {
    const wasAutoTraining = training;
    const kMin = Number(kRange.min);
    const kMax = Number(kRange.max);
    const bMin = Number(bRange.min);
    const bMax = Number(bRange.max);
    const { k, b } = getKB();
    const L0 = mse(k, b);
    const lr = Number(lrRange.value);
    const g = gradMSE(k, b);
    lastGradK = g.dk;
    lastGradB = g.db;

    const { k: bestK, b: bestB, L } = lineSearchClampedKB(
      k,
      b,
      g.dk,
      g.db,
      lr,
      12,
      kMin,
      kMax,
      bMin,
      bMax,
      mse
    );
    setKB(bestK, bestB);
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

  function drawLossPlot() {
    drawLossHistory(lossCtx, lossCanvas, lossHistory, "训练后此处显示 MSE 曲线");
  }

  function render() {
    const k = Number(kRange.value);
    const b = Number(bRange.value);
    kValue.textContent = k.toFixed(2);
    bValue.textContent = b.toFixed(2);
    lrValue.textContent = Number(lrRange.value).toFixed(3);
    speedValue.textContent = speedRange.value;
    mseValue.textContent = mse(k, b).toFixed(4);
    stepCountEl.textContent = String(trainSteps);
    if (lastGradK !== null) {
      gkValue.textContent = lastGradK.toFixed(4);
      gbValue.textContent = lastGradB.toFixed(4);
    } else {
      gkValue.textContent = "—";
      gbValue.textContent = "—";
    }

    const kMin = Number(kRange.min);
    const kMax = Number(kRange.max);
    const bMin = Number(bRange.min);
    const bMax = Number(bRange.max);
    const eps = 0.02;
    const hints = [];
    if (k <= kMin + eps) {
      hints.push("提示：k 已在滑杆下限附近；若损失仍偏高，最优斜率可能比当前下限更小。");
    }
    if (k >= kMax - eps) {
      hints.push("提示：k 已在滑杆上限附近；若拟合仍差，最优斜率可能比当前上限更大。");
    }
    if (b <= bMin + eps) hints.push("b 接近滑杆下限。");
    if (b >= bMax - eps) hints.push("b 接近滑杆上限。");
    if (hints.length) {
      boundaryNote.hidden = false;
      boundaryNote.textContent = hints.join(" ");
    } else {
      boundaryNote.hidden = true;
      boundaryNote.textContent = "";
    }

    if (training) {
      earlyStopText.textContent = `训练中：已连续 ${plateauCount}/${PLATEAU_PATIENCE} 步「改进过小」`;
    } else if (stoppedByPlateau) {
      earlyStopText.textContent = "上次已因改进饱和自动停止（可再点「开始自动训练」）";
    } else {
      earlyStopText.textContent = "—";
    }

    drawCartesianGrid(ctx, canvas, world);
    drawScatterPoints(ctx, worldToCanvas, points);
    drawLine(k, b);
    drawLossPlot();
  }

  function onManualParamChange() {
    stopTraining();
    render();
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

  kRange.addEventListener("input", onManualParamChange);
  bRange.addEventListener("input", onManualParamChange);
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
    lastGradK = null;
    lastGradB = null;
    plateauCount = 0;
    stoppedByPlateau = false;
    render();
  });

  regenBtn.addEventListener("click", () => {
    stopTraining();
    generatePoints();
    lossHistory.length = 0;
    trainSteps = 0;
    lastGradK = null;
    lastGradB = null;
    plateauCount = 0;
    stoppedByPlateau = false;
    render();
  });

  resetBtn.addEventListener("click", () => {
    stopTraining();
    kRange.value = "1";
    bRange.value = "0";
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
