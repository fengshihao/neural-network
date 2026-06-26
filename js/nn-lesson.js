/**
 * 演示课共用：小工具、笛卡尔网格、损失曲线、线搜索、早停计数、KaTeX 自动渲染。
 * 依赖：先加载 katex.min.js 与 auto-render.min.js，再加载本文件。
 */
(function (global) {
  const NNLesson = {
    PLATEAU_PATIENCE: 10,
    IMPROVE_REL_EPS: 1e-5,
    IMPROVE_ABS_EPS: 1e-7,

    clamp(x, lo, hi) {
      return Math.min(hi, Math.max(lo, x));
    },

    randomIn(a, b) {
      return Math.random() * (b - a) + a;
    },

    /**
     * 单步早停计数：返回新的 plateauCount 以及是否应结束训练。
     */
    plateauAfterStep(wasAutoTraining, L0, L, plateauCount) {
      if (!wasAutoTraining) {
        return { plateauCount, shouldStopTraining: false };
      }
      const improve = L0 - L;
      const tol = Math.max(
        NNLesson.IMPROVE_ABS_EPS,
        NNLesson.IMPROVE_REL_EPS * Math.max(L, 1e-14)
      );
      if (improve < tol) {
        const next = plateauCount + 1;
        return {
          plateauCount: next,
          shouldStopTraining: next >= NNLesson.PLATEAU_PATIENCE
        };
      }
      return { plateauCount: 0, shouldStopTraining: false };
    },

    makeWorldToCanvas(world, canvas) {
      return function worldToCanvas(x, y) {
        const w = canvas.width;
        const h = canvas.height;
        const cx = ((x - world.minX) / (world.maxX - world.minX)) * w;
        const cy = h - ((y - world.minY) / (world.maxY - world.minY)) * h;
        return { x: cx, y: cy };
      };
    },

    drawCartesianGrid(ctx, canvas, world) {
      const toC = NNLesson.makeWorldToCanvas(world, canvas);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "#1f2937";
      ctx.lineWidth = 1;
      for (let i = Math.ceil(world.minX); i <= world.maxX; i++) {
        const p1 = toC(i, world.minY);
        const p2 = toC(i, world.maxY);
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      }
      for (let j = Math.ceil(world.minY); j <= world.maxY; j++) {
        const p1 = toC(world.minX, j);
        const p2 = toC(world.maxX, j);
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
      }
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 1.5;
      const xAxisL = toC(world.minX, 0);
      const xAxisR = toC(world.maxX, 0);
      const yAxisB = toC(0, world.minY);
      const yAxisT = toC(0, world.maxY);
      ctx.beginPath();
      ctx.moveTo(xAxisL.x, xAxisL.y);
      ctx.lineTo(xAxisR.x, xAxisR.y);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(yAxisB.x, yAxisB.y);
      ctx.lineTo(yAxisT.x, yAxisT.y);
      ctx.stroke();
    },

    drawScatterPoints(ctx, toC, points, fillStyle = "#f97316") {
      ctx.fillStyle = fillStyle;
      for (const p of points) {
        const c = toC(p.x, p.y);
        ctx.beginPath();
        ctx.arc(c.x, c.y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    },

    resizeLossCanvas(lossCanvas, heightPx = 110) {
      const rect = lossCanvas.getBoundingClientRect();
      const dpr = Math.min(global.devicePixelRatio || 1, 2);
      const nw = Math.max(200, Math.floor(rect.width * dpr));
      const nh = Math.floor(heightPx * dpr);
      if (lossCanvas.width !== nw || lossCanvas.height !== nh) {
        lossCanvas.width = nw;
        lossCanvas.height = nh;
      }
    },

    /**
     * 双曲线损失图（如训练 MSE vs 验证 MSE），共用纵轴范围。
     */
    drawDualLossHistory(
      lossCtx,
      lossCanvas,
      histA,
      histB,
      emptyHint,
      labelA = "A",
      labelB = "B",
      colorA = "#a78bfa",
      colorB = "#22d3ee"
    ) {
      const dpr = Math.min(global.devicePixelRatio || 1, 2);
      const w = lossCanvas.width;
      const h = lossCanvas.height;
      lossCtx.setTransform(1, 0, 0, 1, 0, 0);
      lossCtx.clearRect(0, 0, w, h);
      lossCtx.fillStyle = "#0b1220";
      lossCtx.fillRect(0, 0, w, h);
      lossCtx.strokeStyle = "#273449";
      lossCtx.strokeRect(0.5, 0.5, w - 1, h - 1);
      const len = Math.max(histA.length, histB.length);
      if (len < 2) {
        lossCtx.fillStyle = "#64748b";
        lossCtx.font = `${12 * dpr}px system-ui, sans-serif`;
        lossCtx.fillText(emptyHint || "训练后显示损失曲线", 10 * dpr, h / 2);
        return;
      }
      let lo = Infinity;
      let hi = -Infinity;
      for (const arr of [histA, histB]) {
        for (const v of arr) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
      if (hi === lo) hi = lo + 1e-6;
      const pad = 6;
      const x0 = pad;
      const y0 = pad;
      const x1 = w - pad;
      const y1 = h - pad;

      function strokeSeries(hist, color) {
        if (hist.length < 2) return;
        lossCtx.strokeStyle = color;
        lossCtx.lineWidth = 1.5;
        lossCtx.beginPath();
        for (let i = 0; i < hist.length; i++) {
          const t = hist.length === 1 ? 0 : i / (hist.length - 1);
          const px = x0 + t * (x1 - x0);
          const py = y1 - ((hist[i] - lo) / (hi - lo)) * (y1 - y0);
          if (i === 0) lossCtx.moveTo(px, py);
          else lossCtx.lineTo(px, py);
        }
        lossCtx.stroke();
      }

      strokeSeries(histA, colorA);
      strokeSeries(histB, colorB);

      const lastA = histA.length ? histA[histA.length - 1] : NaN;
      const lastB = histB.length ? histB[histB.length - 1] : NaN;
      lossCtx.font = `${11 * dpr}px system-ui, sans-serif`;
      lossCtx.fillStyle = colorA;
      lossCtx.fillText(`${labelA}: ${lastA.toFixed(4)}`, 8 * dpr, 14 * dpr);
      lossCtx.fillStyle = colorB;
      lossCtx.fillText(`${labelB}: ${lastB.toFixed(4)}`, 8 * dpr, 28 * dpr);
    },

    drawLossHistory(lossCtx, lossCanvas, lossHistory, emptyHint, valueLabel = "MSE") {
      const dpr = Math.min(global.devicePixelRatio || 1, 2);
      const w = lossCanvas.width;
      const h = lossCanvas.height;
      lossCtx.setTransform(1, 0, 0, 1, 0, 0);
      lossCtx.clearRect(0, 0, w, h);
      lossCtx.fillStyle = "#0b1220";
      lossCtx.fillRect(0, 0, w, h);
      lossCtx.strokeStyle = "#273449";
      lossCtx.strokeRect(0.5, 0.5, w - 1, h - 1);
      if (lossHistory.length < 2) {
        lossCtx.fillStyle = "#64748b";
        lossCtx.font = `${12 * dpr}px system-ui, sans-serif`;
        lossCtx.fillText(emptyHint || "训练后显示损失曲线", 10 * dpr, h / 2);
        return;
      }
      let lo = Infinity;
      let hi = -Infinity;
      for (const v of lossHistory) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
      if (hi === lo) hi = lo + 1e-6;
      const pad = 6;
      const x0 = pad;
      const y0 = pad;
      const x1 = w - pad;
      const y1 = h - pad;
      lossCtx.strokeStyle = "#a78bfa";
      lossCtx.lineWidth = 1.5;
      lossCtx.beginPath();
      for (let i = 0; i < lossHistory.length; i++) {
        const t = lossHistory.length === 1 ? 0 : i / (lossHistory.length - 1);
        const px = x0 + t * (x1 - x0);
        const v = lossHistory[i];
        const py = y1 - ((v - lo) / (hi - lo)) * (y1 - y0);
        if (i === 0) lossCtx.moveTo(px, py);
        else lossCtx.lineTo(px, py);
      }
      lossCtx.stroke();
      lossCtx.fillStyle = "#94a3b8";
      lossCtx.font = `${11 * dpr}px system-ui, sans-serif`;
      lossCtx.fillText(
        `${valueLabel}: ${lossHistory[lossHistory.length - 1].toFixed(4)}`,
        8 * dpr,
        14 * dpr
      );
    },

    lineSearchClampedKB(k, b, dk, db, lr, maxTries, kMin, kMax, bMin, bMax, mseFn) {
      let bestK = k;
      let bestB = b;
      let bestL = mseFn(k, b);
      for (let t = 0; t < maxTries; t++) {
        const alpha = lr * Math.pow(0.5, t);
        const nk = NNLesson.clamp(k - alpha * dk, kMin, kMax);
        const nb = NNLesson.clamp(b - alpha * db, bMin, bMax);
        const L1 = mseFn(nk, nb);
        if (L1 < bestL) {
          bestL = L1;
          bestK = nk;
          bestB = nb;
        }
      }
      const L0 = mseFn(k, b);
      return { k: bestK, b: bestB, L0, L: mseFn(bestK, bestB) };
    },

    lineSearchVectorStep(w, grad, lr, maxTries, mseFn) {
      const L0 = mseFn(w);
      let bestW = w.slice();
      let bestL = L0;
      for (let t = 0; t < maxTries; t++) {
        const alpha = lr * Math.pow(0.5, t);
        const cand = w.map((wj, j) => wj - alpha * grad[j]);
        const L1 = mseFn(cand);
        if (L1 < bestL) {
          bestL = L1;
          bestW = cand;
        }
      }
      return { w: bestW, L0, L: bestL };
    }
  };

  document.addEventListener("DOMContentLoaded", () => {
    if (typeof renderMathInElement === "function") {
      renderMathInElement(document.body, {
        throwOnError: false,
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\(", right: "\\)", display: false }
        ]
      });
    }
  });

  global.NNLesson = NNLesson;
})(typeof window !== "undefined" ? window : globalThis);
