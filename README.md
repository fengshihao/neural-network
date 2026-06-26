# 神经网络学习工程（静态 Web 版）

用多个静态 HTML 页面做可视化小课题。

## 运行方式

打开根目录 **`index.html`** 进入课程目录，再选择某一课；或直接打开对应 HTML 文件。

静态资源（与 `01-*.html`、`02-*.html` 同目录相对路径即可）：

- `assets/lesson-common.css` — 各课共用样式
- `js/nn-lesson.js` — 共用工具（坐标变换、网格、单/双损失曲线、线搜索、早停、KaTeX 初始化）
- `js/lesson-01-linear.js` / `js/lesson-02-poly.js` / `js/lesson-03-classify.js` / `js/lesson-04-xor-mlp.js` / `js/lesson-05-l2.js` — 各课逻辑

若用 `file://` 打开，请保持上述路径相对 HTML 不变；需要本地服务时可在项目根执行：`python3 -m http.server 8080`。

| 文件 | 内容 |
|------|------|
| `01-linear-regression.html` | 第一课：线性回归 \(y=kx+b\)，MSE，梯度下降与早停 |
| `02-polynomial-regression.html` | 第二课：多项式回归 / 特征扩展，拟合隐藏二次曲线 |
| `03-logistic-2d.html` | 第三课：二维二分类，sigmoid + 交叉熵，直线决策边界 |
| `04-xor-mlp.html` | 第四课：XOR 式四类高斯团、最小 MLP（2→2→1）、非线性决策区域 |
| `05-l2-regularization.html` | 第五课：高次多项式岭回归、训练/验证 MSE、L2 强度滑杆 |
| `docs/course-roadmap.md` | 后续课题路线图（与已实现课程列表） |
| `js/lesson-03-classify.js` | 第三课逻辑 |
| `js/lesson-04-xor-mlp.js` | 第四课逻辑 |
| `js/lesson-05-l2.js` | 第五课逻辑 |

## 第一课要点

- 手动调节 \(k,b\) 与自动训练、损失曲线、KaTeX 原理与梯度推导

## 第二课要点

- 数据由隐藏二次曲线 + 噪声生成；模型 \(\hat y(x)=\sum_{j=0}^D w_j x^j\)，可调次数 \(D\)
- \(D=1\) 体会欠拟合；\(D\ge 2\) 可拟合曲线；展示 \(\partial L/\partial w_j\) 与特征向量 \(\phi(x)\) 思路

## 第三课要点

- 两类高斯团随机中心；逻辑回归 \(P(y{=}1)=\sigma(w_0+w_1x+w_2y)\)，平均 BCE 损失
- 画布上显示决策边界（\(P=0.5\)）与分类准确率；梯度形式 \((\hat p-y)\phi\)

## 第四课要点

- 四个角上的 XOR 标签高斯团；最小 MLP：\(h_k=\tanh(w_{k1}x+w_{k2}y+b_k)\)，\(\hat p=\sigma(v_1h_1+v_2h_2+c)\)
- 平均 BCE、线搜索步长、早停与第三课一致；画布上浅色底图为 \(P(y{=}1)\) 高低区（非直线可分界面）

## 第五课要点

- 样本分训练（橙）/ 验证（蓝）；模型次数 \(D\) 可远大于真实数据次数，\(\lambda=0\) 时易过拟合
- 损失 \(L_{\mathrm{train}}=\) 训练 MSE \(+\lambda\sum_{j=1}^{D}w_j^2\)（\(w_0\) 不正则）；曲线图分别记录训练与验证 MSE
- 增大 \(\lambda\) 压低 \(\|w_{1:D}\|\)，拟合变平滑，观察验证 MSE 相对训练 MSE 的变化
