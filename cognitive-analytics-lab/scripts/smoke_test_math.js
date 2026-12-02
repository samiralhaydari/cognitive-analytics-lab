global.window = {};
require('../js/math.js');
const M = global.window.MathLab;
const X = [], y = [];
for (let i = 0; i < 100; i++) {
  const cls = i < 50 ? 'A' : 'B';
  const shift = cls === 'A' ? -1.5 : 1.5;
  const a = Math.sin(i * 0.37) + shift;
  const b = 0.8 * a + Math.cos(i * 0.19) * 0.35;
  X.push([a, b, a * 0.5 + b * 0.3]);
  y.push(cls);
}
const p = M.pca(X);
if (p.explained.length !== 3 || !(p.explained[0] > 0.5)) throw new Error('PCA smoke test failed');
const model = M.ldaFit(X, y, 0.01);
const pred = X.map(row => model.predict(row));
const accuracy = pred.filter((v, i) => v === y[i]).length / y.length;
if (accuracy < 0.9) throw new Error(`LDA smoke test failed: ${accuracy}`);
if (model.project(X[0]).length < 1) throw new Error('LDA projection smoke test failed');
console.log(`PCA: PASS (PC1=${(p.explained[0] * 100).toFixed(1)}%)`);
console.log(`LDA: PASS (training smoke accuracy=${(accuracy * 100).toFixed(1)}%)`);
