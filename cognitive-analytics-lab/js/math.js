/* Small dependency-free linear algebra helpers for the teaching application. */
(function () {
  const EPS = 1e-10;
  const mean = values => values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0;
  const median = values => {
    if (!values.length) return 0;
    const s = [...values].sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const quantile = (values, q) => {
    if (!values.length) return 0;
    const s = [...values].sort((a, b) => a - b);
    const pos = (s.length - 1) * q;
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  };
  const std = values => {
    if (values.length < 2) return 0;
    const m = mean(values);
    return Math.sqrt(values.reduce((s, x) => s + (x - m) ** 2, 0) / (values.length - 1));
  };
  const identity = n => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => i === j ? 1 : 0));
  const transpose = A => A[0].map((_, j) => A.map(row => row[j]));
  const matVec = (A, v) => A.map(row => row.reduce((s, x, i) => s + x * v[i], 0));
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const matMul = (A, B) => {
    const BT = transpose(B);
    return A.map(row => BT.map(col => dot(row, col)));
  };
  const addMatrices = (A, B, scaleB = 1) => A.map((r, i) => r.map((v, j) => v + scaleB * B[i][j]));
  const scaleMatrix = (A, s) => A.map(r => r.map(v => v * s));

  function symmetricEigen(input) {
    const n = input.length;
    const A = input.map(r => [...r]);
    const V = identity(n);
    if (n <= 1) return { values: n ? [A[0][0]] : [], vectors: V };
    const maxSweeps = 100;
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      let maxOff = 0;
      for (let p = 0; p < n - 1; p++) {
        for (let q = p + 1; q < n; q++) {
          const apq = A[p][q];
          maxOff = Math.max(maxOff, Math.abs(apq));
          if (Math.abs(apq) < EPS) continue;
          const tau = (A[q][q] - A[p][p]) / (2 * apq);
          const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
          const c = 1 / Math.sqrt(1 + t * t);
          const s = t * c;
          const app = A[p][p], aqq = A[q][q];
          A[p][p] = app - t * apq;
          A[q][q] = aqq + t * apq;
          A[p][q] = 0;
          A[q][p] = 0;
          for (let k = 0; k < n; k++) {
            if (k !== p && k !== q) {
              const akp = A[k][p], akq = A[k][q];
              A[k][p] = A[p][k] = c * akp - s * akq;
              A[k][q] = A[q][k] = s * akp + c * akq;
            }
            const vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
          }
        }
      }
      if (maxOff < 1e-8) break;
    }
    return { values: A.map((r, i) => r[i]), vectors: V };
  }

  function inverse(matrix) {
    const n = matrix.length;
    const A = matrix.map((row, i) => [...row, ...identity(n)[i]]);
    for (let col = 0; col < n; col++) {
      let pivot = col;
      for (let r = col + 1; r < n; r++) {
        if (Math.abs(A[r][col]) > Math.abs(A[pivot][col])) pivot = r;
      }
      if (Math.abs(A[pivot][col]) < 1e-12) throw new Error("Covariance matrix is singular. Increase regularisation or remove redundant features.");
      [A[col], A[pivot]] = [A[pivot], A[col]];
      const div = A[col][col];
      for (let j = 0; j < 2 * n; j++) A[col][j] /= div;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const factor = A[r][col];
        for (let j = 0; j < 2 * n; j++) A[r][j] -= factor * A[col][j];
      }
    }
    return A.map(row => row.slice(n));
  }

  function covarianceMatrix(X) {
    const n = X.length, p = X[0].length;
    const mu = Array.from({ length: p }, (_, j) => mean(X.map(r => r[j])));
    const C = Array.from({ length: p }, () => Array(p).fill(0));
    for (const row of X) {
      for (let i = 0; i < p; i++) {
        const xi = row[i] - mu[i];
        for (let j = i; j < p; j++) C[i][j] += xi * (row[j] - mu[j]);
      }
    }
    for (let i = 0; i < p; i++) for (let j = i; j < p; j++) C[j][i] = C[i][j] = C[i][j] / Math.max(1, n - 1);
    return { covariance: C, mean: mu };
  }

  function pca(X) {
    if (!X.length || X[0].length < 2) throw new Error("PCA needs at least two selected features and two usable rows.");
    const { covariance, mean: mu } = covarianceMatrix(X);
    const eig = symmetricEigen(covariance);
    const order = eig.values.map((v, i) => i).sort((a, b) => eig.values[b] - eig.values[a]);
    const values = order.map(i => Math.max(0, eig.values[i]));
    const vectors = eig.vectors.map(row => order.map(i => row[i]));
    const total = values.reduce((a, b) => a + b, 0) || 1;
    const explained = values.map(v => v / total);
    const centered = X.map(row => row.map((v, j) => v - mu[j]));
    const scores = matMul(centered, vectors);
    return { values, vectors, explained, cumulative: explained.map((_, i) => explained.slice(0, i + 1).reduce((a, b) => a + b, 0)), scores, mean: mu };
  }

  function ldaFit(X, y, ridge = 0.01) {
    if (!X.length || X[0].length < 1) throw new Error("LDA needs at least one selected feature and usable rows.");
    const labels = [...new Set(y)].sort();
    if (labels.length < 2) throw new Error("LDA requires at least two target classes.");
    const n = X.length, p = X[0].length, c = labels.length;
    const globalMean = Array.from({ length: p }, (_, j) => mean(X.map(r => r[j])));
    const classRows = new Map(labels.map(label => [label, []]));
    y.forEach((label, i) => classRows.get(label).push(X[i]));
    const classMeans = new Map();
    for (const label of labels) {
      const rows = classRows.get(label);
      classMeans.set(label, Array.from({ length: p }, (_, j) => mean(rows.map(r => r[j]))));
    }
    const Sw = Array.from({ length: p }, () => Array(p).fill(0));
    const Sb = Array.from({ length: p }, () => Array(p).fill(0));
    for (const label of labels) {
      const rows = classRows.get(label), mu = classMeans.get(label);
      for (const row of rows) {
        for (let i = 0; i < p; i++) {
          const di = row[i] - mu[i];
          for (let j = 0; j < p; j++) Sw[i][j] += di * (row[j] - mu[j]);
        }
      }
      const d = mu.map((v, j) => v - globalMean[j]);
      for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) Sb[i][j] += rows.length * d[i] * d[j];
    }
    const denom = Math.max(1, n - c);
    const pooled = scaleMatrix(Sw, 1 / denom);
    const scale = Math.max(1e-8, pooled.reduce((s, r, i) => s + Math.abs(r[i]), 0) / p);
    const reg = Math.max(1e-8, ridge * scale);
    const regularized = pooled.map((r, i) => r.map((v, j) => v + (i === j ? reg : 0)));
    const invCov = inverse(regularized);
    const weights = new Map(), intercepts = new Map();
    for (const label of labels) {
      const mu = classMeans.get(label);
      const w = matVec(invCov, mu);
      weights.set(label, w);
      intercepts.set(label, -0.5 * dot(mu, w) + Math.log(classRows.get(label).length / n));
    }
    const predict = row => {
      let best = labels[0], bestScore = -Infinity;
      for (const label of labels) {
        const score = dot(row, weights.get(label)) + intercepts.get(label);
        if (score > bestScore) { bestScore = score; best = label; }
      }
      return best;
    };

    // Fisher projection: eigenvectors of Sw^(-1/2) Sb Sw^(-1/2).
    const swEig = symmetricEigen(regularized);
    const swOrder = swEig.values.map((v, i) => i);
    const invSqrt = Array.from({ length: p }, () => Array(p).fill(0));
    for (const k of swOrder) {
      const val = 1 / Math.sqrt(Math.max(reg, swEig.values[k]));
      for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) invSqrt[i][j] += swEig.vectors[i][k] * val * swEig.vectors[j][k];
    }
    const symmetric = matMul(matMul(invSqrt, Sb), invSqrt);
    const projEig = symmetricEigen(symmetric);
    const projOrder = projEig.values.map((v, i) => i).sort((a, b) => projEig.values[b] - projEig.values[a]);
    const dims = Math.max(1, Math.min(c - 1, p, 2));
    const selectedVectors = projEig.vectors.map(row => projOrder.slice(0, dims).map(i => row[i]));
    const projection = matMul(invSqrt, selectedVectors);
    const project = row => matVec(transpose(projection), row.map((v, j) => v - globalMean[j]));
    return { labels, classMeans, globalMean, predict, projection, project, dimensions: dims, ridge: reg };
  }

  window.MathLab = { mean, median, quantile, std, identity, transpose, matVec, dot, matMul, inverse, covarianceMatrix, symmetricEigen, pca, ldaFit };
})();
