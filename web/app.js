// SIGMA ISP Studio — front-end. The hardware table (`state.hw`) is the single
// source of truth: every panel edits it, the shader consumes it, and the server
// packs it straight into a .JFT. Nothing here re-derives the ISP maths except
// the two encoders the panels need (YGAM words, CEQ degrees) whose ports are
// checked against the Python side by the M4 tests.

const TO_TABLE = [0, 1, 2, 4, 3, 5, 8, 6, 7];      // rows -> payload order
const FROM_TABLE = [0, 1, 2, 4, 3, 5, 7, 8, 6];    // payload -> rows
const ORG_H = [0, 2731, 5461, 8192, 10923, 13653, 16384, 19115, 21845, 24576,
  27307, 30037, 32768, 35499, 38229, 40960, 43691, 46421, 49152, 51883,
  54613, 57344, 60075, 62805];
const NEUTRAL_YC = [1225, 2404, 467, -86, 256, 256, -42];
const NEUTRAL_M = [512, 0, 0, 512, 0, 0, 512, 0, 0];
// inv(M709) @ CAM_TO_XYZ_STD quantised to Q9 (payload order; row-major [705,-298,104,-50,627,-65,31,-225,706])
const SIGMA_STD_M = [705, -298, 104, 627, -50, -65, 706, 31, -225];
const NEUTRAL_TONE = (() => {
  const t = new Uint16Array(3 * 2048);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < 2048; i++) t[c * 2048 + i] = Math.round(8190 * Math.min(i / 1918, 1));
  }
  return t;
})();

const state = {
  hw: null,
  sample: null,            // {width, height, data:Float32Array}
  sampleThumb: null,       // strided <=4096 RGB Float32Array for instant panel histograms
  lastScopePixels: null,   // latest RGBA8 from drawScopes() for YGAM output luma histogram
  sampleToken: null,
  sampleKind: null,
  rawWbMode: "camera",
  rawHighlightMode: "clip",
  rawDecodeMode: "auto",
  rawExposureMode: "auto",
  exposureEv: 0,
  wbTemp: 0,
  wbTint: 0,
  wbGain: [1, 1, 1],
  amount: 1,
  nativeSatOn: false,
  nativeSatLevel: 0,
  nativeContrastOn: false,
  nativeContrastLevel: 0,
  nativeContrastTone: null,
  nativeContrastSourceTone: null,
  nativeContrastSeq: 0,
  view: 2,
  split: 0.5,
  displayMode: "srgb22",            // *effective* viewer mode ("srgb22" | "p3_22")
  sourceOutput: "srgb-g22",         // the source LUT's declared output encoding
  ispOutput: "srgb-g22",            // the fit output encoding (viewer + evaluation)
  lastPackage: null,                // last package type returned by /api/export-sd
  fitInputRange: null,              // range the current fit used ("unit" | "fp")
  requestedDisplayMode: "srgb22",   // what the user asked for
  effectiveDisplayMode: "srgb22",
  canvasColorSpace: "srgb",         // what the drawing buffer really is
  cube: null,
  cubeToken: null,
  cubeName: null,
  cubeMetaEdited: false,
  cubeDirectSeq: 0,
  cubeDirectTimer: null,
  fitColorMatrix: null,
  firmware: false,
  calib: [1, 0, 0, 0, 1, 0, 0, 0, 1],   // sensor calibration preset (identity)
  matrixMode: "q9",        // "q9" | "float"
  ceqView: "wheel",        // "wheel" | "curve"
  activeKneeAxis: null,    // 0..3 (+Cb, -Cb, +Cr, -Cr)
  ycSatShape: NEUTRAL_YC.slice(3, 7),
  bypass: { matrix: false, curves: false, ycmat: false, cknee: false, ceq: false, ygam: false },
  waveMode: "parade",      // "parade" | "rgb" | "luma"
  vecZoom: 1,              // 1 | 2
  scopesCollapsed: false,
  advanced: false,         // hardware pipeline + raw decoder switches visible
  scopesHeight: 216,
  zoomMode: "fit",         // "fit" | "1" | "2"
  panX: 0,
  panY: 0,
  stockModes: [],
  stockModeCache: {},
  customLooks: [],
  customLookCache: {},
  lookFilter: "all",       // "all" | "stock" | "custom"
  lookStripCollapsed: false,
  thumbGen: 0,
  compareMode: null,       // { id, name, isp_key, hw, summary, isStock } | null
  compareExplicitlyCleared: false,
  editMeta: { id: null, name: "当前 LUT", isp_key: null, isStock: false, summary: null },
  lookSource: "manual",
  lastFitStats: null,
  lastEvaluation: null,      // the server's evaluation of the last export/fit
  lastEvaluationKey: null,   // hardware fingerprint it was computed for
  fitSeq: 0,                 // stale-response guard for asynchronous fits
  currentLookId: null,
  errors: [],
};

const el = (id) => document.getElementById(id);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const fmt = (v, n = 3) => Number(v).toFixed(n);

function setStatus(text, tone = "") {
  const node = el("status");
  node.textContent = text;
  node.style.color = tone === "error" ? "var(--error)" : tone === "ok" ? "var(--ok)" : "";
}

let toastTimer = null;
function showToast(message, tone = "info", duration = 2600) {
  const node = el("toast");
  if (!node) return;
  node.textContent = message;
  node.className = `toast is-${tone} is-visible`;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    node.classList.remove("is-visible");
    setTimeout(() => {
      if (!node.classList.contains("is-visible")) node.hidden = true;
    }, 180);
  }, duration);
}

function safeCubeStem(name) {
  if (!name) return "studio";
  let stem = String(name).replace(/\\/g, "/").split("/").pop() || "";
  while (/\.cube$/i.test(stem)) stem = stem.replace(/\.cube$/i, "");
  stem = stem.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/\.{2,}/g, "_").replace(/^[._-]+|[._-]+$/g, "");
  return stem || "studio";
}

function fpLIssues(hw) {
  if (!hw) return [];
  const issues = [];
  if (hw.shift !== 0) issues.push(`shift=${hw.shift}（仅支持 0）`);
  for (const name of ["m1", "m2"]) {
    if (hw[name].some((v) => v < -1024 || v > 1023)) issues.push(`${name} 超出 11-bit`);
  }
  let maxTone = 0;
  for (let i = 0; i < hw.tone.length; i++) if (hw.tone[i] > maxTone) maxTone = hw.tone[i];
  if (maxTone > 8190) issues.push("RGB 曲线超出 8190");
  if (hw.knee) {
    const k = hw.knee;
    if (Math.max(k[0], k[2], k[4], k[6]) > 511) issues.push("CKNEE knee 超出 511");
    if (Math.max(k[1], k[3], k[5], k[7]) > 24) issues.push("CKNEE slope 超出 24");
  }
  const hue = hw.ceq[2];
  let sum = 0;
  let minStep = 65536;
  for (let i = 0; i < 24; i++) {
    const st = (hue[(i + 1) % 24] - hue[i] + 65536) % 65536;
    sum += st;
    if (st < minStep) minStep = st;
  }
  if (minStep < 683 || sum !== 65536) issues.push("CEQ 色相步长过窄或逆序");
  return issues;
}

function updateComplianceBadge() {
  const badge = el("complianceBadge");
  const fixBtn = el("fixComplianceBtn");
  if (!badge || !state.hw) return;
  const issues = fpLIssues(state.hw);
  if (issues.length) {
    badge.className = "compliance-pill is-bad";
    badge.textContent = `越界 (${issues.length} 项)`;
    badge.title = issues.join("；");
    if (fixBtn) fixBtn.hidden = false;
  } else {
    badge.className = "compliance-pill is-ok";
    badge.textContent = "fp L 3.02 合规";
    badge.title = "当前硬件表满足 fp L 3.02 全部限制";
    if (fixBtn) fixBtn.hidden = true;
  }
}

function fixComplianceIssues() {
  if (!state.hw) return;
  for (let i = 0; i < state.hw.tone.length; i++) {
    if (state.hw.tone[i] > 8190) state.hw.tone[i] = 8190;
  }
  const hue = state.hw.ceq[2];
  const dh = dhFromWords(hue);
  let alpha = 1.0;
  for (let i = 0; i < 24; i++) {
    const diff = dh[i] - dh[(i + 1) % 24];
    if (15.0 - diff < 3.8 && diff > 0) {
      alpha = Math.min(alpha, (15.0 - 3.8) / diff);
    }
  }
  if (alpha < 1.0) {
    for (let i = 0; i < 24; i++) {
      state.hw.ceq[2][i] = (Math.round(ORG_H[i] + (dh[i] * alpha) * 65536 / 360) + 65536) % 65536;
    }
  }
  syncAll();
  drawScopes();
  showToast("已将硬件表修正至 fp L 3.02 合规边界", "ok", 2000);
}

function updateExportPathPreview() {
  const preview = el("exportPathPreview");
  const nameInput = el("exportName");
  if (!preview || !nameInput) return;
  const stem = safeCubeStem(nameInput.value);
  const isFp = el("cubeInputRange") && el("cubeInputRange").value === "fp";
  const jftTail = isFp ? "_fp.JFT" : ".JFT";
  const nativeSource = el("cubeColorSpace") && el("cubeColorSpace").value === "camera-linear";
  // The server decides the package from the shipped bytes; the preview can only
  // promise fpSup/ when the fit output is the camera's Rec.709 / Gamma 2.4.
  const cameraPossible = selectedIspOutput() === "rec709-gamma24";
  const lastPackage = state.lastPackage;
  const rows = [];
  if (cameraPossible) {
    rows.push(`<div><code>fpSup/LUT/${stem}.cube</code></div>`);
    rows.push(`<div><code>fpSup/LUTDATA/&lt;cam1&gt;${jftTail}</code></div>`);
    rows.push('<div class="meta">仅当交付输入定义与拟合目标一致时才生成相机包；否则服务端返回 studio/ 包</div>');
  } else {
    rows.push(`<div><code>studio/${stem}.cube</code></div>`);
    rows.push(`<div><code>studio/&lt;cam1&gt;${jftTail}</code></div>`);
    rows.push('<div class="meta">2.2 / 非等效定义只能导出 Studio 包，不会写入 fpSup/，相机不能自动重建</div>');
  }
  if (lastPackage) rows.push(`<div class="meta">上次实际包类型：${lastPackage}</div>`);
  if (nativeSource) {
    rows.push('<div class="meta">机内识别标签：rec709 / gamma24（camera-linear 无法在 fp L 枚举中表达；目标拟合仍按 camera-linear 计算）</div>');
  }
  preview.innerHTML = rows.join("");
}

// ------------------------------------------------------------------ hardware
function ygamWords(points) {
  // Port of fpSup/fpSup/lut/jft.py ygam_words (camera-checked 2026-11-04).
  const cdiv = (a, b) => (a >= 0) === (b > 0) ? Math.floor(Math.abs(a) / Math.abs(b))
    : -Math.floor(Math.abs(a) / Math.abs(b));
  const cl = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const p = points.map((v) => Math.round(v));
  const y0 = Math.min(p[0], 0xfff);
  const sl = [cl(cdiv((p[1] - p[0]) * 0x80 + 0x80, 256), 0, 0x3ff)];
  sl.push(cl(cdiv((p[2] - p[0]) * 0x80 + 0x100, 512), 0, 0x3ff));
  for (let i = 3; i < 17; i++) sl.push(cl(cdiv((p[i] - p[i - 2]) * 0x80 + 0x100, 512), 0, 0x3ff));
  const knots = [];
  let prev = y0;
  for (let i = 0; i < 15; i++) { prev = cl(prev + sl[i] + sl[i + 1], 0, 0xfff); knots.push(prev); }
  const last = cl(p[16] - (knots[14] + sl[15]) + 1, 0, 0x3ff);
  const w = [1 | (y0 << 16)];
  const seq = knots.concat([0x1000]);
  for (let i = 0; i < 16; i += 2) w.push(seq[i] | (seq[i + 1] << 16));
  for (let i = 0; i < 16; i += 2) w.push(sl[i] | (sl[i + 1] << 16));
  w.push(last);
  return w;
}

function ygamNodes(words) {
  const q = new Array(17).fill(0);
  q[0] = (words[0] >>> 16) / 4095;
  for (let i = 0; i < 15; i++) {
    const word = words[1 + (i >> 1)];
    q[1 + i] = ((i & 1) ? (word >>> 16) : (word & 0xffff)) / 4095;
  }
  q[16] = (((words[8] & 0xffff) + (words[16] >>> 16) + words[17] - 1) >>> 0) / 4095;
  return q;
}

const NEUTRAL_YGAM = (() => {
  const nodes = [];
  for (let i = 0; i < 17; i++) nodes.push(Math.round(4095 * i / 16));
  return ygamWords(nodes);
})();

function defaultHw() {
  return {
    shift: 0,
    // payload (table) order: R(R,G,B), G(G,R,B), B(B,R,G) -- an identity matrix
    // therefore reads [512,0,0, 512,0,0, 512,0,0], not the row-major arrangement
    m2: NEUTRAL_M.slice(),
    m1: NEUTRAL_M.slice(),
    ycmat: NEUTRAL_YC.slice(),
    ceq: [new Array(24).fill(512), new Array(24).fill(683), ORG_H.slice()],
    ygam: NEUTRAL_YGAM.slice(),
    knee: null,
    tone: new Uint16Array(NEUTRAL_TONE),
  };
}

function effectiveHw() {
  const hw = state.hw;
  if (!hw) return null;
  const b = state.bypass;
  const previewTone = (state.nativeContrastOn && state.nativeContrastTone
    && state.nativeContrastSourceTone === hw.tone)
    ? state.nativeContrastTone
    : hw.tone;
  if (!b.matrix && !b.curves && !b.ycmat && !b.cknee && !b.ceq && !b.ygam && previewTone === hw.tone) {
    return hw;
  }
  return {
    shift: b.matrix ? 0 : hw.shift,
    m2: b.matrix ? NEUTRAL_M : hw.m2,
    m1: b.matrix ? NEUTRAL_M : hw.m1,
    tone: b.curves ? NEUTRAL_TONE : previewTone,
    ycmat: b.ycmat ? NEUTRAL_YC : hw.ycmat,
    knee: b.cknee ? null : hw.knee,
    ceq: b.ceq ? [new Array(24).fill(512), new Array(24).fill(683), ORG_H] : hw.ceq,
    ygam: b.ygam ? NEUTRAL_YGAM : hw.ygam,
  };
}

function rowsOf(payload) { return FROM_TABLE.map((i) => payload[i]); }
function payloadOf(rows) { return TO_TABLE.map((i) => rows[i]); }

function dhFromWords(words) {
  return words.map((w, a) => {
    const org = Math.trunc(a * 2730.6667 + 0.5);
    const d = (((w - org + 32768) & 0xffff) - 32768);
    return d * 0.0054931640625;
  });
}

// ------------------------------------------------------------------ WebGL
const glState = {};

function initGL() {
  const canvas = el("view");
  const gl = canvas.getContext("webgl2", { antialias: false, preserveDrawingBuffer: true });
  if (!gl) throw new Error("WebGL2 is not available");
  if (!gl.getExtension("EXT_color_buffer_float")) {
    // sampling float textures is core; rendering to them is only needed for scopes
  }
  const compile = (type, source) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader) || "shader compile failed");
    }
    return shader;
  };
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, glState.vertSource));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, glState.fragSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program) || "program link failed");
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const uniforms = {};
  const names = ["uImage", "uCal", "uExposure", "uWbGain", "uTone", "uM2", "uM1", "uSplit",
    "uYcmat", "uDh", "uGs", "uGl", "uYgam", "uKneeCb", "uKneeCr", "uKneeOn", "uAmount",
    "uView", "uSplitPos", "uCompare", "uUseCompare", "uDisplayMode", "uOutputEncoding"];
  for (const name of names) uniforms[name] = gl.getUniformLocation(program, name);
  const missing = names.filter((n) => !uniforms[n] && n !== "uImage" && n !== "uCompare");
  if (missing.length) throw new Error("missing uniforms: " + missing.join(", "));
  try {
    if ("drawingBufferColorSpace" in gl) gl.drawingBufferColorSpace = "srgb";
  } catch { /* ignore */ }

  const makeTex = (filter) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  };
  const imageTex = makeTex(gl.NEAREST);
  const toneTex = makeTex(gl.NEAREST);
  const compareToneTex = makeTex(gl.NEAREST);
  const compareTex = makeTex(gl.NEAREST);
  gl.bindTexture(gl.TEXTURE_2D, compareTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
  const compareFbo = gl.createFramebuffer();
  const thumbWidth = 160;
  const thumbHeight = 106;
  const thumbToneTex = makeTex(gl.NEAREST);
  const thumbTex = makeTex(gl.NEAREST);
  gl.bindTexture(gl.TEXTURE_2D, thumbTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, thumbWidth, thumbHeight, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  const thumbFbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, thumbFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, thumbTex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  const thumbPixelBuf = new Uint8Array(thumbWidth * thumbHeight * 4);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

  // float read-back target for the eyedropper: the pre-display Rec.709 2.4 result
  const pickTex = makeTex(gl.NEAREST);
  gl.bindTexture(gl.TEXTURE_2D, pickTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1, 1, 0, gl.RGBA, gl.FLOAT, null);
  const pickFbo = gl.createFramebuffer();
  const floatPickAvailable = Boolean(gl.getExtension("EXT_color_buffer_float"));

  Object.assign(glState, {
    gl, program, uniforms, imageTex, toneTex, compareToneTex, compareTex, compareFbo,
    compareWidth: 0, compareHeight: 0,
    thumbToneTex, thumbTex, thumbFbo, thumbWidth, thumbHeight, thumbPixelBuf, thumbImageData: null,
    pickTex, pickFbo, pickWidth: 0, pickHeight: 0, floatPickAvailable,
    canvas,
  });
}

function isDualCompareView(view = state.view) {
  return view === 9 || view === 10;
}

function syncCanvasSize() {
  const { canvas } = glState;
  if (!canvas || !state.sample) return false;
  const targetW = isDualCompareView() ? state.sample.width * 2 : state.sample.width;
  const targetH = state.sample.height;
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
    return true;
  }
  return false;
}

function uploadSample() {
  const { gl, imageTex } = glState;
  const s = state.sample;
  if (!s) return;
  const rgba = new Float32Array(s.width * s.height * 4);
  for (let i = 0, j = 0; i < s.data.length; i += 3, j += 4) {
    rgba[j] = s.data[i];
    rgba[j + 1] = s.data[i + 1];
    rgba[j + 2] = s.data[i + 2];
    rgba[j + 3] = 1;
  }
  gl.bindTexture(gl.TEXTURE_2D, imageTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, s.width, s.height, 0, gl.RGBA, gl.FLOAT, rgba);
  syncCanvasSize();
  if (state.compareMode) renderCompareTexture();
}

function uploadToneTo(tex, hw) {
  const { gl } = glState;
  if (!hw) return;
  const data = new Float32Array(2048 * 4);
  for (let i = 0; i < 2048; i++) {
    for (let c = 0; c < 3; c++) data[i * 4 + c] = hw.tone[c * 2048 + i] / 8190;
    data[i * 4 + 3] = 1;
  }
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 2048, 1, 0, gl.RGBA, gl.FLOAT, data);
}

function uploadTone() {
  uploadToneTo(glState.toneTex, effectiveHw());
}

// inv(M_709_TO_P3) row-major, matching Python np.linalg.inv(from_xyz_matrix("p3d65") @ to_xyz_matrix("709"))
const M_P3_TO_709 = [
  1.2249401763, -0.2249401763, 0.0,
  -0.0420569547, 1.0420569547, 0.0,
  -0.0196375546, -0.0786360456, 1.0982736001,
];

function displayModeInt(mode = state.displayMode) {
  return mode === "p3_22" ? 2 : 1;
}

function applyDrawingBufferColorSpace(mode) {
  const { gl } = glState;
  if (!gl || !("drawingBufferColorSpace" in gl)) {
    if (mode === "p3_22") {
      showToast("当前浏览器不支持 WebGL drawingBufferColorSpace，已回退到 srgb", "warning", 2800);
    }
    return false;
  }
  const want = mode === "p3_22" ? "display-p3" : "srgb";
  try {
    gl.drawingBufferColorSpace = want;
    if (gl.drawingBufferColorSpace !== want) {
      gl.drawingBufferColorSpace = "srgb";
      if (mode === "p3_22") {
        showToast("当前浏览器不支持 Display P3 画布，已回退到 srgb", "warning", 2800);
      }
      return false;
    }
    return true;
  } catch (_err) {
    try { gl.drawingBufferColorSpace = "srgb"; } catch { /* ignore */ }
    if (mode === "p3_22") {
      showToast("当前浏览器不支持 Display P3 画布，已回退到 srgb", "warning", 2800);
    }
    return false;
  }
}

function setDisplayMode(mode) {
  if (mode !== "srgb22" && mode !== "p3_22") {
    throw new Error(`unsupported displayMode: ${mode}`);
  }
  state.requestedDisplayMode = mode;
  // separation of requested and effective: a rejected P3 request must fall
  // back on *every* surface (canvas, shader mode, buttons, label, thumbnails,
  // eyedropper), never leave the UI claiming P3 while the buffer is sRGB.
  let accepted;
  if (mode === "p3_22") {
    accepted = applyDrawingBufferColorSpace("p3_22");
  } else {
    try { applyDrawingBufferColorSpace("srgb22"); } catch { /* canvas defaults to sRGB */ }
    accepted = true;
  }
  state.displayMode = accepted ? mode : "srgb22";
  state.effectiveDisplayMode = state.displayMode;
  state.canvasColorSpace = accepted && mode === "p3_22" ? "display-p3" : "srgb";
  document.querySelectorAll("#viewerCsSeg .seg-btn").forEach((btn) => {
    const on = btn.dataset.display === state.displayMode;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-pressed", String(on));
    if (btn.dataset.display === mode) btn.dataset.requested = "true";
    else delete btn.dataset.requested;
  });
  draw();
  state.thumbGen += 1;
  clearTimeout(thumbTimer);
  flushThumbnailQueue();
  refreshPixelReadout();
  return state.displayMode;
}

function applyUniforms(
  viewMode = state.view,
  hwOverride = null,
  amountOverride = null,
  useCompareOverride = null,
  displayModeOverride = null,
) {
  const { gl, program, uniforms } = glState;
  const hw = hwOverride || effectiveHw();
  // the payload stores Q9 integers; the chain multiplies camera RGB by the
  // normalised rows, exactly like jf_unpack's "/ 512"
  const scale = 512 * (1 << hw.shift);
  const m2 = rowsOf(hw.m2).map((v) => v / scale);
  const m1 = rowsOf(hw.m1).map((v) => v / scale);
  const split = m1.some((v, i) => v !== m2[i]) ? 1 : 0;
  gl.useProgram(program);
  gl.uniform1i(uniforms.uImage, 0);
  gl.uniform1i(uniforms.uTone, 1);
  gl.uniform1i(uniforms.uCompare, 2);
  const cal = state.calib;
  gl.uniformMatrix3fv(uniforms.uCal, false,
    [cal[0], cal[3], cal[6], cal[1], cal[4], cal[7], cal[2], cal[5], cal[8]]);
  gl.uniform1f(uniforms.uExposure, Math.pow(2, state.exposureEv));
  gl.uniform3fv(uniforms.uWbGain, state.wbGain);
  const m3 = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
  gl.uniformMatrix3fv(uniforms.uM2, false, m3(m2));
  gl.uniformMatrix3fv(uniforms.uM1, false, m3(m1));
  gl.uniform1f(uniforms.uSplit, split);
  // the payload stores [yr, yg, yb, ...]; jf_unpack hands the chain [yr, yb, ...]
  const yc = hw.ycmat;
  gl.uniform1fv(uniforms.uYcmat, [yc[0] / 4096, yc[2] / 4096, yc[1] / 4096,
    yc[3] / 512, yc[4] / 512, yc[5] / 512, yc[6] / 512]);
  gl.uniform1fv(uniforms.uDh, dhFromWords(hw.ceq[2]));
  const nativeSatGain = (!hwOverride && state.nativeSatOn)
    ? Math.max(0, 1 + state.nativeSatLevel * 0.1)
    : 1;
  gl.uniform1fv(uniforms.uGs, hw.ceq[1].map((v) => (v / 683) * nativeSatGain));
  gl.uniform1fv(uniforms.uGl, hw.ceq[0].map((v) => v / 512));
  gl.uniform1fv(uniforms.uYgam, ygamNodes(hw.ygam));
  const k = hw.knee;
  gl.uniform1f(uniforms.uKneeOn, k ? 1 : 0);
  if (k) {
    gl.uniform4fv(uniforms.uKneeCb, [k[0] / 1024, k[1] / 16, k[2] / 1024, k[3] / 16]);
    gl.uniform4fv(uniforms.uKneeCr, [k[4] / 1024, k[5] / 16, k[6] / 1024, k[7] / 16]);
  } else {
    gl.uniform4fv(uniforms.uKneeCb, [8, 1, 8, 1]);
    gl.uniform4fv(uniforms.uKneeCr, [8, 1, 8, 1]);
  }
  gl.uniform1f(uniforms.uAmount, amountOverride === null ? state.amount : amountOverride);
  gl.uniform1i(uniforms.uView, viewMode);
  gl.uniform1f(uniforms.uSplitPos, state.split);
  const useCompare = useCompareOverride === null ? (state.compareMode ? 1 : 0) : useCompareOverride;
  gl.uniform1f(uniforms.uUseCompare, useCompare);
  const dispMode = displayModeOverride === null ? displayModeInt() : displayModeOverride;
  gl.uniform1i(uniforms.uDisplayMode, dispMode);
  gl.uniform1i(uniforms.uOutputEncoding, state.ispOutput === "rec709-gamma24" ? 1 : 0);
}

function renderCompareTexture() {
  const { gl } = glState;
  const s = state.sample;
  if (!gl || !s || !state.compareMode) return;
  if (state.compareMode.isCubeDirect) {
    scheduleDirectCubeRefresh();
    return;
  }
  if (glState.compareIsFloat || glState.compareWidth !== s.width || glState.compareHeight !== s.height) {
    gl.bindTexture(gl.TEXTURE_2D, glState.compareTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, s.width, s.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, glState.compareFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, glState.compareTex, 0);
    glState.compareWidth = s.width;
    glState.compareHeight = s.height;
    glState.compareIsFloat = false;
  }
  uploadToneTo(glState.compareToneTex, state.compareMode.hw);
  gl.bindFramebuffer(gl.FRAMEBUFFER, glState.compareFbo);
  gl.viewport(0, 0, s.width, s.height);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, glState.imageTex);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, glState.compareToneTex);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, glState.imageTex); // placeholder on unit 2 (uUseCompare=0)
  applyUniforms(0, state.compareMode.hw, 1.0, 0.0, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

function draw() {
  const { gl, canvas } = glState;
  if (!state.sample || !state.hw) return;
  const resized = syncCanvasSize();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, glState.imageTex);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, glState.toneTex);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, glState.compareTex);
  applyUniforms(state.view, null, null, state.compareMode ? 1.0 : 0.0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const hw = effectiveHw();
  const bypassed = Object.keys(state.bypass).filter((k) => state.bypass[k]);
  const cmpLabel = state.compareMode
    ? (state.compareMode.isStock !== false ? `原厂 ${state.compareMode.name}` : state.compareMode.name)
    : "";
  const curLabel = state.editMeta?.name || "当前 LUT";
  let cmpPrefix = "";
  if (state.compareMode) {
    if (state.view === 8) cmpPrefix = `上方: ${cmpLabel} | 下方: ${curLabel} · `;
    else if (state.view === 9) cmpPrefix = `并排 A: ${cmpLabel} | B: ${curLabel} · `;
    else if (state.view === 10) cmpPrefix = `蝴蝶 A: ${cmpLabel} | B: ${curLabel} · `;
    else cmpPrefix = `左侧: ${cmpLabel} | 右侧: ${curLabel} · `;
  }
  const viewerTag = state.displayMode === "p3_22" ? "Viewer: 709→P3(2.2)" : "Viewer: 709→sRGB(2.2)";
  el("badge").textContent =
    `${cmpPrefix}${state.sample.width}×${state.sample.height} · ${hw.knee ? "CKNEE on" : "CKNEE off"} · ` +
    `amount ${Math.round(state.amount * 100)}% · ${viewerTag}` +
    (bypassed.length ? ` · Bypass ${bypassed.map((s) => s.toUpperCase()).join(",")}` : "");
  if (resized) applyStageTransform();
  else syncSplitHandlePosition();
  syncAbCornerBadges();
  refreshPixelReadout();
}

// offscreen RGBA8 render of the pure ISP output, used by the scopes and the tests
function renderOffscreen(width, height, viewMode = 0, amount = 1) {
  const { gl } = glState;
  const w = width || state.sample.width;
  const h = height || state.sample.height;
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  if (status !== gl.FRAMEBUFFER_COMPLETE) throw new Error("framebuffer incomplete: " + status);
  gl.viewport(0, 0, w, h);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, glState.imageTex);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, glState.toneTex);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, glState.compareTex);
  applyUniforms(viewMode, null, amount, viewMode === 0 ? 0.0 : (state.compareMode ? 1.0 : 0.0), 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const pixels = new Uint8Array(w * h * 4);
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  // readPixels is bottom-up; flip in place so callers get image row order
  const stride = w * 4;
  const row = new Uint8Array(stride);
  for (let y = 0; y < (h >> 1); y++) {
    const a = y * stride, b = (h - 1 - y) * stride;
    row.set(pixels.subarray(a, a + stride));
    pixels.copyWithin(a, b, b + stride);
    pixels.set(row, b);
  }
  gl.deleteFramebuffer(fbo);
  gl.deleteTexture(tex);
  return { width: w, height: h, data: pixels };
}

// ------------------------------------------------------------------ samples
function buildSampleThumb(data) {
  const total = Math.floor(data.length / 3);
  if (!total) return null;
  const maxSamples = 4096;
  const step = Math.max(1, Math.floor(total / maxSamples));
  const count = Math.ceil(total / step);
  const out = new Float32Array(count * 3);
  for (let i = 0, j = 0; i < total; i += step, j += 3) {
    const s = i * 3;
    out[j] = data[s];
    out[j + 1] = data[s + 1];
    out[j + 2] = data[s + 2];
  }
  return out;
}

function setSampleImage(width, height, data) {
  invalidateDirectCube();
  state.sample = { width, height, data };
  state.sampleThumb = buildSampleThumb(data);
  uploadSample();
  draw();
  if (state.hw) drawCurvePanel();
  el("sampleMeta").textContent = `${width}×${height} 相机线性 RGB`;
  scheduleThumbnailRefresh(120);
  if (state.compareMode && state.compareMode.isCubeDirect) scheduleDirectCubeRefresh(150);
}

const COLORCHECKER_SRGB = [
  [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67], [133, 128, 177],
  [103, 189, 170], [214, 126, 44], [80, 91, 166], [193, 90, 99], [94, 60, 108],
  [157, 188, 64], [224, 163, 46], [56, 61, 150], [70, 148, 73], [175, 54, 60],
  [231, 199, 31], [187, 86, 149], [8, 133, 161], [243, 243, 242], [200, 200, 200],
  [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
];

function srgbByteToLinear(byteVal) {
  const v = byteVal / 255;
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

function hueDegToUnitRgb(deg) {
  const h = (((deg % 360) + 360) % 360) / 60;
  const x = 1 - Math.abs((h % 2) - 1);
  if (h < 1) return [1, x, 0];
  if (h < 2) return [x, 1, 0];
  if (h < 3) return [0, 1, x];
  if (h < 4) return [0, x, 1];
  if (h < 5) return [x, 0, 1];
  return [1, 0, x];
}

const testPatterns = {
  stress() {
    const width = 960, height = 640;
    const out = new Float32Array(width * height * 3);
    out.fill(0.18);

    const setPx = (x, y, r, g, b) => {
      if (x < 0 || x >= width || y < 0 || y >= height) return;
      const i = (y * width + x) * 3;
      out[i] = r; out[i + 1] = g; out[i + 2] = b;
    };
    const fillRect = (x0, y0, w, h, r, g, b) => {
      const x1 = Math.min(width, x0 + w);
      const y1 = Math.min(height, y0 + h);
      for (let y = Math.max(0, y0); y < y1; y++) {
        for (let x = Math.max(0, x0); x < x1; x++) setPx(x, y, r, g, b);
      }
    };

    // 1. Top-Left Core: ColorChecker 24 (6x4, D65 linear light, dark-grey bezel)
    const ccLin = COLORCHECKER_SRGB.map((rgb) => rgb.map(srgbByteToLinear));
    const ccX = 16, ccY = 16, ccW = 456, ccH = 276;
    fillRect(ccX, ccY, ccW, ccH, 0.03, 0.03, 0.03);
    const pad = 8, gap = 4, cellW = 70, cellH = 62;
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 6; col++) {
        const [r, g, b] = ccLin[row * 6 + col];
        fillRect(ccX + pad + col * (cellW + gap), ccY + pad + row * (cellH + gap), cellW, cellH, r, g, b);
      }
    }

    // 2. Top-Right Core: 360° Continuous Hue x Saturation Wheel (24-sector outer ticks)
    const cx = 716, cy = 154, wheelR = 122, tickInner = 124, tickOuter = 131;
    for (let y = cy - tickOuter - 2; y <= cy + tickOuter + 2; y++) {
      for (let x = cx - tickOuter - 2; x <= cx + tickOuter + 2; x++) {
        const dx = x - cx, dy = y - cy;
        const dist = Math.hypot(dx, dy);
        if (dist <= wheelR + 1.2) {
          const angDeg = ((Math.atan2(dy, dx) * 180 / Math.PI) + 360) % 360;
          const sat = clamp(dist / wheelR, 0, 1);
          const hRgb = hueDegToUnitRgb(angDeg);
          const wr = Math.pow(0.5 + sat * (hRgb[0] - 0.5), 2.4);
          const wg = Math.pow(0.5 + sat * (hRgb[1] - 0.5), 2.4);
          const wb = Math.pow(0.5 + sat * (hRgb[2] - 0.5), 2.4);
          if (dist <= wheelR - 0.8) {
            setPx(x, y, wr, wg, wb);
          } else {
            const edgeT = clamp((dist - (wheelR - 0.8)) / 2.0, 0, 1);
            setPx(x, y, wr * (1 - edgeT) + 0.04 * edgeT, wg * (1 - edgeT) + 0.04 * edgeT, wb * (1 - edgeT) + 0.04 * edgeT);
          }
        } else if (dist >= tickInner && dist <= tickOuter) {
          const angDeg = ((Math.atan2(dy, dx) * 180 / Math.PI) + 360) % 360;
          const mod15 = angDeg % 15;
          const dDeg = Math.min(mod15, 15 - mod15);
          const arcPx = (dDeg * Math.PI / 180) * dist;
          if (arcPx < 0.75) {
            const mod90 = angDeg % 90;
            const isMajor = Math.min(mod90, 90 - mod90) < 0.5;
            const v = isMajor ? 0.42 : 0.30;
            setPx(x, y, v, v, v);
          }
        }
      }
    }

    // 3. Mid-Top Strip: Skin Tone Exposure Matrix (6 skin hues, -2.5 EV .. +2.0 EV)
    const skinX = 16, skinY = 304, skinW = 928, skinH = 108;
    fillRect(skinX, skinY, skinW, skinH, 0.03, 0.03, 0.03);
    const skinBases = [
      [0.240, 0.175, 0.155], // Fair Cool
      [0.230, 0.165, 0.125], // Fair Warm
      [0.200, 0.140, 0.095], // East Asian Warm
      [0.165, 0.108, 0.068], // Tan / Wheat
      [0.135, 0.102, 0.064], // Olive
      [0.085, 0.052, 0.034], // Deep Brown
    ];
    const x0Ev = skinX + Math.round((2.5 / 4.5) * (skinW - 1));
    for (let row = 0; row < skinBases.length; row++) {
      const base = skinBases[row];
      const ry0 = skinY + 1 + row * 18;
      const rh = row === skinBases.length - 1 ? 16 : 16;
      for (let x = skinX; x < skinX + skinW; x++) {
        const ev = -2.5 + 4.5 * ((x - skinX) / (skinW - 1));
        const gain = Math.pow(2, ev);
        const r = base[0] * gain, g = base[1] * gain, b = base[2] * gain;
        const isZeroMark = x === x0Ev;
        for (let y = ry0; y < ry0 + rh; y++) {
          if (isZeroMark) {
            setPx(x, y, r * 0.85 + 0.06, g * 0.85 + 0.06, b * 0.85 + 0.06);
          } else {
            setPx(x, y, r, g, b);
          }
        }
      }
    }
    setPx(x0Ev, skinY, 0.45, 0.45, 0.45);
    setPx(x0Ev, skinY + skinH - 1, 0.45, 0.45, 0.45);

    // 4. Mid-Bottom Left: Continuous Grey Ramp (0.0 -> 1.0) + 11-Stop Zone Wedge
    const greyX = 16, greyY = 424, greyW = 456;
    for (let x = greyX; x < greyX + greyW; x++) {
      const v = (x - greyX) / (greyW - 1);
      for (let y = greyY; y < greyY + 58; y++) setPx(x, y, v, v, v);
    }
    fillRect(greyX, greyY + 58, greyW, 4, 0.03, 0.03, 0.03);
    const zones11 = [0.00, 0.01, 0.02, 0.05, 0.10, 0.18, 0.36, 0.60, 0.90, 0.95, 1.00];
    for (let z = 0; z < zones11.length; z++) {
      const zx0 = greyX + Math.floor(z * greyW / 11);
      const zx1 = greyX + Math.floor((z + 1) * greyW / 11);
      const v = zones11[z];
      fillRect(zx0, greyY + 62, Math.max(1, zx1 - zx0 - 1), 60, v, v, v);
      if (z < zones11.length - 1) fillRect(zx1 - 1, greyY + 62, 1, 60, 0.03, 0.03, 0.03);
    }

    // 5. Mid-Bottom Right: 6 Primary/Secondary Exposure Sweeps (R / Y / G / C / B / M)
    const swX = 488, swY = 424, swW = 456, swH = 122;
    fillRect(swX, swY, swW, swH, 0.03, 0.03, 0.03);
    const primaries = [
      [1, 0, 0], [1, 1, 0], [0, 1, 0],
      [0, 1, 1], [0, 0, 1], [1, 0, 1],
    ];
    for (let row = 0; row < primaries.length; row++) {
      const p = primaries[row];
      const py0 = swY + 2 + row * 20;
      for (let x = swX; x < swX + swW; x++) {
        const t = (x - swX) / (swW - 1);
        let r, g, b;
        if (t <= 0.5) {
          const s = t * 2.0;
          r = p[0] * s; g = p[1] * s; b = p[2] * s;
        } else {
          const s = (t - 0.5) * 2.0;
          r = p[0] + (1 - p[0]) * s;
          g = p[1] + (1 - p[1]) * s;
          b = p[2] + (1 - p[2]) * s;
        }
        for (let y = py0; y < py0 + 18; y++) setPx(x, y, r, g, b);
      }
    }

    // 6. Bottom Stress Strip: Near-Black Low-Sat Chroma (0.015 ~ 0.075) + B&W Resolution Target
    const botY = 558, botH = 68;
    const chromaX = 16, chromaW = 756;
    for (let k = 0; k < 12; k++) {
      const bx0 = chromaX + k * 63;
      const ang = (k / 12) * Math.PI * 2;
      const b0 = 0.5 + 0.5 * Math.cos(ang);
      const b1 = 0.5 + 0.5 * Math.cos(ang - 2.0943951);
      const b2 = 0.5 + 0.5 * Math.cos(ang + 2.0943951);
      const yb = Math.max(1e-6, 0.2126 * b0 + 0.7152 * b1 + 0.0722 * b2);
      for (let y = botY; y < botY + botH; y++) {
        const luma = 0.015 + 0.060 * ((y - botY) / (botH - 1));
        const scale = luma / yb;
        const r = luma * 0.65 + (b0 * scale) * 0.35;
        const g = luma * 0.65 + (b1 * scale) * 0.35;
        const b = luma * 0.65 + (b2 * scale) * 0.35;
        for (let x = bx0; x < bx0 + 62; x++) setPx(x, y, r, g, b);
        setPx(bx0 + 62, y, 0.01, 0.01, 0.01);
      }
    }

    const resX = 784, resW = 160;
    fillRect(resX, botY, resW, botH, 0.03, 0.03, 0.03);
    for (let y = botY; y < botY + 33; y++) {
      for (let x = resX; x < resX + 78; x++) {
        const v = (x & 1) ? 0.90 : 0.02;
        setPx(x, y, v, v, v);
      }
      for (let x = resX + 82; x < resX + 160; x++) {
        const v = ((y >> 1) & 1) ? 0.90 : 0.02;
        setPx(x, y, v, v, v);
      }
    }
    for (let y = botY + 35; y < botY + botH; y++) {
      for (let x = resX; x < resX + 78; x++) {
        const v = ((x + y) & 1) ? 0.90 : 0.02;
        setPx(x, y, v, v, v);
      }
      for (let x = resX + 82; x < resX + 160; x++) {
        const v = ((x >> 1) & 1) ? 0.85 : 0.03;
        setPx(x, y, v, v, v);
      }
    }
    fillRect(resX + 111, botY + 44, 20, 15, 0.18, 0.18, 0.18);

    return { width, height, data: out };
  },
  chart() {
    const cols = 6, rows = 4, cw = 96, ch = 96;
    const width = cols * cw, height = rows * ch;
    const out = new Float32Array(width * height * 3);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = Math.floor(y / ch) * cols + Math.floor(x / cw);
        const patch = COLORCHECKER_SRGB[idx % COLORCHECKER_SRGB.length];
        const i = (y * width + x) * 3;
        for (let c = 0; c < 3; c++) out[i + c] = srgbByteToLinear(patch[c]);
      }
    }
    return { width, height, data: out };
  },
  ramp() {
    const width = 768, height = 432;
    const out = new Float32Array(width * height * 3);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 3;
        if (y < height / 2) {
          const v = x / (width - 1);
          out[i] = v; out[i + 1] = v; out[i + 2] = v;
        } else {
          const ang = (x / width) * Math.PI * 2;
          const sat = 0.55 + 0.45 * Math.sin((y - height / 2) / (height / 2) * Math.PI);
          out[i] = 0.5 + 0.5 * sat * Math.cos(ang);
          out[i + 1] = 0.5 + 0.5 * sat * Math.cos(ang - 2.0944);
          out[i + 2] = 0.5 + 0.5 * sat * Math.cos(ang + 2.0944);
        }
      }
    }
    return { width, height, data: out };
  },
  ramp2() {
    const width = 512, height = 384;
    const out = new Float32Array(width * height * 3);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 3;
        const band = Math.floor(x / (width / 16)) / 15;
        out[i] = band; out[i + 1] = band; out[i + 2] = band;
      }
    }
    return { width, height, data: out };
  },
};

// ------------------------------------------------------------------ panels
let scopeTimer = null;
function scheduleScopes(delay = 140) {
  clearTimeout(scopeTimer);
  scopeTimer = setTimeout(() => { drawScopes(); }, delay);
}

function isModuleModified(mod) {
  const hw = state.hw;
  if (!hw) return false;
  if (mod === "matrix") {
    return hw.shift !== 0
      || hw.m2.some((v, i) => v !== NEUTRAL_M[i])
      || hw.m1.some((v, i) => v !== NEUTRAL_M[i]);
  }
  if (mod === "curves") {
    for (let i = 0; i < hw.tone.length; i++) {
      if (hw.tone[i] !== NEUTRAL_TONE[i]) return true;
    }
    return false;
  }
  if (mod === "ycmat") {
    return hw.ycmat.some((v, i) => v !== NEUTRAL_YC[i]);
  }
  if (mod === "cknee") {
    return Boolean(hw.knee);
  }
  if (mod === "ceq") {
    return hw.ceq[0].some((v) => v !== 512)
      || hw.ceq[1].some((v) => v !== 683)
      || hw.ceq[2].some((v, i) => v !== ORG_H[i]);
  }
  if (mod === "ygam") {
    return hw.ygam.some((v, i) => (v >>> 0) !== (NEUTRAL_YGAM[i] >>> 0));
  }
  return false;
}

function updateTabDots() {
  document.querySelectorAll(".tabs button[data-tab]").forEach((btn) => {
    btn.classList.toggle("is-modified", isModuleModified(btn.dataset.tab));
  });
}

function resetModule(mod) {
  if (!state.hw) return;
  const names = {
    matrix: "Matrix",
    curves: "Curves",
    ycmat: "YCMAT",
    cknee: "CKNEE",
    ceq: "CEQ",
    ygam: "YGAM",
  };
  if (mod === "matrix") {
    state.hw.shift = 0;
    state.hw.m2 = NEUTRAL_M.slice();
    state.hw.m1 = NEUTRAL_M.slice();
  } else if (mod === "curves") {
    state.hw.tone = new Uint16Array(NEUTRAL_TONE);
  } else if (mod === "ycmat") {
    state.hw.ycmat = NEUTRAL_YC.slice();
    state.ycSatShape = NEUTRAL_YC.slice(3, 7);
  } else if (mod === "cknee") {
    state.hw.knee = null;
  } else if (mod === "ceq") {
    state.hw.ceq = [new Array(24).fill(512), new Array(24).fill(683), ORG_H.slice()];
  } else if (mod === "ygam") {
    state.hw.ygam = NEUTRAL_YGAM.slice();
  }
  syncAll();
  scheduleScopes(60);
  showToast(`已重置 ${names[mod] || mod} 为中性默认值`, "info", 1800);
}

function clearAllBypass() {
  const hadCurves = state.bypass.curves;
  let changed = false;
  for (const k of Object.keys(state.bypass)) {
    if (state.bypass[k]) {
      state.bypass[k] = false;
      changed = true;
    }
  }
  if (!changed) return;
  document.querySelectorAll(".bypass-btn.is-bypassing").forEach((b) => b.classList.remove("is-bypassing"));
  if (hadCurves) uploadTone();
  draw();
  drawCurvePanel();
  drawYgamPanel();
}

function initModuleToolbars() {
  document.querySelectorAll(".bypass-btn").forEach((btn) => {
    const mod = btn.dataset.bypass;
    const activate = () => {
      if (!state.hw || state.bypass[mod]) return;
      state.bypass[mod] = true;
      btn.classList.add("is-bypassing");
      if (mod === "curves") uploadTone();
      draw();
      if (mod === "curves" || mod === "matrix") drawCurvePanel();
      if (mod === "ygam") drawYgamPanel();
    };
    btn.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      activate();
    });
    btn.addEventListener("keydown", (ev) => {
      if ((ev.key === " " || ev.key === "Enter") && !ev.repeat) {
        ev.preventDefault();
        activate();
      }
    });
    btn.addEventListener("keyup", (ev) => {
      if (ev.key === " " || ev.key === "Enter") clearAllBypass();
    });
    btn.addEventListener("blur", clearAllBypass);
  });
  window.addEventListener("pointerup", clearAllBypass);
  window.addEventListener("pointercancel", clearAllBypass);

  document.querySelectorAll(".reset-module-btn").forEach((btn) => {
    btn.addEventListener("click", () => resetModule(btn.dataset.reset));
  });
}

function syncAll() {
  invalidateEvaluation();
  uploadTone();
  draw();
  drawCurvePanel();
  drawCeqPanel();
  drawYgamPanel();
  drawKneePanel();
  syncMatrixInputs();
  syncYcmat();
  syncKneeInputs();
  updateComplianceBadge();
  updateTabDots();
}

// --- 1. matrix (Q9 integer + float gain dual mode)
function matrixScale() {
  return 512 * (1 << (state.hw ? state.hw.shift : 0));
}

function formatMatrixValue(q9Val) {
  if (state.matrixMode === "float") return (q9Val / matrixScale()).toFixed(3);
  return String(q9Val);
}

function buildMatrixPanel() {
  const wrap = el("matrixInputs");
  wrap.innerHTML = "";
  const labels = ["R←R", "R←G", "R←B", "G←R", "G←G", "G←B", "B←R", "B←G", "B←B"];
  const make = (which, titleText, subTag) => {
    const group = document.createElement("div");
    group.className = "matrix-group";
    group.dataset.group = which;
    const title = document.createElement("h4");
    title.className = "matrix-title";
    const spanTitle = document.createElement("span");
    spanTitle.textContent = titleText;
    const spanSub = document.createElement("span");
    spanSub.className = "matrix-subtag";
    spanSub.textContent = subTag;
    title.append(spanTitle, spanSub);
    const grid = document.createElement("div");
    grid.className = "grid3";
    grid.dataset.which = which;
    const rows = rowsOf(state.hw[which]);
    for (let i = 0; i < 9; i++) {
      const label = document.createElement("label");
      label.textContent = labels[i];
      const input = document.createElement("input");
      input.type = "number";
      input.value = formatMatrixValue(rows[i]);
      input.addEventListener("input", () => {
        const raw = input.value.trim();
        if (raw === "" || raw === "-" || (state.matrixMode === "float" && raw.endsWith("."))) return;
        const parsed = Number(raw);
        if (!Number.isFinite(parsed)) return;
        const v = state.matrixMode === "float"
          ? Math.round(parsed * matrixScale())
          : Math.round(parsed);
        const cur = rowsOf(state.hw[which]);
        cur[i] = v;
        state.hw[which] = payloadOf(cur);
        if (which === "m2" && el("linkMat").checked) {
          state.hw.m1 = state.hw.m2.slice();
        }
        syncMatrixInputs(which, i);
        draw();
        drawCurvePanel();
        updateTabDots();
        scheduleScopes();
      });
      input.addEventListener("blur", () => {
        syncMatrixInputs();
      });
      label.appendChild(input);
      grid.appendChild(label);
    }
    group.append(title, grid);
    return group;
  };
  wrap.appendChild(make("m2", "Matrix 2 (Chroma)", "色度路径"));
  wrap.appendChild(make("m1", "Matrix 1 (Luma)", "亮度路径"));
  syncMatrixInputs();
}

function syncMatrixInputs(activeWhich = null, activeIdx = -1) {
  const linked = el("linkMat").checked;
  const isFloat = state.matrixMode === "float";
  ["m2", "m1"].forEach((which) => {
    const group = el("matrixInputs").querySelector(`.matrix-group[data-group="${which}"]`);
    if (!group) return;
    const rows = rowsOf(state.hw[which]);
    if (which === "m1") group.classList.toggle("is-linked", linked);
    group.querySelectorAll("input").forEach((input, i) => {
      input.min = isFloat ? "-2.0" : "-1024";
      input.max = isFloat ? "2.0" : "1023";
      input.step = isFloat ? "0.005" : "1";
      const isFocusedSame = which === activeWhich && i === activeIdx && document.activeElement === input;
      if (!isFocusedSame) input.value = formatMatrixValue(rows[i]);
      input.disabled = which === "m1" && linked;
      input.classList.toggle("out", rows[i] < -1024 || rows[i] > 1023);
    });
  });
  checkMatrixBounds();
}

function checkMatrixBounds() {
  const bad = [];
  for (const which of ["m2", "m1"]) {
    rowsOf(state.hw[which]).forEach((v, i) => {
      if (v < -1024 || v > 1023) bad.push(`${which.toUpperCase()}[${i}]=${v}`);
    });
  }
  const meta = el("matrixMeta");
  meta.textContent = bad.length
    ? `⚠ 超出 signed 11-bit (-1024..1023): ${bad.join(", ")}`
    : `signed 11-bit Q9 (-1024..1023) · shift ${state.hw ? state.hw.shift : 0} · 1.0 = ${matrixScale()}`;
  meta.style.color = bad.length ? "var(--error)" : "";
  updateComplianceBadge();
}

function applyMatrixPreset(payloadVals, toastText) {
  state.hw.shift = 0;
  state.hw.m2 = payloadVals.slice();
  if (el("linkMat").checked) state.hw.m1 = payloadVals.slice();
  syncMatrixInputs();
  draw();
  drawCurvePanel();
  updateTabDots();
  scheduleScopes();
  showToast(toastText, "info", 1800);
}

function initMatrixPanel() {
  buildMatrixPanel();
  document.querySelectorAll("#matrixModeSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.matrixMode = btn.dataset.matmode;
      document.querySelectorAll("#matrixModeSeg .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      syncMatrixInputs();
    });
  });
  el("matPresetIdentity").addEventListener("click", () => {
    applyMatrixPreset(NEUTRAL_M, "已套用单位矩阵 (I)");
  });
  el("matPresetSigmaStd").addEventListener("click", () => {
    applyMatrixPreset(SIGMA_STD_M, "已套用 SIGMA Standard 基线矩阵 (inv(M709)·CAM_TO_XYZ_STD)");
  });
}

// --- 2. curves (LR / PS / Resolve style)
const curvePoints = () => {
  const ch = Number(el("curveChannel").value);
  const channels = ch === 3 ? [0, 1, 2] : [ch];
  return channels.map((c) => {
    const knots = [];
    for (let k = 0; k < 9; k++) {
      const x = Math.round(k * 2047 / 8);
      knots.push({ x, y: state.hw.tone[c * 2048 + x] });
    }
    return { c, knots };
  });
};

function applyCurveKnots(channels, knots) {
  for (const c of channels) {
    const ys = knots.map((k) => k.y);
    for (let i = 0; i < 2048; i++) {
      const seg = Math.min(7, Math.floor(i * 8 / 2047));
      const x0 = Math.round(seg * 2047 / 8), x1 = Math.round((seg + 1) * 2047 / 8);
      const f = x1 === x0 ? 0 : clamp((i - x0) / (x1 - x0), 0, 1);
      const v = ys[seg] + (ys[seg + 1] - ys[seg]) * f;
      state.hw.tone[c * 2048 + i] = Math.round(clamp(v, 0, 8190));
    }
    // enforce monotone (the hardware table must never decrease)
    for (let i = 1; i < 2048; i++) {
      if (state.hw.tone[c * 2048 + i] < state.hw.tone[c * 2048 + i - 1]) {
        state.hw.tone[c * 2048 + i] = state.hw.tone[c * 2048 + i - 1];
      }
    }
  }
  uploadTone();
  draw();
  drawCurvePanel();
  updateComplianceBadge();
  updateTabDots();
  scheduleScopes();
}

function smoothBins(bins) {
  const out = new Float32Array(bins.length);
  for (let i = 0; i < bins.length; i++) {
    const a = bins[Math.max(0, i - 1)];
    const b = bins[i];
    const c = bins[Math.min(bins.length - 1, i + 1)];
    out[i] = 0.25 * a + 0.5 * b + 0.25 * c;
  }
  return out;
}

function computeCurveHistograms(ch) {
  const thumb = state.sampleThumb;
  const hw = effectiveHw();
  if (!thumb || !hw) return null;
  const bins = 96;
  const inBins = new Float32Array(bins);
  const outBins = new Float32Array(bins);
  const scale = 512 * (1 << hw.shift);
  const m2 = rowsOf(hw.m2).map((v) => v / scale);
  const cal = state.calib;
  const exp = Math.pow(2, state.exposureEv);
  const wg = state.wbGain;
  const tone = hw.tone;
  const n = Math.floor(thumb.length / 3);
  for (let i = 0; i < n; i++) {
    const j = i * 3;
    const xr = thumb[j] * wg[0] * exp;
    const xg = thumb[j + 1] * wg[1] * exp;
    const xb = thumb[j + 2] * wg[2] * exp;
    const cr = cal[0] * xr + cal[1] * xg + cal[2] * xb;
    const cg = cal[3] * xr + cal[4] * xg + cal[5] * xb;
    const cb = cal[6] * xr + cal[7] * xg + cal[8] * xb;
    const mr = m2[0] * cr + m2[1] * cg + m2[2] * cb;
    const mg = m2[3] * cr + m2[4] * cg + m2[5] * cb;
    const mb = m2[6] * cr + m2[7] * cg + m2[8] * cb;
    const ir = clamp(Math.round(mr * 1918), 0, 2047);
    const ig = clamp(Math.round(mg * 1918), 0, 2047);
    const ib = clamp(Math.round(mb * 1918), 0, 2047);
    if (ch === 3) {
      const inIdx = Math.round(0.299 * ir + 0.587 * ig + 0.114 * ib);
      const outY = (0.299 * tone[ir] + 0.587 * tone[2048 + ig] + 0.114 * tone[4096 + ib]) / 8190;
      inBins[clamp(Math.floor((inIdx / 2047) * (bins - 1)), 0, bins - 1)]++;
      outBins[clamp(Math.floor(outY * (bins - 1)), 0, bins - 1)]++;
    } else {
      const idx = ch === 0 ? ir : (ch === 1 ? ig : ib);
      const outV = tone[ch * 2048 + idx] / 8190;
      inBins[clamp(Math.floor((idx / 2047) * (bins - 1)), 0, bins - 1)]++;
      outBins[clamp(Math.floor(outV * (bins - 1)), 0, bins - 1)]++;
    }
  }
  return { inBins: smoothBins(inBins), outBins: smoothBins(outBins) };
}

function drawHistogramArea(ctx, bins, x0, y0, plotW, plotH, fillStyle, strokeStyle) {
  let maxVal = 0;
  for (let i = 0; i < bins.length; i++) if (bins[i] > maxVal) maxVal = bins[i];
  if (maxVal <= 0) return;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(x0, y0 + plotH);
  for (let i = 0; i < bins.length; i++) {
    const px = x0 + (i / (bins.length - 1)) * plotW;
    const norm = Math.sqrt(bins[i] / maxVal);
    const py = y0 + plotH - norm * plotH * 0.72;
    ctx.lineTo(px, py);
  }
  ctx.lineTo(x0 + plotW, y0 + plotH);
  ctx.closePath();
  ctx.fillStyle = fillStyle;
  ctx.fill();
  if (strokeStyle) {
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  ctx.restore();
}

let curveDrag = null;
let curveHover = null;

function drawCurvePanel() {
  const canvas = el("curveCanvas");
  if (!canvas || !state.hw) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height, pad = 16;
  const plotW = w - 2 * pad, plotH = h - 2 * pad;
  ctx.clearRect(0, 0, w, h);

  // subtle background
  ctx.fillStyle = "#0e1013";
  ctx.fillRect(pad, pad, plotW, plotH);

  const ch = Number(el("curveChannel").value);
  const hist = computeCurveHistograms(ch);
  if (hist) {
    const outTint = ch === 0 ? "rgba(220, 82, 74, 0.22)"
      : ch === 1 ? "rgba(63, 182, 121, 0.22)"
      : ch === 2 ? "rgba(59, 130, 246, 0.22)"
      : "rgba(180, 198, 226, 0.20)";
    drawHistogramArea(ctx, hist.inBins, pad, pad, plotW, plotH, "rgba(130, 142, 162, 0.16)");
    drawHistogramArea(ctx, hist.outBins, pad, pad, plotW, plotH, outTint, "rgba(255,255,255,0.12)");
  }

  // 4x4 reference grid (25%, 50%, 75%)
  ctx.strokeStyle = "#22252c";
  ctx.lineWidth = 1;
  for (let g = 1; g < 4; g++) {
    const gx = pad + (g / 4) * plotW;
    const gy = pad + (g / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(gx, pad); ctx.lineTo(gx, pad + plotH);
    ctx.moveTo(pad, gy); ctx.lineTo(pad + plotW, gy);
    ctx.stroke();
  }
  ctx.strokeStyle = "#2d313a";
  ctx.strokeRect(pad, pad, plotW, plotH);

  // 1.0 camera white vertical marker at 1918
  const whiteX = pad + (1918 / 2047) * plotW;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
  ctx.beginPath();
  ctx.moveTo(whiteX, pad);
  ctx.lineTo(whiteX, pad + plotH);
  ctx.stroke();

  // neutral diagonal dashed line (linear camera -> 1918=8190 -> 2047=8190)
  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.26)";
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, pad + plotH);
  ctx.lineTo(whiteX, pad);
  ctx.lineTo(pad + plotW, pad);
  ctx.stroke();
  ctx.restore();

  const hw = effectiveHw();
  const colors = ["#dc524a", "#3fb679", "#3b82f6"];
  const drawToneCurve = (c, alpha, width) => {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = colors[c];
    ctx.lineWidth = width;
    ctx.beginPath();
    for (let i = 0; i < 2048; i += 8) {
      const px = pad + (i / 2047) * plotW;
      const py = pad + plotH - (hw.tone[c * 2048 + i] / 8190) * plotH;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    const lastPx = pad + plotW;
    const lastPy = pad + plotH - (hw.tone[c * 2048 + 2047] / 8190) * plotH;
    ctx.lineTo(lastPx, lastPy);
    ctx.stroke();
    ctx.restore();
  };

  // when a single channel is selected, overlay inactive channels softly underneath
  if (ch < 3) {
    for (const oc of [0, 1, 2]) {
      if (oc !== ch) drawToneCurve(oc, 0.26, 1.15);
    }
  }

  const axes = curvePoints();
  axes.forEach(({ c }) => drawToneCurve(c, 1.0, 1.9));

  // draw control knots for active channel(s)
  const activeIdx = curveDrag ? curveDrag.index : (curveHover ? curveHover.index : -1);
  axes.forEach(({ c, knots }) => {
    knots.forEach((k, idx) => {
      const x = pad + (k.x / 2047) * plotW;
      const y = pad + plotH - (hw.tone[c * 2048 + k.x] / 8190) * plotH;
      const isHot = idx === activeIdx;
      ctx.fillStyle = colors[c];
      ctx.beginPath();
      ctx.arc(x, y, isHot ? 4.8 : 3.2, 0, Math.PI * 2);
      ctx.fill();
      if (isHot) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    });
  });

  // corner coordinate readout when hovering or dragging a knot
  if (activeIdx >= 0 && axes.length) {
    const primaryC = axes[0].c;
    const kx = axes[0].knots[activeIdx].x;
    const ky = hw.tone[primaryC * 2048 + kx];
    const inPct = ((kx / 2047) * 100).toFixed(1);
    const outPct = ((ky / 8190) * 100).toFixed(1);
    const label = `Pt #${activeIdx} · In ${inPct}% → Out ${outPct}% · ${ky}`;
    ctx.save();
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    const tw = ctx.measureText(label).width + 12;
    ctx.fillStyle = "rgba(17, 18, 20, 0.85)";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(pad + 5, pad + 5, tw, 20, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e6e9ef";
    ctx.fillText(label, pad + 11, pad + 18.5);
    ctx.restore();
  }

  canvas._axes = axes;
}

function curveFromEvent(ev) {
  const canvas = el("curveCanvas");
  const rect = canvas.getBoundingClientRect();
  const x = (ev.clientX - rect.left) / rect.width * canvas.width;
  const y = (ev.clientY - rect.top) / rect.height * canvas.height;
  const pad = 16;
  return {
    index: clamp(Math.round((x - pad) / (canvas.width - 2 * pad) * 8), 0, 8),
    value: clamp((canvas.height - pad - y) / (canvas.height - 2 * pad) * 8190, 0, 8190),
    inBounds: x >= 0 && x <= canvas.width && y >= 0 && y <= canvas.height,
  };
}

function setCurveChannel(chVal) {
  el("curveChannel").value = String(chVal);
  document.querySelectorAll("#curveChannelBtns .ch-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.ch === String(chVal));
  });
  drawCurvePanel();
}

function initCurvePanel() {
  const canvas = el("curveCanvas");
  canvas.addEventListener("pointerdown", (ev) => {
    const hit = curveFromEvent(ev);
    curveDrag = { index: hit.index, kx: Math.round(hit.index * 2047 / 8) };
    onCurveDrag(ev);
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (curveDrag) return;
    const hit = curveFromEvent(ev);
    curveHover = hit.inBounds ? { index: hit.index } : null;
    drawCurvePanel();
  });
  canvas.addEventListener("pointerleave", () => {
    if (!curveDrag) { curveHover = null; drawCurvePanel(); }
  });
  canvas.addEventListener("dblclick", (ev) => {
    const hit = curveFromEvent(ev);
    const axes = canvas._axes || curvePoints();
    const channels = axes.map((a) => a.c);
    const knots = axes[0].knots.map((k) => ({ x: k.x, y: k.y }));
    const idx = hit.index;
    const neutralY = Math.round(8190 * Math.min(knots[idx].x / 1918, 1));
    const lo = idx > 0 ? knots[idx - 1].y : 0;
    const hi = idx < 8 ? knots[idx + 1].y : 8190;
    knots[idx].y = clamp(neutralY, lo, hi);
    applyCurveKnots(channels, knots);
  });
  window.addEventListener("pointermove", (ev) => { if (curveDrag) onCurveDrag(ev); });
  window.addEventListener("pointerup", () => {
    if (curveDrag) { curveDrag = null; drawCurvePanel(); }
  });

  document.querySelectorAll("#curveChannelBtns .ch-btn").forEach((btn) => {
    btn.addEventListener("click", () => setCurveChannel(btn.dataset.ch));
  });
  el("curveChannel").addEventListener("change", () => setCurveChannel(el("curveChannel").value));

  el("curveFlat").addEventListener("click", () => {
    const ch = Number(el("curveChannel").value);
    const channels = ch === 3 ? [0, 1, 2] : [ch];
    for (const c of channels) {
      for (let i = 0; i < 2048; i++) {
        state.hw.tone[c * 2048 + i] = NEUTRAL_TONE[i];
      }
    }
    uploadTone();
    draw();
    drawCurvePanel();
    updateComplianceBadge();
    updateTabDots();
    scheduleScopes();
  });
}

function onCurveDrag(ev) {
  if (!curveDrag) return;
  const hit = curveFromEvent(ev);
  const idx = curveDrag.index;
  const axes = el("curveCanvas")._axes || curvePoints();
  const channels = axes.map((a) => a.c);
  const baseKnots = axes[0].knots.map((k, i) => ({
    x: k.x,
    y: Math.round(axes.reduce((s, a) => s + a.knots[i].y, 0) / axes.length),
  }));
  baseKnots[idx].y = Math.round(hit.value);
  for (let i = idx - 1; i >= 0; i--) {
    if (baseKnots[i].y > baseKnots[i + 1].y) baseKnots[i].y = baseKnots[i + 1].y;
  }
  for (let i = idx + 1; i < 9; i++) {
    if (baseKnots[i].y < baseKnots[i - 1].y) baseKnots[i].y = baseKnots[i - 1].y;
  }
  curveDrag = { index: idx, kx: baseKnots[idx].x };
  applyCurveKnots(channels, baseKnots);
}

// --- 3. ycmat (Luma weights + Global Saturation + Chroma coefficients)
const NEUTRAL_CHROMA_NORM = Math.hypot(NEUTRAL_YC[3], NEUTRAL_YC[4], NEUTRAL_YC[5], NEUTRAL_YC[6]);

function syncYcmat() {
  const wrap = el("ycmatSliders");
  const yc = state.hw.ycmat;
  if (!wrap.children.length) {
    const mkSlider = (parent, label, min, max, onInput, onDblClick) => {
      const row = document.createElement("div");
      row.className = "slider yc-slider";
      const name = document.createElement("span");
      name.textContent = label;
      const input = document.createElement("input");
      input.type = "range";
      input.min = min;
      input.max = max;
      input.step = 1;
      const out = document.createElement("output");
      input.addEventListener("input", () => onInput(Number(input.value), out));
      if (onDblClick) {
        input.addEventListener("dblclick", onDblClick);
        input.title = "双击恢复中性值";
      }
      row.append(name, input, out);
      parent.appendChild(row);
      return { input, out };
    };

    // Sub-section 1: Luma weights (Yr / Yg / Yb)
    const lumaSec = document.createElement("div");
    lumaSec.className = "yc-section";
    const lumaHead = document.createElement("div");
    lumaHead.className = "yc-sec-head";
    const lumaTitle = document.createElement("span");
    lumaTitle.className = "yc-sec-title";
    lumaTitle.textContent = "亮度合成权重 (Yr / Yg / Yb)";
    const sumPill = document.createElement("span");
    sumPill.className = "yc-sum-pill";
    lumaHead.append(lumaTitle, sumPill);
    lumaSec.appendChild(lumaHead);

    const yrCtrl = mkSlider(lumaSec, "Yr (红)", 0, 4095, (v) => {
      state.hw.ycmat[0] = clamp(v, 0, Math.max(0, 4096 - state.hw.ycmat[2]));
      state.hw.ycmat[1] = 4096 - state.hw.ycmat[0] - state.hw.ycmat[2];
      onYcmatChanged();
    }, () => {
      state.hw.ycmat[0] = NEUTRAL_YC[0];
      state.hw.ycmat[2] = clamp(state.hw.ycmat[2], 0, 4096 - state.hw.ycmat[0]);
      state.hw.ycmat[1] = 4096 - state.hw.ycmat[0] - state.hw.ycmat[2];
      onYcmatChanged();
    });

    const ybCtrl = mkSlider(lumaSec, "Yb (蓝)", 0, 4095, (v) => {
      state.hw.ycmat[2] = clamp(v, 0, Math.max(0, 4096 - state.hw.ycmat[0]));
      state.hw.ycmat[1] = 4096 - state.hw.ycmat[0] - state.hw.ycmat[2];
      onYcmatChanged();
    }, () => {
      state.hw.ycmat[2] = NEUTRAL_YC[2];
      state.hw.ycmat[0] = clamp(state.hw.ycmat[0], 0, 4096 - state.hw.ycmat[2]);
      state.hw.ycmat[1] = 4096 - state.hw.ycmat[0] - state.hw.ycmat[2];
      onYcmatChanged();
    });

    const ygRow = document.createElement("div");
    ygRow.className = "yc-yg-row";
    const ygLabel = document.createElement("span");
    ygLabel.textContent = "Yg = 4096 − Yr − Yb";
    const ygVal = document.createElement("b");
    ygRow.append(ygLabel, ygVal);
    lumaSec.appendChild(ygRow);

    // Sub-section 2: Chroma matrix + Global Saturation
    const chromaSec = document.createElement("div");
    chromaSec.className = "yc-section";
    const chromaHead = document.createElement("div");
    chromaHead.className = "yc-sec-head";
    const chromaTitle = document.createElement("span");
    chromaTitle.className = "yc-sec-title";
    chromaTitle.textContent = "色度矩阵 (Cb / Cr · Q9)";
    chromaHead.appendChild(chromaTitle);
    chromaSec.appendChild(chromaHead);

    const satCtrl = mkSlider(chromaSec, "全局饱和度", 0, 200, (v) => {
      const targetNorm = (v / 100) * NEUTRAL_CHROMA_NORM;
      const shape = state.ycSatShape;
      const shapeNorm = Math.hypot(shape[0], shape[1], shape[2], shape[3]) || NEUTRAL_CHROMA_NORM;
      const factor = targetNorm / shapeNorm;
      state.hw.ycmat[3] = clamp(Math.round(shape[0] * factor), -511, 511);
      state.hw.ycmat[4] = clamp(Math.round(shape[1] * factor), 0, 1023);
      state.hw.ycmat[5] = clamp(Math.round(shape[2] * factor), 0, 1023);
      state.hw.ycmat[6] = clamp(Math.round(shape[3] * factor), -511, 511);
      onYcmatChanged(true);
    }, () => {
      state.ycSatShape = NEUTRAL_YC.slice(3, 7);
      for (let k = 3; k <= 6; k++) state.hw.ycmat[k] = NEUTRAL_YC[k];
      onYcmatChanged();
    });
    satCtrl.input.closest(".slider").classList.add("yc-sat-slider");

    const chromaSpecs = [
      { idx: 3, label: "Cb_r", min: -511, max: 511 },
      { idx: 4, label: "Cb_b", min: 0, max: 1023 },
      { idx: 5, label: "Cr_r", min: 0, max: 1023 },
      { idx: 6, label: "Cr_b", min: -511, max: 511 },
    ];
    const chromaCtrls = chromaSpecs.map((spec) => mkSlider(chromaSec, spec.label, spec.min, spec.max, (v) => {
      state.hw.ycmat[spec.idx] = clamp(v, spec.min, spec.max);
      const norm = Math.hypot(state.hw.ycmat[3], state.hw.ycmat[4], state.hw.ycmat[5], state.hw.ycmat[6]);
      if (norm > 2) state.ycSatShape = state.hw.ycmat.slice(3, 7);
      onYcmatChanged();
    }, () => {
      state.hw.ycmat[spec.idx] = NEUTRAL_YC[spec.idx];
      state.ycSatShape = state.hw.ycmat.slice(3, 7);
      onYcmatChanged();
    }));

    wrap.append(lumaSec, chromaSec);
    wrap._refs = { yrCtrl, ybCtrl, sumPill, ygVal, satCtrl, chromaCtrls, chromaSpecs };
  }

  const r = wrap._refs;
  const yr = yc[0], yg = yc[1], yb = yc[2];
  const sum = yr + yg + yb;
  r.yrCtrl.input.value = yr;
  r.yrCtrl.out.textContent = `${yr} (${(yr / 4096).toFixed(2)})`;
  r.ybCtrl.input.value = yb;
  r.ybCtrl.out.textContent = `${yb} (${(yb / 4096).toFixed(2)})`;
  r.ygVal.textContent = `${yg} (${(yg / 4096).toFixed(3)})`;
  const sumOk = sum === 4096 && yg >= 0 && yg <= 4095;
  r.sumPill.textContent = sumOk ? `Σ = ${sum}` : `Σ = ${sum} (需 4096)`;
  r.sumPill.classList.toggle("is-bad", !sumOk);

  const curNorm = Math.hypot(yc[3], yc[4], yc[5], yc[6]);
  const satRatio = curNorm / NEUTRAL_CHROMA_NORM;
  r.satCtrl.input.value = String(clamp(Math.round(satRatio * 100), 0, 200));
  r.satCtrl.out.textContent = `${satRatio.toFixed(2)}×`;

  r.chromaSpecs.forEach((spec, idx) => {
    const ctrl = r.chromaCtrls[idx];
    ctrl.input.value = yc[spec.idx];
    ctrl.out.textContent = `${yc[spec.idx]} (${(yc[spec.idx] / 512).toFixed(2)})`;
  });
}

function onYcmatChanged(preserveShape = false) {
  const yc = state.hw.ycmat;
  yc[3] = clamp(yc[3], -511, 511);
  yc[6] = clamp(yc[6], -511, 511);
  yc[4] = clamp(yc[4], 0, 1023);
  yc[5] = clamp(yc[5], 0, 1023);
  if (!preserveShape) {
    const norm = Math.hypot(yc[3], yc[4], yc[5], yc[6]);
    if (norm > 2) state.ycSatShape = yc.slice(3, 7);
  }
  syncYcmat();
  draw();
  updateComplianceBadge();
  updateTabDots();
  scheduleScopes();
}

// --- 4. cknee (Chroma knee with semantic color dots & active axis highlight)
const KNEE_AXES = [
  { name: "+Cb (蓝)", color: "#3b82f6", kIdx: 0, sIdx: 1 },
  { name: "−Cb (黄)", color: "#eab308", kIdx: 2, sIdx: 3 },
  { name: "+Cr (红)", color: "#dc524a", kIdx: 4, sIdx: 5 },
  { name: "−Cr (青)", color: "#22d3ee", kIdx: 6, sIdx: 7 },
];

function syncKneeInputs() {
  const wrap = el("kneeInputs");
  if (!wrap.children.length) {
    const list = document.createElement("div");
    list.className = "knee-axes";
    const cards = [];
    const inputs = new Array(8);
    const readouts = [];

    KNEE_AXES.forEach((axis, axisIdx) => {
      const card = document.createElement("div");
      card.className = "knee-axis-card";

      const head = document.createElement("div");
      head.className = "knee-axis-head";
      const dot = document.createElement("span");
      dot.className = "knee-dot";
      dot.style.background = axis.color;
      const title = document.createElement("span");
      title.textContent = axis.name;
      const vals = document.createElement("span");
      vals.className = "knee-axis-vals";
      head.append(dot, title, vals);

      const fields = document.createElement("div");
      fields.className = "knee-fields";

      const mkNum = (lblText, idx, max) => {
        const lbl = document.createElement("label");
        lbl.className = "knee-field";
        const sp = document.createElement("span");
        sp.textContent = lblText;
        const slider = document.createElement("input");
        slider.type = "range";
        slider.min = "0";
        slider.max = String(max);
        slider.step = "1";
        const num = document.createElement("input");
        num.type = "number";
        num.min = "0";
        num.max = String(max);
        num.step = "1";

        const applyVal = (raw) => {
          if (!state.hw.knee) state.hw.knee = [123, 13, 123, 13, 123, 13, 123, 13];
          state.hw.knee[idx] = clamp(Math.round(Number(raw) || 0), 0, max);
          state.activeKneeAxis = axisIdx;
          syncKneeInputs();
          draw();
          drawKneePanel();
          updateComplianceBadge();
          updateTabDots();
          scheduleScopes();
        };

        slider.addEventListener("input", () => applyVal(slider.value));
        num.addEventListener("input", () => {
          if (num.value.trim() === "") return;
          applyVal(num.value);
        });
        [slider, num].forEach((ctrl) => {
          ctrl.addEventListener("focus", () => {
            state.activeKneeAxis = axisIdx;
            syncKneeInputs();
            drawKneePanel();
          });
          ctrl.addEventListener("blur", () => {
            if (!card.contains(document.activeElement)) {
              state.activeKneeAxis = null;
              syncKneeInputs();
              drawKneePanel();
            }
          });
        });

        lbl.append(sp, slider, num);
        fields.appendChild(lbl);
        inputs[idx] = { slider, num };
      };

      mkNum("Knee", axis.kIdx, 511);
      mkNum("Slope", axis.sIdx, 24);

      card.addEventListener("pointerenter", () => {
        state.activeKneeAxis = axisIdx;
        syncKneeInputs();
        drawKneePanel();
      });
      card.addEventListener("pointerleave", () => {
        if (!card.contains(document.activeElement)) {
          state.activeKneeAxis = null;
          syncKneeInputs();
          drawKneePanel();
        }
      });

      card.append(head, fields);
      list.appendChild(card);
      cards.push(card);
      readouts.push(vals);
    });

    wrap.appendChild(list);
    wrap._refs = { cards, inputs, readouts };
  }

  const { cards, inputs, readouts } = wrap._refs;
  const k = state.hw.knee;
  for (let i = 0; i < 8; i++) {
    const val = k ? k[i] : 0;
    inputs[i].slider.value = String(val);
    if (document.activeElement !== inputs[i].num) inputs[i].num.value = String(val);
  }
  KNEE_AXES.forEach((axis, idx) => {
    cards[idx].classList.toggle("is-active", state.activeKneeAxis === idx);
    if (k) {
      readouts[idx].textContent =
        `K ${(k[axis.kIdx] / 1024).toFixed(3)} · S ${(k[axis.sIdx] / 16).toFixed(2)}`;
    } else {
      readouts[idx].textContent = "关闭";
    }
  });
  el("kneeOn").checked = !!k;
}

function drawKneePanel() {
  const canvas = el("kneeCanvas");
  if (!canvas || !state.hw) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height, padL = 28, padR = 12, padT = 14, padB = 18;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0e1013";
  ctx.fillRect(padL, padT, plotW, plotH);

  // grid
  ctx.strokeStyle = "#22252c";
  ctx.lineWidth = 1;
  for (let g = 1; g <= 3; g++) {
    const gx = padL + (g / 3) * plotW;
    const gy = padT + (g / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + plotH);
    ctx.moveTo(padL, gy); ctx.lineTo(padL + plotW, gy);
    ctx.stroke();
  }
  ctx.strokeStyle = "#2d313a";
  ctx.strokeRect(padL, padT, plotW, plotH);

  // 1:1 no-compression reference dashed line (x in 0..0.6, y in 0..0.8)
  const xMax = 0.6, yMax = 0.8;
  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH - (xMax / yMax) * plotH);
  ctx.stroke();
  ctx.restore();

  // axis labels
  ctx.fillStyle = "#7c828d";
  ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("0.8", 4, padT + 8);
  ctx.fillText("0.4", 4, padT + plotH / 2 + 3);
  ctx.fillText("0.0", 4, padT + plotH);
  ctx.fillText("0", padL, h - 4);
  ctx.fillText("0.3", padL + plotW * 0.5 - 8, h - 4);
  ctx.fillText("0.6", padL + plotW - 18, h - 4);

  const hw = effectiveHw();
  if (!hw.knee) {
    ctx.fillStyle = "#8e939d";
    ctx.font = "11px sans-serif";
    ctx.fillText("CKNEE off（1:1 无压缩直通）", padL + 12, padT + 22);
    return;
  }

  const k = hw.knee;
  const drawAxisCurve = (axis, axisIdx, isActive) => {
    const knee = k[axis.kIdx] / 1024;
    const slope = k[axis.sIdx] / 16;
    ctx.save();
    ctx.globalAlpha = state.activeKneeAxis === null ? 0.92 : (isActive ? 1.0 : 0.26);
    ctx.strokeStyle = axis.color;
    ctx.lineWidth = isActive ? 2.6 : 1.5;
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const x = (i / 120) * xMax;
      const y = x <= knee ? x : knee + (x - knee) * slope;
      const px = padL + (x / xMax) * plotW;
      const py = padT + plotH - clamp(y / yMax, 0, 1.05) * plotH;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // knee inflection point marker
    const kpx = padL + clamp(knee / xMax, 0, 1) * plotW;
    const kpy = padT + plotH - clamp(knee / yMax, 0, 1) * plotH;
    ctx.fillStyle = axis.color;
    ctx.beginPath();
    ctx.arc(kpx, kpy, isActive ? 4.2 : 2.5, 0, Math.PI * 2);
    ctx.fill();
    if (isActive) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.2;
      ctx.stroke();
      const tag = `${axis.name} K=${knee.toFixed(3)} S=${slope.toFixed(2)}`;
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      const tw = ctx.measureText(tag).width + 10;
      ctx.fillStyle = "rgba(17, 18, 20, 0.88)";
      ctx.fillRect(padL + 6, padT + 5, tw, 17);
      ctx.fillStyle = "#f3f4f6";
      ctx.fillText(tag, padL + 11, padT + 17);
    }
    ctx.restore();
  };

  KNEE_AXES.forEach((axis, idx) => {
    if (idx !== state.activeKneeAxis) drawAxisCurve(axis, idx, false);
  });
  if (state.activeKneeAxis !== null) {
    drawAxisCurve(KNEE_AXES[state.activeKneeAxis], state.activeKneeAxis, true);
  }
}

function initKneePanel() {
  el("kneeOn").addEventListener("change", () => {
    state.hw.knee = el("kneeOn").checked ? [123, 13, 123, 13, 123, 13, 123, 13] : null;
    syncKneeInputs();
    draw();
    drawKneePanel();
    updateComplianceBadge();
    updateTabDots();
    scheduleScopes();
  });
}

// --- 5. ceq (24-node professional Hue EQ: Polar Wheel + Resolve Hue-vs-X Curve)
let ceqDrag = null;
let ceqHover = null;

function ceqHueShifts() {
  return dhFromWords(effectiveHw().ceq[2]);
}

function updateCeqReadout(idx) {
  const box = el("ceqReadout");
  if (!box || !state.hw) return;
  if (idx === null || idx === undefined || idx < 0 || idx >= 24) {
    box.textContent = "悬停或拖动任意节点 · 双击节点归位中性";
    return;
  }
  const hw = effectiveHw();
  const dh = dhFromWords(hw.ceq[2])[idx];
  const sat = hw.ceq[1][idx] / 683;
  const lum = hw.ceq[0][idx] / 512;
  const baseDeg = idx * 15;
  const numStr = String(idx + 1).padStart(2, "0");
  const dhSign = dh >= 0 ? "+" : "";
  box.textContent =
    `节点 #${numStr} (${baseDeg}°) · Hue ${dhSign}${dh.toFixed(1)}° · Sat ${sat.toFixed(2)}× · Lum ${lum.toFixed(2)}×`;
}

function ceqStepWarnings(words) {
  return words.map((word, i) => {
    const next = words[(i + 1) % 24];
    return ((next - word + 65536) % 65536) / 65536 * 360;
  });
}

function drawCeqWheel(canvas, ctx) {
  const w = canvas.width, h = canvas.height;
  const cx = w / 2, cy = h / 2, r = Math.min(w, h) / 2 - 26;
  ctx.clearRect(0, 0, w, h);

  // subtle dark disc
  ctx.fillStyle = "#0e1013";
  ctx.beginPath();
  ctx.arc(cx, cy, r * 1.14, 0, Math.PI * 2);
  ctx.fill();

  const mode = el("ceqMode").value;
  // concentric scale rings (0.5x, 1.0x neutral dashed, 1.5x, 2.0x)
  for (const [val, dashed] of [[0.5, false], [1.0, true], [1.5, false], [2.0, false]]) {
    const rr = r * (0.14 + 0.84 * (val / 2.0));
    ctx.save();
    ctx.strokeStyle = dashed ? "rgba(255, 255, 255, 0.28)" : "#23262d";
    if (dashed) ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, rr, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // degree ticks & labels
  ctx.fillStyle = "#6f7682";
  ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
  for (let deg = 0; deg < 360; deg += 60) {
    const a = (deg - 90) * Math.PI / 180;
    ctx.strokeStyle = "#2b2f38";
    ctx.beginPath();
    ctx.moveTo(cx + r * 0.14 * Math.cos(a), cy + r * 0.14 * Math.sin(a));
    ctx.lineTo(cx + r * 0.98 * Math.cos(a), cy + r * 0.98 * Math.sin(a));
    ctx.stroke();
    const lx = cx + (r * 1.21) * Math.cos(a) - 8;
    const ly = cy + (r * 1.21) * Math.sin(a) + 3;
    ctx.fillText(`${deg}°`, lx, ly);
  }

  // outer hue ring
  for (let i = 0; i < 360; i += 2) {
    const a = (i - 90) * Math.PI / 180;
    ctx.strokeStyle = `hsl(${i} 75% 48%)`;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(cx + r * 1.02 * Math.cos(a), cy + r * 1.02 * Math.sin(a));
    ctx.lineTo(cx + r * 1.11 * Math.cos(a), cy + r * 1.11 * Math.sin(a));
    ctx.stroke();
  }

  const hw = effectiveHw();
  const words = hw.ceq[2];
  const sat = hw.ceq[1], lum = hw.ceq[0];
  const nodes = words.map((word, i) => {
    const org = Math.trunc(i * 2730.6667 + 0.5);
    const d = (((word - org + 32768) & 0xffff) - 32768);
    const hue = (i * 15 + d * 360 / 65536 + 360) % 360;
    const valRatio = mode === "lum" ? (lum[i] / 512) : (sat[i] / 683);
    const mag = clamp(valRatio / 2.0, 0, 1);
    const rr = r * (0.14 + 0.84 * mag);
    const a = (hue - 90) * Math.PI / 180;
    return { i, hue, d, x: cx + rr * Math.cos(a), y: cy + rr * Math.sin(a) };
  });

  const steps = ceqStepWarnings(words);
  ctx.lineWidth = 1.6;
  nodes.forEach((n, i) => {
    const next = nodes[(i + 1) % nodes.length];
    ctx.strokeStyle = steps[i] < 4.75 ? "#dc524a" : "#4b5563";
    ctx.beginPath();
    ctx.moveTo(n.x, n.y);
    ctx.lineTo(next.x, next.y);
    ctx.stroke();
  });

  const hotIdx = ceqDrag ? ceqDrag.i : ceqHover;
  nodes.forEach((n) => {
    const isHot = n.i === hotIdx;
    ctx.fillStyle = `hsl(${n.hue.toFixed(0)} 78% ${clamp(48 + (lum[n.i] / 512 - 1) * 35, 22, 76)}%)`;
    ctx.beginPath();
    ctx.arc(n.x, n.y, isHot ? 6.8 : 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = isHot ? "#ffffff" : "rgba(17, 18, 20, 0.7)";
    ctx.lineWidth = isHot ? 1.6 : 1;
    ctx.stroke();
  });

  // center ring label
  ctx.fillStyle = "#8e939d";
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText(mode === "lum" ? "1.0×" : "1.0×", cx, cy + 3);
  ctx.textAlign = "left";

  canvas._nodes = nodes;
  canvas._wheelGeom = { cx, cy, r };
  return steps;
}

function drawCeqCurve(canvas, ctx) {
  const w = canvas.width, h = canvas.height;
  const padL = 36, padR = 12, padT = 14, padB = 30;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = "#0e1013";
  ctx.fillRect(padL, padT, plotW, plotH);

  const mode = el("ceqMode").value;
  const hw = effectiveHw();
  const words = hw.ceq[2];
  const sat = hw.ceq[1], lum = hw.ceq[0];
  const dhs = dhFromWords(words);
  const steps = ceqStepWarnings(words);

  // Y-axis range per mode
  let yMin = 0, yMax = 2.0, neutralVal = 1.0, ticks = [2.0, 1.5, 1.0, 0.5, 0.0];
  let fmtTick = (v) => `${v.toFixed(1)}×`;
  if (mode === "hue") {
    const maxAbs = Math.max(25, ...dhs.map((v) => Math.abs(v)));
    const span = maxAbs > 42 ? 60 : (maxAbs > 28 ? 45 : 30);
    yMin = -span; yMax = span; neutralVal = 0;
    ticks = [span, span / 2, 0, -span / 2, -span];
    fmtTick = (v) => `${v > 0 ? "+" : ""}${Math.round(v)}°`;
  }

  // horizontal grid + scale ticks
  ctx.font = "9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ticks.forEach((tv) => {
    const py = padT + (1 - (tv - yMin) / (yMax - yMin)) * plotH;
    const isNeutral = tv === neutralVal;
    ctx.save();
    ctx.strokeStyle = isNeutral ? "rgba(255, 255, 255, 0.34)" : "#22252c";
    if (isNeutral) ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, py);
    ctx.lineTo(padL + plotW, py);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = isNeutral ? "#cfd3da" : "#7c828d";
    ctx.textAlign = "right";
    ctx.fillText(fmtTick(tv), padL - 4, py + 3);
  });
  ctx.textAlign = "left";

  // vertical hue ticks every 60 deg
  for (let deg = 0; deg <= 360; deg += 60) {
    const gx = padL + (deg / 360) * plotW;
    ctx.strokeStyle = "#1f2229";
    ctx.beginPath();
    ctx.moveTo(gx, padT);
    ctx.lineTo(gx, padT + plotH);
    ctx.stroke();
  }
  ctx.strokeStyle = "#2d313a";
  ctx.strokeRect(padL, padT, plotW, plotH);

  // bottom continuous 0-360 deg rainbow spectrum bar
  const barY = padT + plotH + 5;
  const barH = 10;
  for (let px = 0; px < plotW; px++) {
    const deg = (px / plotW) * 360;
    ctx.fillStyle = `hsl(${deg.toFixed(1)} 80% 50%)`;
    ctx.fillRect(padL + px, barY, 1.5, barH);
  }
  ctx.strokeStyle = "#2d313a";
  ctx.strokeRect(padL, barY, plotW, barH);
  ctx.fillStyle = "#7c828d";
  ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
  for (let deg = 0; deg <= 360; deg += 60) {
    const tx = padL + (deg / 360) * plotW;
    ctx.textAlign = deg === 360 ? "right" : (deg === 0 ? "left" : "center");
    ctx.fillText(`${deg}°`, tx, barY + barH + 11);
  }
  ctx.textAlign = "left";

  const nodes = words.map((word, i) => {
    const rawVal = mode === "hue" ? dhs[i] : (mode === "sat" ? sat[i] / 683 : lum[i] / 512);
    const val = clamp(rawVal, yMin, yMax);
    const x = padL + (i / 24) * plotW;
    const y = padT + (1 - (val - yMin) / (yMax - yMin)) * plotH;
    const hue = (i * 15 + dhs[i] + 360) % 360;
    return { i, hue, x, y, val: rawVal };
  });

  // segments (0..23) + wrap ghost (23 -> 360 deg)
  ctx.lineWidth = 1.8;
  for (let i = 0; i < 23; i++) {
    ctx.strokeStyle = steps[i] < 4.75 ? "#dc524a" : "#60a5fa";
    ctx.beginPath();
    ctx.moveTo(nodes[i].x, nodes[i].y);
    ctx.lineTo(nodes[i + 1].x, nodes[i + 1].y);
    ctx.stroke();
  }
  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = steps[23] < 4.75 ? "#dc524a" : "rgba(96, 165, 250, 0.55)";
  ctx.beginPath();
  ctx.moveTo(nodes[23].x, nodes[23].y);
  ctx.lineTo(padL + plotW, nodes[0].y);
  ctx.stroke();
  ctx.restore();

  const hotIdx = ceqDrag ? ceqDrag.i : ceqHover;
  nodes.forEach((n) => {
    const isHot = n.i === hotIdx;
    ctx.fillStyle = `hsl(${n.hue.toFixed(0)} 82% 56%)`;
    ctx.beginPath();
    ctx.arc(n.x, n.y, isHot ? 6 : 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = isHot ? "#ffffff" : "#111214";
    ctx.lineWidth = isHot ? 1.6 : 1;
    ctx.stroke();
  });

  canvas._nodes = nodes;
  canvas._curveGeom = { padL, padT, plotW, plotH, yMin, yMax };
  return steps;
}

function drawCeqPanel() {
  const canvas = el("ceqCanvas");
  if (!canvas || !state.hw) return;
  const isCurve = state.ceqView === "curve";
  const wantH = isCurve ? 228 : 284;
  if (canvas.height !== wantH) canvas.height = wantH;
  const ctx = canvas.getContext("2d");
  const steps = isCurve ? drawCeqCurve(canvas, ctx) : drawCeqWheel(canvas, ctx);
  const worst = Math.min(...steps);
  el("ceqMeta").textContent =
    `最小相邻步长 ${worst.toFixed(2)}°（安全线 4.75°，硬件下限 3.75° / 683 words）` +
    (worst < 4.75 ? " · 红色连线 = 会走长弧，需拉开" : "");
  el("ceqMeta").style.color = worst < 4.75 ? "var(--error)" : "";
  updateCeqReadout(ceqDrag ? ceqDrag.i : ceqHover);
}

function ceqEvent(ev) {
  const canvas = el("ceqCanvas");
  const rect = canvas.getBoundingClientRect();
  const x = (ev.clientX - rect.left) / rect.width * canvas.width;
  const y = (ev.clientY - rect.top) / rect.height * canvas.height;
  const nodes = canvas._nodes || [];
  let best = null, bestD = 1e9;
  for (const n of nodes) {
    const d = (n.x - x) ** 2 + (n.y - y) ** 2;
    if (d < bestD) { bestD = d; best = n; }
  }
  const cx = canvas.width / 2, cy = canvas.height / 2;
  const ang = Math.atan2(y - cy, x - cx);
  const hue = (ang * 180 / Math.PI + 90 + 360) % 360;
  return {
    node: best,
    dist: Math.sqrt(bestD),
    hue,
    radius: Math.hypot(x - cx, y - cy),
    x,
    y,
    inBounds: x >= 0 && x <= canvas.width && y >= 0 && y <= canvas.height,
  };
}

function resetCeqNode(i) {
  const mode = el("ceqMode").value;
  if (mode === "hue") state.hw.ceq[2][i] = ORG_H[i];
  else if (mode === "sat") state.hw.ceq[1][i] = 683;
  else state.hw.ceq[0][i] = 512;
  draw();
  drawCeqPanel();
  updateComplianceBadge();
  updateTabDots();
  scheduleScopes();
}

function setCeqMode(mode) {
  el("ceqMode").value = mode;
  document.querySelectorAll("#ceqModeSeg .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.ceqmode === mode);
  });
  drawCeqPanel();
}

function initCeqPanel() {
  const canvas = el("ceqCanvas");
  canvas.addEventListener("pointerdown", (ev) => {
    const hit = ceqEvent(ev);
    if (!hit.node) return;
    ceqDrag = { i: hit.node.i };
    ceqHover = hit.node.i;
    onCeqDrag(ev);
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (ceqDrag) return;
    const hit = ceqEvent(ev);
    const nextHover = hit.inBounds && hit.node && hit.dist <= 26 ? hit.node.i : null;
    if (nextHover !== ceqHover) {
      ceqHover = nextHover;
      drawCeqPanel();
    }
  });
  canvas.addEventListener("pointerleave", () => {
    if (!ceqDrag && ceqHover !== null) {
      ceqHover = null;
      drawCeqPanel();
    }
  });
  canvas.addEventListener("dblclick", (ev) => {
    const hit = ceqEvent(ev);
    if (hit.node && hit.dist <= 28) {
      ceqHover = hit.node.i;
      resetCeqNode(hit.node.i);
    }
  });
  window.addEventListener("pointermove", (ev) => { if (ceqDrag) onCeqDrag(ev); });
  window.addEventListener("pointerup", () => {
    if (ceqDrag) { ceqDrag = null; drawCeqPanel(); }
  });

  document.querySelectorAll("#ceqModeSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setCeqMode(btn.dataset.ceqmode));
  });
  el("ceqMode").addEventListener("change", () => setCeqMode(el("ceqMode").value));

  document.querySelectorAll("#ceqViewSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ceqView = btn.dataset.ceqview;
      document.querySelectorAll("#ceqViewSeg .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      drawCeqPanel();
    });
  });
}

function onCeqDrag(ev) {
  const hit = ceqEvent(ev);
  if (!ceqDrag) return;
  const i = ceqDrag.i;
  const mode = el("ceqMode").value;
  const canvas = el("ceqCanvas");

  if (state.ceqView === "curve" && canvas._curveGeom) {
    const { padT, plotH, yMin, yMax } = canvas._curveGeom;
    const frac = clamp(1 - (hit.y - padT) / plotH, 0, 1);
    const val = yMin + frac * (yMax - yMin);
    if (mode === "hue") {
      const org = Math.trunc(i * 2730.6667 + 0.5);
      const d = Math.round(val / 360 * 65536);
      state.hw.ceq[2][i] = (org + d + 65536) % 65536;
    } else if (mode === "sat") {
      state.hw.ceq[1][i] = Math.round(clamp(683 * val, 0, 65535));
    } else {
      state.hw.ceq[0][i] = Math.round(clamp(512 * val, 0, 65535));
    }
  } else {
    const r = canvas._wheelGeom ? canvas._wheelGeom.r : (Math.min(canvas.width, canvas.height) / 2 - 26);
    if (mode === "hue") {
      const org = Math.trunc(i * 2730.6667 + 0.5);
      const target = Math.round(hit.hue * 65536 / 360) % 65536;
      state.hw.ceq[2][i] = (org + (((target - org + 32768) & 0xffff) - 32768) + 65536) % 65536;
    } else {
      const mag = clamp((hit.radius / r - 0.14) / 0.84, 0, 1.5);
      const mult = mag * 2.0;
      if (mode === "sat") state.hw.ceq[1][i] = Math.round(clamp(683 * mult, 0, 65535));
      else state.hw.ceq[0][i] = Math.round(clamp(512 * mult, 0, 65535));
    }
  }
  draw();
  drawCeqPanel();
  updateComplianceBadge();
  updateTabDots();
  scheduleScopes();
}

// --- 6. ygam (17-node tone curve with output luma histogram + presets)
let ygamDrag = null;
let ygamHover = null;

function computeYgamOutHistogram() {
  const data = state.lastScopePixels;
  if (!data || !data.length) return null;
  const bins = 96;
  const counts = new Float32Array(bins);
  for (let i = 0; i < data.length; i += 4) {
    const y = (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]) / 255;
    counts[clamp(Math.floor(y * (bins - 1)), 0, bins - 1)]++;
  }
  return smoothBins(counts);
}

function drawYgamPanel() {
  const canvas = el("ygamCanvas");
  if (!canvas || !state.hw) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height, pad = 16;
  const plotW = w - 2 * pad, plotH = h - 2 * pad;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#0e1013";
  ctx.fillRect(pad, pad, plotW, plotH);

  // output luminance histogram behind grid
  const lumaBins = computeYgamOutHistogram();
  if (lumaBins) {
    drawHistogramArea(ctx, lumaBins, pad, pad, plotW, plotH,
      "rgba(148, 163, 184, 0.20)", "rgba(226, 232, 240, 0.14)");
  }

  // 4x4 grid
  ctx.strokeStyle = "#22252c";
  ctx.lineWidth = 1;
  for (let g = 1; g < 4; g++) {
    const gx = pad + (g / 4) * plotW;
    const gy = pad + (g / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(gx, pad); ctx.lineTo(gx, pad + plotH);
    ctx.moveTo(pad, gy); ctx.lineTo(pad + plotW, gy);
    ctx.stroke();
  }
  ctx.strokeStyle = "#2d313a";
  ctx.strokeRect(pad, pad, plotW, plotH);

  // neutral diagonal dashed line
  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.26)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad, pad + plotH);
  ctx.lineTo(pad + plotW, pad);
  ctx.stroke();
  ctx.restore();

  const hw = effectiveHw();
  const nodes = ygamNodes(hw.ygam);
  ctx.strokeStyle = "#3b82f6";
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  nodes.forEach((v, i) => {
    const x = pad + (i / 16) * plotW;
    const y = pad + plotH - clamp(v, 0, 1) * plotH;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const activeIdx = ygamDrag ? ygamDrag.i : (ygamHover !== null ? ygamHover : -1);
  nodes.forEach((v, i) => {
    const x = pad + (i / 16) * plotW;
    const y = pad + plotH - clamp(v, 0, 1) * plotH;
    const isHot = i === activeIdx;
    ctx.fillStyle = "#3b82f6";
    ctx.beginPath();
    ctx.arc(x, y, isHot ? 4.8 : 3, 0, Math.PI * 2);
    ctx.fill();
    if (isHot) {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
  });

  if (activeIdx >= 0 && activeIdx < 17) {
    const code = Math.round(clamp(nodes[activeIdx], 0, 1) * 4095);
    const label = `Pt #${activeIdx} · In ${(activeIdx / 16 * 100).toFixed(1)}% → Out ${(nodes[activeIdx] * 100).toFixed(1)}% · ${code}`;
    ctx.save();
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    const tw = ctx.measureText(label).width + 12;
    ctx.fillStyle = "rgba(17, 18, 20, 0.85)";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(pad + 5, pad + 5, tw, 20, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e6e9ef";
    ctx.fillText(label, pad + 11, pad + 18.5);
    ctx.restore();
  }
}

function applyYgamPreset(points, label) {
  for (let k = 1; k < 17; k++) if (points[k] < points[k - 1]) points[k] = points[k - 1];
  state.hw.ygam = ygamWords(points);
  draw();
  drawYgamPanel();
  updateComplianceBadge();
  updateTabDots();
  scheduleScopes(60);
  if (label) showToast(`已应用 YGAM 预设：${label}`, "info", 1800);
}

function initYgamPanel() {
  const canvas = el("ygamCanvas");
  const pick = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const x = (ev.clientX - rect.left) / rect.width * canvas.width;
    const y = (ev.clientY - rect.top) / rect.height * canvas.height;
    const pad = 16;
    const i = clamp(Math.round((x - pad) / (canvas.width - 2 * pad) * 16), 0, 16);
    const v = clamp((canvas.height - pad - y) / (canvas.height - 2 * pad), 0, 1);
    return { i, v, inBounds: x >= 0 && x <= canvas.width && y >= 0 && y <= canvas.height };
  };
  canvas.addEventListener("pointerdown", (ev) => {
    const p = pick(ev);
    ygamDrag = { i: p.i };
    onYgamDrag(ev);
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (ygamDrag) return;
    const p = pick(ev);
    ygamHover = p.inBounds ? p.i : null;
    drawYgamPanel();
  });
  canvas.addEventListener("pointerleave", () => {
    if (!ygamDrag) { ygamHover = null; drawYgamPanel(); }
  });
  canvas.addEventListener("dblclick", (ev) => {
    const p = pick(ev);
    const points = ygamNodes(state.hw.ygam).map((n) => Math.round(n * 4095));
    const neutral = Math.round(4095 * p.i / 16);
    const lo = p.i > 0 ? points[p.i - 1] : 0;
    const hi = p.i < 16 ? points[p.i + 1] : 4095;
    points[p.i] = clamp(neutral, lo, hi);
    applyYgamPreset(points);
  });
  window.addEventListener("pointermove", (ev) => { if (ygamDrag) onYgamDrag(ev); });
  window.addEventListener("pointerup", () => {
    if (ygamDrag) { ygamDrag = null; drawYgamPanel(); }
  });

  el("ygamPresetLinear").addEventListener("click", () => {
    applyYgamPreset(Array.from({ length: 17 }, (_, i) => Math.round(4095 * i / 16)), "线性拉直");
  });
  el("ygamPresetSoftS").addEventListener("click", () => {
    const pts = Array.from({ length: 17 }, (_, i) => {
      const t = i / 16;
      return clamp(Math.round(4095 * (t - 0.055 * Math.sin(2 * Math.PI * t))), 0, 4095);
    });
    applyYgamPreset(pts, "轻柔 S 曲线");
  });
  el("ygamPresetFilmLift").addEventListener("click", () => {
    const pts = Array.from({ length: 17 }, (_, i) => {
      const t = i / 16;
      const v = 0.05 * (1 - t) * (1 - t) + t + 0.025 * Math.sin(Math.PI * t);
      return clamp(Math.round(4095 * v), 0, 4095);
    });
    applyYgamPreset(pts, "电影暗部微抬");
  });
}

function onYgamDrag(ev) {
  if (!ygamDrag) return;
  const canvas = el("ygamCanvas");
  const rect = canvas.getBoundingClientRect();
  const y = (ev.clientY - rect.top) / rect.height * canvas.height;
  const pad = 16;
  const i = ygamDrag.i;
  const v = clamp((canvas.height - pad - y) / (canvas.height - 2 * pad), 0, 1);
  const points = ygamNodes(state.hw.ygam).map((n) => Math.round(n * 4095));
  points[i] = Math.round(v * 4095);
  for (let k = i - 1; k >= 0; k--) if (points[k] > points[k + 1]) points[k] = points[k + 1];
  for (let k = i + 1; k < 17; k++) if (points[k] < points[k - 1]) points[k] = points[k - 1];
  state.hw.ygam = ygamWords(points);
  draw();
  drawYgamPanel();
  updateComplianceBadge();
  updateTabDots();
  scheduleScopes();
}

// ------------------------------------------------------------------ scopes (DaVinci Resolve broadcast style)
const scopeBuffers = {
  wave: document.createElement("canvas"),
  vec: document.createElement("canvas"),
};

function resizeScopeCanvases() {
  if (state.scopesCollapsed) return;
  for (const id of ["hist", "wave"]) {
    const canvas = el(id);
    if (!canvas || !canvas.parentElement) continue;
    const w = Math.max(180, Math.round(canvas.parentElement.clientWidth));
    const h = Math.max(96, Math.round(canvas.parentElement.clientHeight));
    if (w > 0 && h > 0 && (canvas.width !== w || canvas.height !== h)) {
      canvas.width = w;
      canvas.height = h;
    }
  }
  const vecCanvas = el("vec");
  if (vecCanvas && vecCanvas.parentElement) {
    const size = Math.max(110, Math.round(Math.min(
      vecCanvas.parentElement.clientWidth,
      vecCanvas.parentElement.clientHeight,
    )));
    if (size > 0 && (vecCanvas.width !== size || vecCanvas.height !== size)) {
      vecCanvas.width = size;
      vecCanvas.height = size;
    }
  }
}

function drawScopes() {
  if (!state.sample || state.scopesCollapsed) return;
  resizeScopeCanvases();
  const targetW = 320;
  const targetH = Math.max(1, Math.round(state.sample.height / state.sample.width * targetW));
  const { data, width, height } = renderOffscreen(targetW, targetH, 0, state.amount);
  state.lastScopePixels = data;
  const histCanvas = el("hist");
  const waveCanvas = el("wave");
  const vecCanvas = el("vec");
  const hist = histCanvas.getContext("2d");
  const wave = waveCanvas.getContext("2d");
  const vec = vecCanvas.getContext("2d");
  for (const [ctx, canvas] of [[hist, histCanvas], [wave, waveCanvas], [vec, vecCanvas]]) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#0e1013";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  drawHistogram(hist, histCanvas, data, width, height);
  drawWaveform(wave, waveCanvas, data, width, height);
  drawVectorscope(vec, vecCanvas, data, width, height);
  el("scopeMeta").textContent = `${width}×${height} ISP · ${state.vecZoom}×`;
  if (state.hw) drawYgamPanel();
}

function smoothBins5(bins) {
  const n = bins.length;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = bins[Math.max(0, i - 2)];
    const b = bins[Math.max(0, i - 1)];
    const c = bins[i];
    const d = bins[Math.min(n - 1, i + 1)];
    const e = bins[Math.min(n - 1, i + 2)];
    out[i] = (a + 4 * b + 6 * c + 4 * d + e) / 16;
  }
  return out;
}

function traceSmoothCurve(ctx, bins, x0, y0, plotW, plotH, top, closeToBottom) {
  const n = bins.length;
  const pts = new Array(n);
  for (let i = 0; i < n; i++) {
    const px = x0 + (i / (n - 1)) * plotW;
    const norm = Math.pow(clamp(bins[i] / top, 0, 1), 0.58);
    const py = y0 + plotH - norm * (plotH - 2);
    pts[i] = [px, py];
  }
  ctx.beginPath();
  if (closeToBottom) {
    ctx.moveTo(x0, y0 + plotH);
    ctx.lineTo(pts[0][0], pts[0][1]);
  } else {
    ctx.moveTo(pts[0][0], pts[0][1]);
  }
  for (let i = 0; i < n - 1; i++) {
    const mx = (pts[i][0] + pts[i + 1][0]) * 0.5;
    const my = (pts[i][1] + pts[i + 1][1]) * 0.5;
    ctx.quadraticCurveTo(pts[i][0], pts[i][1], mx, my);
  }
  ctx.lineTo(pts[n - 1][0], pts[n - 1][1]);
  if (closeToBottom) {
    ctx.lineTo(x0 + plotW, y0 + plotH);
    ctx.closePath();
  }
}

function drawHistogram(ctx, canvas, data, w, h) {
  if (canvas.width < 20 || canvas.height < 20) return;
  const bins = 128;
  const raw = [
    new Float32Array(bins),
    new Float32Array(bins),
    new Float32Array(bins),
    new Float32Array(bins), // Luma
  ];
  let shadowClip = 0;
  let highlightClip = 0;
  const totalPx = data.length >> 2;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    raw[0][Math.min(bins - 1, r >> 1)]++;
    raw[1][Math.min(bins - 1, g >> 1)]++;
    raw[2][Math.min(bins - 1, b >> 1)]++;
    const y8 = Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b);
    raw[3][Math.min(bins - 1, y8 >> 1)]++;
    if (r <= 1 && g <= 1 && b <= 1) shadowClip++;
    if (r >= 254 && g >= 254 && b >= 254) highlightClip++;
  }

  const clipMeta = el("histClipMeta");
  if (clipMeta && totalPx > 0) {
    const bPct = (shadowClip / totalPx) * 100;
    const wPct = (highlightClip / totalPx) * 100;
    const worst = Math.max(bPct, wPct);
    clipMeta.textContent = `黑 ${bPct.toFixed(1)}% · 白 ${wPct.toFixed(1)}%`;
    clipMeta.classList.toggle("is-warn", worst > 1.0 && worst <= 5.0);
    clipMeta.classList.toggle("is-danger", worst > 5.0);
  }

  const counts = raw.map((b) => smoothBins5(smoothBins5(b)));
  const padL = 8, padR = 8, padT = 8, padB = 16;
  const plotW = canvas.width - padL - padR;
  const plotH = canvas.height - padT - padB;

  // horizontal subtle hairlines (25%, 50%, 75%)
  ctx.strokeStyle = "#191c22";
  ctx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75]) {
    const gy = Math.round(padT + frac * plotH) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + plotW, gy);
    ctx.stroke();
  }

  // vertical 0% / 25% / 50% / 75% / 100% dashed grid + labels
  ctx.save();
  ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
  for (const pct of [0, 25, 50, 75, 100]) {
    const gx = Math.round(padL + (pct / 100) * plotW) + 0.5;
    ctx.strokeStyle = pct === 0 || pct === 100 ? "#2a2f3a" : "#222630";
    ctx.setLineDash(pct === 0 || pct === 100 ? [] : [3, 3]);
    ctx.beginPath();
    ctx.moveTo(gx, padT);
    ctx.lineTo(gx, padT + plotH);
    ctx.stroke();
    ctx.fillStyle = "#6f7682";
    ctx.textAlign = pct === 0 ? "left" : (pct === 100 ? "right" : "center");
    ctx.fillText(`${pct}%`, gx, padT + plotH + 11);
  }
  ctx.restore();

  let top = 1;
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < bins; i++) if (counts[c][i] > top) top = counts[c][i];
  }

  const fills = ["rgba(239, 68, 68, 0.48)", "rgba(34, 197, 94, 0.48)", "rgba(59, 130, 246, 0.48)"];
  const strokes = ["rgba(239, 68, 68, 0.9)", "rgba(34, 197, 94, 0.9)", "rgba(59, 130, 246, 0.9)"];
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  for (let c = 0; c < 3; c++) {
    traceSmoothCurve(ctx, counts[c], padL, padT, plotW, plotH, top, true);
    ctx.fillStyle = fills[c];
    ctx.fill();
    traceSmoothCurve(ctx, counts[c], padL, padT, plotW, plotH, top, false);
    ctx.strokeStyle = strokes[c];
    ctx.lineWidth = 1.15;
    ctx.stroke();
  }
  ctx.restore();

  // thin Luma contour overlay
  ctx.save();
  let lumaTop = top;
  for (let i = 0; i < bins; i++) if (counts[3][i] > lumaTop) lumaTop = counts[3][i];
  traceSmoothCurve(ctx, counts[3], padL, padT, plotW, plotH, lumaTop, false);
  ctx.strokeStyle = "rgba(241, 245, 249, 0.76)";
  ctx.lineWidth = 1.1;
  ctx.stroke();
  ctx.restore();
}

function drawWaveform(ctx, canvas, data, w, h) {
  if (canvas.width < 40 || canvas.height < 30) return;
  const padL = 26, padR = 8, padT = 8, padB = 7;
  const plotW = Math.max(12, canvas.width - padL - padR);
  const plotH = Math.max(12, canvas.height - padT - padB);
  const mode = state.waveMode || "parade";

  // IRE graticule: 0 / 20 / 40 / 50 / 60 / 80 / 100 + 18% mid-grey reference
  ctx.save();
  ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  const ireTicks = [100, 80, 60, 50, 40, 20, 0];
  for (const ire of ireTicks) {
    const gy = Math.round(padT + (1 - ire / 100) * (plotH - 1)) + 0.5;
    const isMajor = ire === 0 || ire === 50 || ire === 100;
    ctx.strokeStyle = isMajor ? "rgba(148, 163, 184, 0.24)" : "rgba(148, 163, 184, 0.13)";
    ctx.setLineDash(ire === 0 || ire === 100 ? [] : [3, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + plotW, gy);
    ctx.stroke();
    ctx.fillStyle = isMajor ? "#94a3b8" : "#6b7280";
    ctx.fillText(String(ire), padL - 4, gy + 3);
  }
  // 18% display-linear mid-grey in the current output code (45.87 IRE at 2.2,
  // 48.95 IRE when the explicit legacy 2.4 output is selected)
  const midGreyGamma = (state.ispOutput === "rec709-gamma24") ? 2.4 : 2.2;
  const midGreyIre = Math.pow(0.18, 1 / midGreyGamma) * 100;
  const midY = Math.round(padT + (1 - midGreyIre / 100) * (plotH - 1)) + 0.5;
  ctx.strokeStyle = "rgba(217, 155, 56, 0.30)";
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, midY);
  ctx.lineTo(padL + plotW, midY);
  ctx.stroke();
  ctx.fillStyle = "rgba(217, 155, 56, 0.65)";
  ctx.textAlign = "right";
  ctx.font = "8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText("18%", padL + plotW - 2, midY - 2);
  ctx.restore();

  const buf = scopeBuffers.wave;
  if (buf.width !== plotW || buf.height !== plotH) {
    buf.width = plotW;
    buf.height = plotH;
  }
  const bctx = buf.getContext("2d");
  const img = bctx.createImageData(plotW, plotH);
  const pxData = img.data;
  const ref = Math.max(4, h * 0.055);
  const density = (cnt) => 1 - Math.exp(-Math.pow(cnt / ref, 0.58));

  if (mode === "parade") {
    const gap = 4;
    const segW = Math.max(4, Math.floor((plotW - 2 * gap) / 3));
    const acc = [
      new Float32Array(segW * plotH),
      new Float32Array(segW * plotH),
      new Float32Array(segW * plotH),
    ];
    // channel dividers + corner tags
    ctx.save();
    ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
    const chLabels = [["R", "#f87171"], ["G", "#4ade80"], ["B", "#60a5fa"]];
    for (let ch = 0; ch < 3; ch++) {
      const xOff = ch * (segW + gap);
      if (ch > 0) {
        ctx.strokeStyle = "#242832";
        ctx.beginPath();
        ctx.moveTo(padL + xOff - gap / 2, padT);
        ctx.lineTo(padL + xOff - gap / 2, padT + plotH);
        ctx.stroke();
      }
      ctx.fillStyle = chLabels[ch][1];
      ctx.fillText(chLabels[ch][0], padL + xOff + 3, padT + 9);
    }
    ctx.restore();

    for (let cx = 0; cx < segW; cx++) {
      const sx = Math.min(w - 1, Math.floor((cx / segW) * w));
      for (let y = 0; y < h; y++) {
        const idx = (y * w + sx) * 4;
        for (let ch = 0; ch < 3; ch++) {
          const pyF = (1 - data[idx + ch] / 255) * (plotH - 1);
          const py0 = Math.floor(pyF);
          const f = pyF - py0;
          acc[ch][py0 * segW + cx] += 1 - f;
          if (py0 + 1 < plotH) acc[ch][(py0 + 1) * segW + cx] += f;
        }
      }
    }
    for (let ch = 0; ch < 3; ch++) {
      const xOff = ch * (segW + gap);
      const a = acc[ch];
      for (let py = 0; py < plotH; py++) {
        const rowOff = py * plotW;
        const aRow = py * segW;
        for (let cx = 0; cx < segW; cx++) {
          const cnt = a[aRow + cx];
          if (cnt <= 0.01) continue;
          const d = density(cnt);
          const d2 = d * d;
          const j = (rowOff + xOff + cx) * 4;
          if (ch === 0) {
            pxData[j] = Math.round(235 * d + 20 * d2);
            pxData[j + 1] = Math.round(52 * d + 75 * d2);
            pxData[j + 2] = Math.round(48 * d + 62 * d2);
          } else if (ch === 1) {
            pxData[j] = Math.round(40 * d + 72 * d2);
            pxData[j + 1] = Math.round(230 * d + 25 * d2);
            pxData[j + 2] = Math.round(82 * d + 68 * d2);
          } else {
            pxData[j] = Math.round(52 * d + 74 * d2);
            pxData[j + 1] = Math.round(126 * d + 84 * d2);
            pxData[j + 2] = Math.round(244 * d + 11 * d2);
          }
          pxData[j + 3] = 255;
        }
      }
    }
  } else if (mode === "rgb") {
    const accR = new Float32Array(plotW * plotH);
    const accG = new Float32Array(plotW * plotH);
    const accB = new Float32Array(plotW * plotH);
    for (let cx = 0; cx < plotW; cx++) {
      const sx = Math.min(w - 1, Math.floor((cx / plotW) * w));
      for (let y = 0; y < h; y++) {
        const idx = (y * w + sx) * 4;
        const pyR = (1 - data[idx] / 255) * (plotH - 1);
        const pyG = (1 - data[idx + 1] / 255) * (plotH - 1);
        const pyB = (1 - data[idx + 2] / 255) * (plotH - 1);
        const r0 = Math.floor(pyR), rf = pyR - r0;
        const g0 = Math.floor(pyG), gf = pyG - g0;
        const b0 = Math.floor(pyB), bf = pyB - b0;
        accR[r0 * plotW + cx] += 1 - rf;
        if (r0 + 1 < plotH) accR[(r0 + 1) * plotW + cx] += rf;
        accG[g0 * plotW + cx] += 1 - gf;
        if (g0 + 1 < plotH) accG[(g0 + 1) * plotW + cx] += gf;
        accB[b0 * plotW + cx] += 1 - bf;
        if (b0 + 1 < plotH) accB[(b0 + 1) * plotW + cx] += bf;
      }
    }
    for (let i = 0; i < accR.length; i++) {
      const cr = accR[i], cg = accG[i], cb = accB[i];
      if (cr <= 0.01 && cg <= 0.01 && cb <= 0.01) continue;
      const dr = cr > 0.01 ? density(cr) : 0;
      const dg = cg > 0.01 ? density(cg) : 0;
      const db = cb > 0.01 ? density(cb) : 0;
      const j = i * 4;
      pxData[j] = Math.min(255, Math.round(240 * dr + 40 * dg + 45 * db));
      pxData[j + 1] = Math.min(255, Math.round(45 * dr + 235 * dg + 105 * db));
      pxData[j + 2] = Math.min(255, Math.round(45 * dr + 70 * dg + 245 * db));
      pxData[j + 3] = 255;
    }
  } else {
    // luma
    const accY = new Float32Array(plotW * plotH);
    for (let cx = 0; cx < plotW; cx++) {
      const sx = Math.min(w - 1, Math.floor((cx / plotW) * w));
      for (let y = 0; y < h; y++) {
        const idx = (y * w + sx) * 4;
        const luma = (data[idx] * 0.2126 + data[idx + 1] * 0.7152 + data[idx + 2] * 0.0722) / 255;
        const pyF = (1 - luma) * (plotH - 1);
        const py0 = Math.floor(pyF), f = pyF - py0;
        accY[py0 * plotW + cx] += 1 - f;
        if (py0 + 1 < plotH) accY[(py0 + 1) * plotW + cx] += f;
      }
    }
    for (let i = 0; i < accY.length; i++) {
      const cnt = accY[i];
      if (cnt <= 0.01) continue;
      const d = density(cnt);
      const d2 = d * d;
      const j = i * 4;
      pxData[j] = Math.round(180 * d + 75 * d2);
      pxData[j + 1] = Math.round(220 * d + 35 * d2);
      pxData[j + 2] = Math.round(248 * d + 7 * d2);
      pxData[j + 3] = 255;
    }
  }

  bctx.putImageData(img, 0, 0);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.drawImage(buf, padL, padT);
  ctx.restore();
}

const REC709_KR = 0.2126;
const REC709_KG = 0.7152;
const REC709_KB = 0.0722;
const REC709_CBDIV = 2 * (1 - REC709_KB); // 1.8556
const REC709_CRDIV = 2 * (1 - REC709_KR); // 1.5748
const REC709_TARGETS = [
  { name: "R",  r: 1, g: 0, b: 0, color: "#f87171" },
  { name: "Mg", r: 1, g: 0, b: 1, color: "#e879f9" },
  { name: "B",  r: 0, g: 0, b: 1, color: "#60a5fa" },
  { name: "Cy", r: 0, g: 1, b: 1, color: "#22d3ee" },
  { name: "G",  r: 0, g: 1, b: 0, color: "#4ade80" },
  { name: "Yl", r: 1, g: 1, b: 0, color: "#facc15" },
];

function drawVectorscope(ctx, canvas, data, w, h) {
  const size = Math.min(canvas.width, canvas.height);
  if (size < 40) return;
  const cx = canvas.width / 2;
  const cy = canvas.height / 2;
  const r = Math.max(24, size / 2 - 18);
  const zoom = state.vecZoom || 1;
  const maxVecRadius = 0.60;
  const scale = (r / maxVecRadius) * zoom;

  // concentric saturation rings: 25% / 50% / 75% / 100%
  ctx.save();
  for (const frac of [0.25, 0.5, 0.75, 1.0]) {
    ctx.strokeStyle = frac === 1.0 ? "#2e333e" : "#222630";
    ctx.setLineDash(frac === 1.0 ? [] : [3, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, r * frac, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  // orthogonal Cb / Cr axes
  ctx.strokeStyle = "#262a34";
  ctx.beginPath();
  ctx.moveTo(cx - r, cy); ctx.lineTo(cx + r, cy);
  ctx.moveTo(cx, cy - r); ctx.lineTo(cx, cy + r);
  ctx.stroke();

  // subtle ring scale label
  ctx.fillStyle = "#6b7280";
  ctx.font = "8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText(zoom === 2 ? "50%" : "100%", cx, cy - r - 4);

  // 123° Skin-Tone Reference Line (Rec.709 I-Line)
  const rad123 = 123 * Math.PI / 180;
  const ix = Math.cos(rad123), iy = -Math.sin(rad123);
  ctx.strokeStyle = "rgba(217, 155, 56, 0.78)";
  ctx.lineWidth = 1.15;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + ix * r, cy + iy * r);
  ctx.stroke();
  ctx.fillStyle = "rgba(217, 155, 56, 0.85)";
  ctx.textAlign = "right";
  ctx.fillText("123°", cx + ix * (r - 2) - 3, cy + iy * (r - 2) - 2);
  ctx.restore();

  // true-RGB colored density accumulation
  const buf = scopeBuffers.vec;
  if (buf.width !== size || buf.height !== size) {
    buf.width = size;
    buf.height = size;
  }
  const bctx = buf.getContext("2d");
  const img = bctx.createImageData(size, size);
  const hit = new Uint32Array(size * size);
  const sumR = new Float32Array(size * size);
  const sumG = new Float32Array(size * size);
  const sumB = new Float32Array(size * size);
  const r2 = r * r;
  const bufCx = size / 2, bufCy = size / 2;

  for (let i = 0; i < data.length; i += 4) {
    const r8 = data[i], g8 = data[i + 1], b8 = data[i + 2];
    const rf = r8 / 255, gf = g8 / 255, bf = b8 / 255;
    const Y = REC709_KR * rf + REC709_KG * gf + REC709_KB * bf;
    const cb = (bf - Y) / REC709_CBDIV;
    const cr = (rf - Y) / REC709_CRDIV;
    const dx = cb * scale;
    const dy = -cr * scale;
    if (dx * dx + dy * dy > r2) continue;
    const px = Math.round(bufCx + dx);
    const py = Math.round(bufCy + dy);
    if (px >= 0 && px < size && py >= 0 && py < size) {
      const idx = py * size + px;
      hit[idx]++;
      sumR[idx] += r8;
      sumG[idx] += g8;
      sumB[idx] += b8;
    }
  }

  const totalPx = Math.max(1, data.length >> 2);
  const ref = Math.max(3, totalPx * 0.006);
  const pxOut = img.data;
  const splat = (idx, rr, gg, bb, weight) => {
    const j = idx * 4;
    pxOut[j] = Math.min(255, Math.max(pxOut[j], Math.round(rr * weight)));
    pxOut[j + 1] = Math.min(255, Math.max(pxOut[j + 1], Math.round(gg * weight)));
    pxOut[j + 2] = Math.min(255, Math.max(pxOut[j + 2], Math.round(bb * weight)));
    pxOut[j + 3] = 255;
  };
  for (let py = 0; py < size; py++) {
    for (let px = 0; px < size; px++) {
      const i = py * size + px;
      const cnt = hit[i];
      if (!cnt) continue;
      const d = 1 - Math.exp(-Math.pow(cnt / ref, 0.45));
      let ar = sumR[i] / cnt;
      let ag = sumG[i] / cnt;
      let ab = sumB[i] / cnt;
      const maxC = Math.max(1, ar, ag, ab);
      if (maxC < 190) {
        const lift = 190 / maxC;
        ar *= lift;
        ag *= lift;
        ab *= lift;
      }
      const core = d * d * 0.25;
      const gain = 0.48 + 0.52 * d;
      const rr = Math.min(255, (ar * (1 - core) + 255 * core) * gain);
      const gg = Math.min(255, (ag * (1 - core) + 255 * core) * gain);
      const bb = Math.min(255, (ab * (1 - core) + 255 * core) * gain);
      splat(i, rr, gg, bb, 1.0);
      const halo = 0.42 * d + 0.14;
      if (px > 0) splat(i - 1, rr, gg, bb, halo);
      if (px + 1 < size) splat(i + 1, rr, gg, bb, halo);
      if (py > 0) splat(i - size, rr, gg, bb, halo);
      if (py + 1 < size) splat(i + size, rr, gg, bb, halo);
    }
  }
  bctx.putImageData(img, 0, 0);
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.drawImage(buf, cx - bufCx, cy - bufCy);
  ctx.restore();

  // 75% six primary Rec.709 target boxes (R / Mg / B / Cy / G / Yl)
  ctx.save();
  ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
  const boxHalf = 4;
  for (const tgt of REC709_TARGETS) {
    const Y = REC709_KR * tgt.r + REC709_KG * tgt.g + REC709_KB * tgt.b;
    const cb75 = 0.75 * ((tgt.b - Y) / REC709_CBDIV);
    const cr75 = 0.75 * ((tgt.r - Y) / REC709_CRDIV);
    const dx = cb75 * scale;
    const dy = -cr75 * scale;
    const dist = Math.hypot(dx, dy);
    if (dist > r + 2) continue;
    const bx = cx + dx;
    const by = cy + dy;
    ctx.strokeStyle = tgt.color;
    ctx.lineWidth = 1.1;
    ctx.strokeRect(bx - boxHalf, by - boxHalf, boxHalf * 2, boxHalf * 2);

    const ux = dist > 1e-4 ? dx / dist : 0;
    const uy = dist > 1e-4 ? dy / dist : -1;
    const lx = bx + ux * 11;
    const ly = by + uy * 11 + 3;
    ctx.fillStyle = "#e5e7eb";
    ctx.textAlign = "center";
    ctx.fillText(tgt.name, lx, ly);
  }
  ctx.restore();
}

// ------------------------------------------------------------------ API
async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* text */ }
    const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    error.status = res.status;
    error.detail = detail;
    throw error;
  }
  return res;
}

function hwForUpload() {
  const hw = state.hw;
  return {
    shift: hw.shift, m2: hw.m2, m1: hw.m1, ycmat: hw.ycmat,
    ceq: hw.ceq, ygam: hw.ygam, knee: hw.knee,
    tone: btoa(String.fromCharCode(...new Uint8Array(new Uint16Array(hw.tone).buffer))),
  };
}

function currentTransformFingerprint() {
  return JSON.stringify({
    cube: state.cubeToken || null,
    cube_sha: state.cube ? state.cube.summary.sha256 : null,
    space: selectedFitInputSpace(),
    matrix: selectedFitColorMatrix(),
    source_output: selectedSourceOutput(),
    isp_output: selectedIspOutput(),
  });
}

function hardwareFingerprint() {
  return JSON.stringify({ hw: hwForUpload(), transform: currentTransformFingerprint() });
}

function invalidateFitSeq() {
  // any source / transform / output change makes an in-flight fit stale
  state.fitSeq += 1;
}

function invalidateEvaluation() {
  if (!state.lastEvaluation || !state.lastEvaluationKey) return;
  if (state.lastEvaluationKey !== hardwareFingerprint()) {
    state.lastEvaluation = null;
    state.lastEvaluationKey = null;
    state.lastFitStats = null;
    renderEvaluation(null);
    const fitRes = el("fitResult");
    if (fitRes) {
      fitRes.hidden = true;
      fitRes.innerHTML = "";
    }
    if (el("exportMeta")) {
      el("exportMeta").textContent = "评估已失效（参数已修改）；导出时会按当前表重新计算。";
    }
  }
}

function clearCubeAssociation(reason) {
  if (!state.cubeToken && !state.cube) return;
  invalidateFitSeq();
  state.cubeToken = null;
  state.cube = null;
  state.cubeName = null;
  state.fitColorMatrix = null;
  noteEvaluation(null);
  const pill = el("cubeFilePill");
  if (pill) {
    pill.textContent = "未关联源 LUT";
    pill.classList.add("is-empty");
  }
  if (el("cubeMeta")) el("cubeMeta").textContent = reason || "未关联源 LUT：导出将没有参考评分";
}

function renderEvaluation(evaluation) {
  const node = el("exportMeta");
  if (!node) return;
  if (!evaluation) {
    node.textContent = "";
    return;
  }
  if (evaluation.target_status !== "evaluated" || !evaluation.protocol) {
    node.textContent = "未评估（无参考 LUT）· 文件头为零占位，机内会显示 100%，不代表准确度";
    return;
  }
  const p = evaluation.protocol;
  const v = evaluation.validation || {};
  node.textContent =
    `协议 ΔE76 均值 ${fmt(p.de76_mean, 4)} · p95 ${fmt(p.de76_p95, 4)} · 最大 ${fmt(p.de76_max, 4)}` +
    ` · Match ${p.match}% ｜ 原生色卡 ΔE00 均值 ${fmt(v.de00_mean, 4)} · p95 ${fmt(v.de00_p95, 4)}` +
    ` · p99 ${fmt(v.de00_p99, 4)} · 最大 ${fmt(v.de00_max, 4)}` +
    ` ｜ 源 ${evaluation.source && evaluation.source.source_sha256 ? evaluation.source.source_sha256.slice(0, 8) : "—"}` +
    ` ｜ ${evaluation.transform.input_space} / ${evaluation.transform.color_matrix}`;
}

function noteEvaluation(evaluation) {
  state.lastEvaluation = evaluation || null;
  state.lastEvaluationKey = evaluation ? hardwareFingerprint() : null;
  renderEvaluation(evaluation);
}

function exportRequestBody(requireScore) {
  const meta = selectedExportMetadata();
  return {
    hw: hwForUpload(),
    chart: true,
    cube_sha16: state.cube ? state.cube.summary.sha256.slice(0, 16) : null,
    cube_token: state.cubeToken,
    cube_name: safeCubeStem(
      (el("exportName") && el("exportName").value.trim()) || state.cubeName || "studio"
    ),
    source_input_space: selectedFitInputSpace(),
    source_color_matrix: selectedFitColorMatrix(),
    source_output: selectedSourceOutput(),
    isp_output: selectedIspOutput(),
    // the range the reference fit used; a mismatch with the delivered cube
    // means the score is not a camera score and the package degrades to studio/
    fit_input_range: state.fitInputRange || null,
    require_score: requireScore,
    ...meta,
  };
}

function explainMissingTarget(err) {
  const detail = err && err.detail;
  const status = detail && detail.target_status;
  if (err && err.status === 409 && status === "no_reference_lut") {
    setStatus("未评估：没有关联的参考 LUT，已拒绝带评分导出", "error");
    showToast("无参考 LUT，未评估。请重新关联 .cube，或使用「无评分导出（仅硬件参数）」", "warning", 4200);
    return true;
  }
  return false;
}

function hwFromServer(payload) {
  const bin = atob(payload.tone);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return {
    shift: payload.shift, m2: payload.m2, m1: payload.m1, ycmat: payload.ycmat,
    ceq: payload.ceq, ygam: payload.ygam, knee: payload.knee,
    tone: new Uint16Array(bytes.buffer),
  };
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

function b64ToBlob(b64, type = "application/octet-stream") {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type });
}

function computeWbGain(temp, tint) {
  const t = temp / 100;
  const m = tint / 100;
  return [
    Math.pow(2, 0.5 * t + 0.25 * m),
    Math.pow(2, -0.35 * m),
    Math.pow(2, -0.5 * t + 0.25 * m),
  ];
}

function syncPreControlsUI() {
  el("exposureEv").value = String(state.exposureEv);
  el("exposureOut").textContent = `${state.exposureEv >= 0 ? "+" : ""}${state.exposureEv.toFixed(1)} EV`.replace(/^\+0\.0 EV$/, "0.0 EV");
  el("wbTemp").value = String(state.wbTemp);
  el("wbTempOut").textContent = String(state.wbTemp);
  el("wbTint").value = String(state.wbTint);
  el("wbTintOut").textContent = String(state.wbTint);
}

function setRawDecodeVisible(isDng, wbMode = "camera", highlightMode = "clip",
                             decodeMode = "auto", exposureMode = "auto") {
  state.rawWbMode = wbMode;
  state.rawHighlightMode = highlightMode;
  state.rawDecodeMode = decodeMode || "auto";
  state.rawExposureMode = exposureMode || "auto";
  const group = el("rawDecodeGroup");
  const wbSel = el("rawWbMode");
  const hlSel = el("rawHighlightMode");
  group.hidden = !isDng;
  wbSel.disabled = !isDng;
  hlSel.disabled = !isDng;
  wbSel.value = wbMode;
  hlSel.value = highlightMode;
  // the decode path / exposure strategy selects follow the decoded sample too
  const dmSel = el("rawDecodeMode");
  if (dmSel) {
    dmSel.disabled = !isDng;
    dmSel.value = state.rawDecodeMode;
  }
  const emSel = el("rawExposureMode");
  if (emSel) {
    emSel.disabled = !isDng;
    emSel.value = state.rawExposureMode;
  }
}

function resetPreControls() {
  state.exposureEv = 0;
  state.wbTemp = 0;
  state.wbTint = 0;
  state.wbGain = [1, 1, 1];
  syncPreControlsUI();
  if (state.compareMode) renderCompareTexture();
  draw();
  drawCurvePanel();
  drawScopes();
  scheduleThumbnailRefresh(120);
  showToast("已重置前置曝光与白平衡微调", "info", 1800);
}

async function loadSampleFloat32(token) {
  const raw = await api(`/api/sample/${token}/float32?max=1600`);
  const headers = raw.headers;
  const width = Number(headers.get("X-Width")), height = Number(headers.get("X-Height"));
  const buffer = await raw.arrayBuffer();
  setSampleImage(width, height, new Float32Array(buffer));
  drawScopes();
}

function formatSampleMeta(info) {
  return `${info.source} · ${info.width}×${info.height} · ${info.kind} · ${info.bit_depth}-bit` +
    (info.decode_path ? ` · ${info.decode_path}` : "") +
    (info.exposure_strategy ? ` · exp=${info.exposure_strategy}` : "") +
    (info.note ? ` · ${info.note}` : "");
}

async function loadServerSample(file) {
  const form = new FormData();
  form.append("file", file);
  form.append("wb_mode", "camera");
  form.append("highlight_mode", "clip");
  form.append("raw_mode", "auto");
  form.append("exposure_mode", "auto");
  setStatus(`载入样张 ${file.name}…`);
  const res = await api("/api/sample", { method: "POST", body: form });
  const info = await res.json();
  state.sampleToken = info.token;
  state.sampleKind = info.kind;
  setRawDecodeVisible(info.kind === "dng", info.wb_mode || "camera", info.highlight_mode || "clip",
                      info.raw_mode || "auto", info.exposure_mode || "auto");
  await loadSampleFloat32(info.token);
  const pill = el("sampleFilePill");
  if (pill) {
    pill.textContent = info.source || file.name;
    pill.classList.remove("is-empty");
  }
  el("sampleMeta").textContent = formatSampleMeta(info);
  const dngBtn = el("builtinDngBtn");
  if (dngBtn) dngBtn.classList.remove("active");
  setStatus(`已载入 ${info.source}`, "ok");
  showToast(`已载入样张 ${info.source}`, "ok");
}

async function initBuiltinDngButton() {
  const btn = el("builtinDngBtn");
  if (!btn) return;
  try {
    const res = await api("/api/sample/builtins");
    const info = await res.json();
    const list = info.samples || [];
    const preferred = list.find((s) => s.ext === "dng") || list[0];
    if (!preferred) {
      btn.hidden = true;
      return;
    }
    btn.dataset.sampleName = preferred.name;
    btn.textContent = `常驻 DNG · ${preferred.name}`;
    btn.hidden = false;
  } catch {
    btn.hidden = true;
  }
}

async function loadBuiltinDngSample(name) {
  const btn = el("builtinDngBtn");
  const sampleName = name || (btn && btn.dataset.sampleName);
  if (!sampleName) return;
  if (btn) {
    btn.disabled = true;
    btn.textContent = `正在解码 ${sampleName}…`;
  }
  setStatus(`解码常驻 DNG ${sampleName}…`);
  try {
    const res = await api(`/api/sample/builtin/${encodeURIComponent(sampleName)}`, { method: "POST" });
    const info = await res.json();
    state.sampleToken = info.token;
    state.sampleKind = info.kind;
    setRawDecodeVisible(info.kind === "dng", info.wb_mode || "camera", info.highlight_mode || "clip",
                      info.raw_mode || "auto", info.exposure_mode || "auto");
    await loadSampleFloat32(info.token);
    document.querySelectorAll("#testSegmented .seg-btn").forEach((b) => b.classList.remove("active"));
    if (btn) btn.classList.add("active");
    const pill = el("sampleFilePill");
    if (pill) {
      pill.textContent = `常驻 · ${info.source || sampleName}`;
      pill.classList.remove("is-empty");
    }
    el("sampleMeta").textContent = formatSampleMeta(info);
    setStatus(`已载入常驻测试图 ${info.source}`, "ok");
    showToast(`已载入常驻 DNG：${info.source}`, "ok");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = `常驻 DNG · ${sampleName}`;
    }
  }
}

async function redecodeServerSample() {
  if (!state.sampleToken || state.sampleKind !== "dng") return;
  const wbSel = el("rawWbMode");
  const hlSel = el("rawHighlightMode");
  state.rawWbMode = wbSel.value;
  state.rawHighlightMode = hlSel.value;
  if (el("rawDecodeMode")) state.rawDecodeMode = el("rawDecodeMode").value;
  if (el("rawExposureMode")) state.rawExposureMode = el("rawExposureMode").value;
  wbSel.disabled = true;
  hlSel.disabled = true;
  setStatus(`RAW 重解码 (${state.rawWbMode} / ${state.rawHighlightMode})…`);
  try {
    const res = await api(`/api/sample/${state.sampleToken}/redecode`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ wb_mode: state.rawWbMode, highlight_mode: state.rawHighlightMode,
                             raw_mode: state.rawDecodeMode, exposure_mode: state.rawExposureMode }),
    });
    const info = await res.json();
    await loadSampleFloat32(info.token);
    el("sampleMeta").textContent = formatSampleMeta(info);
    setStatus(`RAW 已更新 (${state.rawWbMode} / ${state.rawHighlightMode})`, "ok");
  } finally {
    wbSel.disabled = false;
    hlSel.disabled = false;
  }
}

const CANONICAL_INPUT_SPACES = {
  "rec709/gamma24": "rec709-gamma24",
  "srgb/srgb": "srgb",
  "p3-d65/gamma24": "p3d65",
  "p3-d60/gamma24": "p3d60",
  "rec709/linear": "linear-709",
  "p3-d60/linear": "linear-p3d60",
  "rec2020/linear": "linear-2020",
  "aces/linear": "linear-aces-ap0",
  "adobe-rgb/adobe-rgb": "adobe-rgb",
  "blackmagic-design/blackmagic-film": "blackmagic-design",
};

const REVERSE_INPUT_SPACES = {
  "rec709-gamma24": ["rec709", "gamma24"],
  "srgb": ["srgb", "srgb"],
  "p3d65": ["p3-d65", "gamma24"],
  "p3d60": ["p3-d60", "gamma24"],
  "linear-709": ["rec709", "linear"],
  "linear-p3d60": ["p3-d60", "linear"],
  "linear-2020": ["rec2020", "linear"],
  "linear-aces-ap0": ["aces", "linear"],
  "adobe-rgb": ["adobe-rgb", "adobe-rgb"],
  "blackmagic-design": ["blackmagic-design", "blackmagic-film"],
};

function syncCubeGammaOptions() {
  const space = el("cubeColorSpace").value;
  const gammaSel = el("cubeInputGamma");
  const isBmd = space === "blackmagic-design";
  const isNative = space === "camera-linear";
  gammaSel.disabled = isNative;
  for (const opt of gammaSel.options) {
    opt.disabled = isBmd ? (opt.value !== "blackmagic-film") : (opt.value === "blackmagic-film");
  }
  if (isBmd) {
    gammaSel.value = "blackmagic-film";
  } else if (gammaSel.value === "blackmagic-film") {
    gammaSel.value = "gamma24";
  }
}

function populateCubeColorControls(info) {
  const meta = (info.summary && info.summary.metadata) || {};
  const hasSpace = meta.input_space && meta.input_space !== "unset";
  const hasGamma = meta.input_gamma && meta.input_gamma !== "unset";
  const normGamma = meta.input_gamma === "blackmagic-extended-video"
    ? "blackmagic-film"
    : meta.input_gamma;

  const spaceSel = el("cubeColorSpace");
  const gammaSel = el("cubeInputGamma");
  if (hasSpace || hasGamma) {
    let spaceVal = hasSpace ? meta.input_space : (normGamma === "blackmagic-film" ? "blackmagic-design" : "rec709");
    let gammaVal = hasGamma ? normGamma : (spaceVal === "blackmagic-design" ? "blackmagic-film" : "gamma24");
    if (![...spaceSel.options].some((o) => o.value === spaceVal)) spaceVal = "rec709";
    if (![...gammaSel.options].some((o) => o.value === gammaVal)) gammaVal = "gamma24";
    spaceSel.value = spaceVal;
    gammaSel.value = gammaVal;
  } else if (info.input_space && info.input_space !== "camera-linear") {
    const pair = REVERSE_INPUT_SPACES[info.input_space]
      || (info.input_space.includes("/") ? info.input_space.split("/", 2) : null);
    if (pair && [...spaceSel.options].some((o) => o.value === pair[0])) {
      spaceSel.value = pair[0];
      gammaSel.value = [...gammaSel.options].some((o) => o.value === pair[1]) ? pair[1] : "gamma24";
    } else {
      spaceSel.value = "camera-linear";
      gammaSel.value = "gamma24";
    }
  } else {
    spaceSel.value = "camera-linear";
    gammaSel.value = "gamma24";
  }
  syncCubeGammaOptions();

  const matrixSel = el("cubeColorMatrix");
  const customOpt = matrixSel.querySelector('option[value="custom"]');
  const hasCustom = meta.color_matrix === "custom" || Boolean(meta.matrix1 || meta.matrix2);
  if (hasCustom) {
    customOpt.hidden = false;
    matrixSel.value = "custom";
  } else {
    customOpt.hidden = true;
    matrixSel.value = meta.color_matrix === "off"
      ? "off"
      : (info.color_matrix === "off" ? "off" : "standard");
  }

  const rangeSel = el("cubeInputRange");
  if (meta.input_range === "fp" || meta.input_range === "unit") {
    rangeSel.value = meta.input_range;
  } else if (hasSpace && hasGamma) {
    rangeSel.value = "fp";
  } else {
    rangeSel.value = "unit";
  }
  state.cubeMetaEdited = false;
  state.fitColorMatrix = null;
}

function selectedFitInputSpace() {
  const space = el("cubeColorSpace").value;
  if (space === "camera-linear") return "camera-linear";
  const gamma = el("cubeInputGamma").value;
  const pair = `${space}/${gamma}`;
  return CANONICAL_INPUT_SPACES[pair] || pair;
}

function selectedFitColorMatrix() {
  const cm = el("cubeColorMatrix").value;
  return cm === "off" ? "off" : "standard";
}

// The camera's FPSUP_INPUT_RANGE reading of the source cube ("unit" | "fp").
// The same value drives the fit, the preview and the delivered .cube tags.
function selectedFitInputRange() {
  const node = el("cubeInputRange");
  return node && node.value === "fp" ? "fp" : "unit";
}

function selectedSourceOutput() {
  const node = el("cubeSourceOutput");
  return (node && node.value) || state.sourceOutput || "srgb-g22";
}

function selectedIspOutput() {
  const node = el("ispOutput");
  state.ispOutput = (node && node.value) || state.ispOutput || "srgb-g22";
  return state.ispOutput;
}

function syncOutputConfigUI() {
  invalidateFitSeq();
  // a stale direct-.cube reference texture and any in-flight comparison must die
  invalidateDirectCube();
  invalidateEvaluation();
  const src = selectedSourceOutput();
  const isp = selectedIspOutput();
  if (el("viewerTargetLabel")) {
    el("viewerTargetLabel").textContent = isp === "rec709-gamma24"
      ? "目标 Gamma 2.4（兼容）" : "目标 Gamma 2.2";
  }
  // the ROI/target and the viewer code space changed: old scores are invalid
  state.lastEvaluation = null;
  state.lastEvaluationKey = null;
  state.lastFitStats = null;
  const fitRes = el("fitResult");
  if (fitRes) { fitRes.hidden = true; fitRes.innerHTML = ""; }
  if (el("fitMeta")) el("fitMeta").textContent = "编码已变更：旧拟合成绩失效，请重新拟合。";
  if (el("exportMeta")) el("exportMeta").textContent = "编码已变更：旧导出成绩与评估已失效。";
  if (el("cubeMeta")) {
    const meta = (el("cubeMeta").textContent || "").replace(/ · 输出 \S+ → \S+$/, "");
    el("cubeMeta").textContent = `${meta} · 输出 ${src} → ${isp}`;
  }
  draw();
  state.thumbGen += 1;
  flushThumbnailQueue();
  // the export layout depends on the fit output (camera layout vs studio/)
  updateExportPathPreview();
  if (state.compareMode && state.compareMode.isDirectCube) {
    scheduleDirectCubeRefresh(120);
  }
}

function selectedExportMetadata() {
  const space = el("cubeColorSpace").value;
  const gamma = el("cubeInputGamma").value;
  const isNative = space === "camera-linear";
  const matrixSelVal = el("cubeColorMatrix").value;
  const colorMatrix = (state.fitColorMatrix && matrixSelVal !== "custom")
    ? state.fitColorMatrix
    : matrixSelVal;
  return {
    input_space: isNative ? "rec709" : space,
    input_gamma: isNative ? "gamma24" : gamma,
    color_matrix: colorMatrix,
    input_range: el("cubeInputRange").value,
    override_metadata: state.cubeMetaEdited || Boolean(state.fitColorMatrix),
  };
}

async function loadCube(file) {
  const form = new FormData();
  form.append("file", file);
  setStatus(`解析 ${file.name}…`);
  const res = await api("/api/cube", { method: "POST", body: form });
  const info = await res.json();
  invalidateDirectCube();
  invalidateFitSeq();
  state.cubeToken = info.token;
  state.cube = info;
  state.cubeName = file.name;
  populateCubeColorControls(info);
  if (info.source_output && el("cubeSourceOutput")) {
    el("cubeSourceOutput").value = info.source_output;
  }
  syncOutputConfigUI();
  const cubePill = el("cubeFilePill");
  if (cubePill) {
    cubePill.textContent = `${file.name} (${info.summary.size3d}³)`;
    cubePill.classList.remove("is-empty");
  }
  const exportInput = el("exportName");
  if (exportInput) {
    exportInput.value = safeCubeStem(file.name);
    updateExportPathPreview();
  }
  el("cubeMeta").textContent =
    `${info.summary.title || file.name} · 3D ${info.summary.size3d}` +
    (info.summary.shaper ? ` + 1D ${info.summary.size1d}` : "") +
    ` · 输入 ${selectedFitInputSpace()}`;
  renderDiagnostics(info.diagnostics);
  el("fitBtn").disabled = false;
  if (el("cubeDirectCompareBtn")) el("cubeDirectCompareBtn").disabled = false;
  if (state.compareMode && state.compareMode.isCubeDirect) {
    scheduleDirectCubeRefresh(50);
  }
  setStatus(`已载入 ${file.name}`, "ok");
  showToast(`已载入 LUT: ${file.name}`, "ok");
}

function renderDiagnostics(diags) {
  const box = el("diag");
  box.innerHTML = "";
  const iconMap = { warning: "⚠", error: "✕", info: "ℹ" };
  for (const d of diags || []) {
    const item = document.createElement("div");
    item.className = `diag ${d.severity}`;
    const icon = document.createElement("span");
    icon.className = "diag-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = iconMap[d.severity] || "•";
    const text = document.createElement("span");
    text.textContent = `[${d.code}] ${d.message}${d.hint ? " — " + d.hint : ""}`;
    item.append(icon, text);
    box.appendChild(item);
  }
}

function setFitBtnLoading(loading) {
  const btn = el("fitBtn");
  const label = btn.querySelector(".btn-label");
  btn.classList.toggle("is-loading", loading);
  if (label) label.textContent = loading ? "拟合中…" : "高精度拟合 → .JFT";
}

// One fitting method for the UI: the current balanced sampler + v2 objective.
// The legacy profile/v1 objective stay available from the CLI for reproducing
// old receipts, not as a page option.
const FIT_PROFILE = "balanced";
const FIT_OBJECTIVE = "v2";
const FIT_SEED = 302;

async function runFit() {
  if (!state.cubeToken) return;
  const seq = ++state.fitSeq;
  el("fitBtn").disabled = true;
  setFitBtnLoading(true);
  const inputSpace = selectedFitInputSpace();
  const colorMatrix = selectedFitColorMatrix();
  setStatus(`拟合中…（ΔE00 联合优化 · ${inputSpace} · ${colorMatrix}）`);
  try {
    const res = await api("/api/fit", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        cube_token: state.cubeToken,
        input_space: inputSpace,
        color_matrix: colorMatrix,
        profile: FIT_PROFILE,
        seed: FIT_SEED,
        objective_version: FIT_OBJECTIVE,
        source_output: selectedSourceOutput(),
        isp_output: selectedIspOutput(),
        input_range: selectedFitInputRange(),
        sample_tokens: [],
        adam: 150,
        lbfgs: 40,
      }),
    });
    const info = await res.json();
    if (seq !== state.fitSeq) return;   // a newer fit or a different LUT superseded this
    state.hw = hwFromServer(info.hw);
    state.ycSatShape = Math.hypot(...state.hw.ycmat.slice(3, 7)) > 2
      ? state.hw.ycmat.slice(3, 7)
      : NEUTRAL_YC.slice(3, 7);
    state.fitColorMatrix = info.color_matrix || colorMatrix;
    state.fitInputRange = info.input_range || selectedFitInputRange();
    state.lookSource = "cube-fit";
    const fitProto = (info.evaluation || {}).protocol;
    const fitVal = (info.evaluation || {}).validation;
    state.lastFitStats = fitProto ? {
      kind: "protocol",
      match: fitProto.match,
      de76_mean: fitProto.de76_mean,
      de00_mean: fitVal ? fitVal.de00_mean : null,
      de00_p95: fitVal ? fitVal.de00_p95 : null,
      metrics_version: (info.evaluation || {}).metrics_version,
      source_output: info.source_output,
      isp_output: info.isp_output,
    } : null;
    state.lastFitProfile = info.profile || "legacy";
    state.currentLookId = null;
    state.editMeta = {
      id: null,
      name: safeCubeStem(state.cubeName) || "当前 LUT",
      isp_key: null,
      isStock: false,
      summary: null,
    };
    if (el("cubeColorMatrix").value !== "custom" && state.fitColorMatrix) {
      el("cubeColorMatrix").value = state.fitColorMatrix;
    }
    if (state.hw.m1.some((v, i) => v !== state.hw.m2[i])) el("linkMat").checked = false;
    syncAll();
    noteEvaluation(info.evaluation);
    const s = info.stats, b = info.baseline;
    const ev = info.evaluation || {};
    const proto = ev.protocol;
    const val = ev.validation;
    const fitRes = el("fitResult");
    if (fitRes) {
      fitRes.hidden = false;
      fitRes.innerHTML =
        (proto ? `<span class="result-pill is-accent">Match ${proto.match}%</span>` : "") +
        (val ? `<span class="result-pill">原生色卡 ΔE00 ${fmt(val.de00_mean, 4)}</span>` +
               `<span class="result-pill">p95 ${fmt(val.de00_p95, 4)}</span>` : "") +
        `<span class="result-pill">训练 ${fmt(s.de00_mean, 4)}</span>` +
        `<span class="result-pill">${info.profile_final || info.profile || "legacy"}</span>` +
        `<span class="result-pill">${info.seconds}s</span>`;
    }
    if (el("fitSaveLookBtn")) el("fitSaveLookBtn").hidden = false;
    syncLookStripSelection();
    el("fitMeta").textContent =
      (proto
        ? `协议 ΔE76 ${fmt(proto.de76_mean, 4)} / p95 ${fmt(proto.de76_p95, 4)} · Match ${proto.match}% · ` +
          `原生色卡 ΔE00 ${fmt(val.de00_mean, 4)} / p95 ${fmt(val.de00_p95, 4)} · `
        : "未评估（无参考 LUT）· ") +
      `训练集 ΔE00 ${fmt(s.de00_mean, 4)}（非验证） · ${info.profile || "legacy"} 采样` +
      (info.images ? `（样图 ${info.images} 张）` : "") +
      ` · 输入 ${info.input_space} (${state.fitColorMatrix})` +
      ` · 机内基线 ${fmt(b.de00_mean, 4)} · ${info.seconds}s`;
    setStatus(`拟合完成：协议 ΔE76 ${proto ? fmt(proto.de76_mean, 4) : "—"}`, "ok");
    showToast(proto
      ? `拟合完成 · Match ${proto.match}% · 原生色卡 ΔE00 ${fmt(val.de00_mean, 4)}`
      : "拟合完成 · 未评估", "ok");
  } catch (err) {
    setStatus(`拟合失败：${err.message}`, "error");
    showToast(`拟合失败：${err.message}`, "error");
  } finally {
    setFitBtnLoading(false);
    el("fitBtn").disabled = false;
  }
}

async function exportJft(requireScore = true) {
  try {
    setStatus(requireScore ? "导出 .JFT…" : "无评分导出 .JFT…");
    const body = exportRequestBody(requireScore);
    const res = await api("/api/export", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const info = await res.json();
    download(b64ToBlob(info.jft, "application/octet-stream"), info.name);
    noteEvaluation(info.evaluation);
    const suffix = info.scoring === "scored" ? "" : " · 未评估（无参考 LUT）";
    const meta = el("exportMeta");
    const metrics = meta.textContent;
    meta.textContent = `${info.bytes} bytes · 导入器 ${info.import_receipt.accepted ? "接受" : "拒绝"}` +
      (info.import_receipt.accepted ? ` (${info.import_receipt.format})` : "") + suffix +
      (metrics ? ` ｜ ${metrics}` : "");
    setStatus(info.scoring === "scored" ? "已导出 .JFT" : "已导出无评分 .JFT", "ok");
    showToast(info.scoring === "scored" ? `已导出 ${info.name}` : `已导出 ${info.name}（未评估）`, "ok");
  } catch (err) {
    if (explainMissingTarget(err)) return;
    setStatus(`导出失败：${err.message}`, "error");
    showToast(`导出失败：${err.message}`, "error");
  }
}

async function exportSd(requireScore = true) {
  try {
    const body = exportRequestBody(requireScore);
    const exportStem = body.cube_name;
    const res = await api("/api/export-sd", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    download(await res.blob(), `sigma-isp-${exportStem}.zip`);
    const scoring = res.headers.get("X-Scoring") || "unscored";
    const pkg = res.headers.get("X-Package") || "studio";
    state.lastPackage = pkg;
    // the ZIP carries manifest.json; the numbers shown here are the same ones
    const meta = body;
    const defn = `(${meta.input_space} / ${meta.input_gamma} / ${meta.color_matrix} / ${meta.input_range})`;
    const camera = pkg === "camera";
    setStatus((camera
      ? `已导出相机 SD 卡包 ${defn}：可把 fpSup/ 拷到卡根目录`
      : `已导出 Studio 包 ${defn}：位于 studio/，相机不能自动重建，请勿放入 fpSup/`) +
      (scoring === "scored" ? "" : " · 未评估"), "ok");
    showToast(camera
      ? `已导出相机 SD 卡包 (${exportStem})` + (scoring === "scored" ? "" : " · 未评估")
      : `已导出 Studio 包 (${exportStem}) · 不写入 fpSup/` +
        (scoring === "scored" ? "" : " · 未评估"),
      camera ? "ok" : "warning", camera ? 2000 : 4200);
    if (el("exportMeta")) {
      el("exportMeta").textContent = camera
        ? "相机包：fpSup/LUT + fpSup/LUTDATA，可直接拷卡"
        : "Studio 包：studio/ 内为已烘焙目标的 cube + 按交付定义评分的 JFT；相机无法自动重建";
    }
    updateExportPathPreview();
    if (scoring !== "scored") renderEvaluation(null);
  } catch (err) {
    if (explainMissingTarget(err)) return;
    setStatus(`SD 导出失败：${err.message}`, "error");
    showToast(`SD 导出失败：${err.message}`, "error");
  }
}

function updateExportAllLooksButtons(busy = false) {
  const count = state.customLooks.length;
  const disabled = busy || count === 0;
  const leftBtn = el("exportAllLooksSdBtn");
  if (leftBtn) {
    leftBtn.disabled = disabled;
    leftBtn.textContent = busy ? "正在打包导出…" : `导出全部风格到 SD (${count})`;
  }
  const stripBtn = el("stripExportAllBtn");
  if (stripBtn) {
    stripBtn.disabled = disabled;
    stripBtn.textContent = busy
      ? "打包中…"
      : (count > 0 ? `导出全部 SD (${count})` : "导出全部 SD");
  }
}

async function exportAllLooksSd() {
  if (!state.customLooks.length) {
    showToast("风格库为空，请先保存至少一个自定义风格", "warning");
    return;
  }
  updateExportAllLooksButtons(true);
  try {
    setStatus("正在批量生成 SD 卡包…");
    const res = await api("/api/looks/export-sd", { method: "POST" });
    const disp = res.headers.get("Content-Disposition") || "";
    const m = disp.match(/filename="([^"]+)"/);
    const folder = res.headers.get("X-Export-Folder");
    const count = Number(res.headers.get("X-Export-Count") || state.customLooks.length);
    const now = new Date();
    const ymd = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}`;
    const filename = (m && m[1]) || (folder ? `${folder}.zip` : `sigma-fpl-sd-${ymd}.zip`);
    download(await res.blob(), filename);
    const cameras = Number(res.headers.get("X-Export-Camera") || 0);
    const studios = Number(res.headers.get("X-Export-Studio") || 0);
    const presets = Number(res.headers.get("X-Export-Presets") || 0);
    const mixed = cameras + studios + presets;
    const mix = mixed > 0
      ? `（相机包 ${cameras} · Studio 包 ${studios}` + (presets ? ` · 硬件预设 ${presets}` : "") + "）"
      : "";
    const msg = `已导出 ${count} 支自定义风格到 ${filename}${mix}`;
    if (el("exportMeta")) {
      el("exportMeta").textContent =
        `${msg} · 仅相机包写入 fpSup/；Studio 包位于 studio/，不能机内自动重建`;
    }
    setStatus(msg, "ok");
    showToast(msg, "ok", 3600);
  } catch (err) {
    setStatus(`批量导出失败：${err.message}`, "error");
    showToast(`批量导出失败：${err.message}`, "error", 3600);
  } finally {
    updateExportAllLooksButtons(false);
  }
}

async function importJft(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await api("/api/jft", { method: "POST", body: form });
  const info = await res.json();
  state.hw = hwFromServer(info.hw);
  state.ycSatShape = Math.hypot(...state.hw.ycmat.slice(3, 7)) > 2
    ? state.hw.ycmat.slice(3, 7)
    : NEUTRAL_YC.slice(3, 7);
  if (state.hw.m1.some((v, i) => v !== state.hw.m2[i])) el("linkMat").checked = false;
  invalidateDirectCube();
  state.lookSource = "jft-import";
  clearCubeAssociation("导入 .JFT 后未关联源 LUT：导出将没有参考评分");
  state.lastFitStats = null;
  state.currentLookId = null;
  state.editMeta = {
    id: null,
    name: file.name.replace(/\.jft$/i, "") || "当前 LUT",
    isp_key: null,
    isStock: false,
    summary: null,
  };
  syncAll();
  syncLookStripSelection();
  const msg = `已导入 ${file.name} · JFIT v${info.jfit_version} · ` +
    (info.issues.length ? info.issues.join("; ") : "fp L 合规") +
    " · 输出编码未声明，按当前拟合输出解释";
  el("exportMeta").textContent = msg;
  const sub = el("importSubMeta");
  if (sub) { sub.hidden = false; sub.textContent = msg; }
  setStatus(`已导入 ${file.name}`, info.issues.length ? "" : "ok");
  showToast(`已导入 ${file.name} 进行精修`, info.issues.length ? "warning" : "ok");
}

function setupDropzone(zoneEl, onFile) {
  if (!zoneEl) return;
  const setOver = (over) => zoneEl.classList.toggle("is-dragover", over);
  zoneEl.addEventListener("dragenter", (ev) => { ev.preventDefault(); setOver(true); });
  zoneEl.addEventListener("dragover", (ev) => { ev.preventDefault(); setOver(true); });
  zoneEl.addEventListener("dragleave", (ev) => {
    if (!zoneEl.contains(ev.relatedTarget)) setOver(false);
  });
  zoneEl.addEventListener("drop", (ev) => {
    ev.preventDefault();
    setOver(false);
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) onFile(file);
  });
}

function loadTestPattern(kind) {
  const labels = {
    stress: "内置 · 综合压力图",
    chart: "内置 · 24色卡",
    ramp: "内置 · 色轮",
    ramp2: "内置 · 灰阶",
  };
  const pattern = testPatterns[kind]();
  state.sampleToken = null;
  state.sampleKind = "builtin";
  setRawDecodeVisible(false);
  setSampleImage(pattern.width, pattern.height, pattern.data);
  if (el("testImage")) el("testImage").value = kind;
  document.querySelectorAll("#testSegmented .seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.test === kind);
  });
  const dngBtn = el("builtinDngBtn");
  if (dngBtn) dngBtn.classList.remove("active");
  const pill = el("sampleFilePill");
  if (pill) {
    pill.textContent = labels[kind] || kind;
    pill.classList.remove("is-empty");
  }
  el("sampleMeta").textContent = `内置图案：${kind} · ${pattern.width}×${pattern.height}`;
  drawScopes();
}

function initAccordions() {
  document.querySelectorAll(".acc-group .acc-head").forEach((head) => {
    head.addEventListener("click", () => {
      const group = head.closest(".acc-group");
      const collapsed = group.classList.toggle("is-collapsed");
      head.setAttribute("aria-expanded", String(!collapsed));
    });
  });
}

// ------------------------------------------------------------------ wiring
function initUI() {
  initAccordions();

  document.querySelectorAll(".views button[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setViewMode(Number(btn.dataset.view));
    });
  });

  if (el("swapAbBtn")) {
    el("swapAbBtn").addEventListener("click", swapAB);
  }
  let holdComparePrevView = null;
  const holdBtn = el("holdCompareBtn");
  const startHoldCompare = () => {
    if (holdComparePrevView !== null) return;
    holdComparePrevView = state.view;
    if (holdBtn) holdBtn.classList.add("is-holding");
    setViewMode(1);
  };
  const endHoldCompare = () => {
    if (holdComparePrevView === null) return;
    const prev = holdComparePrevView;
    holdComparePrevView = null;
    if (holdBtn) holdBtn.classList.remove("is-holding");
    setViewMode(prev);
  };
  if (holdBtn) {
    holdBtn.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      startHoldCompare();
    });
    holdBtn.addEventListener("keydown", (ev) => {
      if ((ev.key === " " || ev.key === "Enter") && !ev.repeat) {
        ev.preventDefault();
        startHoldCompare();
      }
    });
    holdBtn.addEventListener("keyup", (ev) => {
      if (ev.key === " " || ev.key === "Enter") endHoldCompare();
    });
    holdBtn.addEventListener("blur", endHoldCompare);
  }
  window.addEventListener("pointerup", endHoldCompare);
  window.addEventListener("pointercancel", endHoldCompare);
  syncViewButtons();

  document.querySelectorAll("#viewerCsSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setDisplayMode(btn.dataset.display));
  });

  document.querySelectorAll(".tabs button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tabs button").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      el(`panel-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "curves") drawCurvePanel();
      else if (btn.dataset.tab === "cknee") drawKneePanel();
      else if (btn.dataset.tab === "ceq") drawCeqPanel();
      else if (btn.dataset.tab === "ygam") drawYgamPanel();
    });
  });

  initStageControls();
  initScopesControls();
  initAdvancedControls();

  const handleSampleFile = (file) =>
    loadServerSample(file).catch((err) => {
      setStatus(`样张载入失败：${err.message}`, "error");
      showToast(`样张载入失败：${err.message}`, "error");
    });

  el("sampleFile").addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    if (file) handleSampleFile(file);
  });
  setupDropzone(el("sampleDropzone"), handleSampleFile);

  document.querySelectorAll("#testSegmented .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadTestPattern(btn.dataset.test));
  });
  if (el("builtinDngBtn")) {
    el("builtinDngBtn").addEventListener("click", () => {
      loadBuiltinDngSample().catch((err) => {
        setStatus(`常驻 DNG 载入失败：${err.message}`, "error");
        showToast(`常驻 DNG 载入失败：${err.message}`, "error");
      });
    });
    initBuiltinDngButton();
  }
  el("loadTest").addEventListener("click", () => {
    loadTestPattern(el("testImage").value);
  });

  el("exposureEv").addEventListener("input", (ev) => {
    state.exposureEv = Number(ev.target.value);
    syncPreControlsUI();
    if (state.compareMode) renderCompareTexture();
    draw();
    drawCurvePanel();
    scheduleThumbnailRefresh(120);
  });
  el("exposureEv").addEventListener("dblclick", () => {
    state.exposureEv = 0;
    syncPreControlsUI();
    if (state.compareMode) renderCompareTexture();
    draw();
    drawCurvePanel();
    scheduleThumbnailRefresh(120);
  });
  const onWbChange = () => {
    state.wbTemp = Number(el("wbTemp").value);
    state.wbTint = Number(el("wbTint").value);
    state.wbGain = computeWbGain(state.wbTemp, state.wbTint);
    syncPreControlsUI();
    if (state.compareMode) renderCompareTexture();
    draw();
    drawCurvePanel();
    scheduleThumbnailRefresh(120);
  };
  el("wbTemp").addEventListener("input", onWbChange);
  el("wbTint").addEventListener("input", onWbChange);
  el("wbTemp").addEventListener("dblclick", () => { state.wbTemp = 0; el("wbTemp").value = "0"; onWbChange(); });
  el("wbTint").addEventListener("dblclick", () => { state.wbTint = 0; el("wbTint").value = "0"; onWbChange(); });
  el("resetPreBtn").addEventListener("click", resetPreControls);

  const onRawOptionChange = () => {
    redecodeServerSample().catch((err) => setStatus(`RAW 重解码失败：${err.message}`, "error"));
  };
  el("rawWbMode").addEventListener("change", onRawOptionChange);
  el("rawHighlightMode").addEventListener("change", onRawOptionChange);
  if (el("rawDecodeMode")) el("rawDecodeMode").addEventListener("change", onRawOptionChange);
  if (el("cubeSourceOutput")) el("cubeSourceOutput").addEventListener("change", syncOutputConfigUI);
  if (el("ispOutput")) el("ispOutput").addEventListener("change", syncOutputConfigUI);
  if (el("rawExposureMode")) el("rawExposureMode").addEventListener("change", onRawOptionChange);

  el("cubeColorSpace").addEventListener("change", () => {
    syncCubeGammaOptions();
    state.cubeMetaEdited = true;
    syncOutputConfigUI();
  });
  el("cubeInputGamma").addEventListener("change", () => {
    if (el("cubeInputGamma").value === "blackmagic-film") {
      el("cubeColorSpace").value = "blackmagic-design";
    }
    syncCubeGammaOptions();
    state.cubeMetaEdited = true;
    syncOutputConfigUI();
  });
  el("cubeColorMatrix").addEventListener("change", () => {
    invalidateFitSeq();
    state.cubeMetaEdited = true;
    state.fitColorMatrix = null;
    if (state.compareMode && state.compareMode.isCubeDirect) scheduleDirectCubeRefresh(80);
  });
  if (el("cubeDirectCompareBtn")) {
    el("cubeDirectCompareBtn").addEventListener("click", () => {
      setCompareDirectCube().catch((err) => {
        showToast(`原始 .cube 预览失败：${err.message}`, "error");
      });
    });
  }
  el("cubeInputRange").addEventListener("change", () => {
    state.cubeMetaEdited = true;
    // the effective input transform changed: old fits and scores are stale
    invalidateFitSeq();
    invalidateDirectCube();
    invalidateEvaluation();
    state.fitInputRange = null;
    state.lastFitStats = null;
    state.lastEvaluation = null;
    state.lastEvaluationKey = null;
    const fitRes = el("fitResult");
    if (fitRes) { fitRes.hidden = true; fitRes.innerHTML = ""; }
    if (el("fitMeta")) el("fitMeta").textContent = "输入范围已变更：旧拟合成绩失效，请重新拟合。";
    if (el("exportMeta")) el("exportMeta").textContent = "输入范围已变更：旧导出成绩与评估已失效。";
    updateExportPathPreview();
  });
  if (el("exportName")) {
    el("exportName").addEventListener("input", updateExportPathPreview);
  }
  syncCubeGammaOptions();
  syncPreControlsUI();
  updateExportPathPreview();

  const handleCubeFile = (file) =>
    loadCube(file).catch((err) => {
      setStatus(`.cube 失败：${err.message}`, "error");
      showToast(`.cube 解析失败：${err.message}`, "error");
    });

  el("cubeFile").addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    if (file) handleCubeFile(file);
  });
  setupDropzone(el("cubeDropzone"), handleCubeFile);

  el("fitBtn").addEventListener("click", runFit);
  el("exportBtn").addEventListener("click", () => exportJft(true));
  el("exportSdBtn").addEventListener("click", () => exportSd(true));
  if (el("exportUnscoredBtn")) {
    el("exportUnscoredBtn").addEventListener("click", () => exportJft(false));
  }
  if (el("exportAllLooksSdBtn")) {
    el("exportAllLooksSdBtn").addEventListener("click", exportAllLooksSd);
  }

  const handleCalibFile = async (file) => {
    try {
      const preset = JSON.parse(await file.text());
      const m = preset.sensor_matrix;
      if (!Array.isArray(m) || m.length !== 9) throw new Error("sensor_matrix must be 9 numbers");
      state.calib = m.flat().map(Number);
      if (state.compareMode) renderCompareTexture();
      draw();
      scheduleThumbnailRefresh(120);
      const after = preset.stats && preset.stats.after;
      const msg = `已载入标定预设 (${file.name})：ΔE00 ${after ? after.de00_mean.toFixed(3) : "?"}`;
      el("exportMeta").textContent = msg;
      const sub = el("importSubMeta");
      if (sub) { sub.hidden = false; sub.textContent = msg; }
      setStatus(`已载入标定预设 ${file.name}`, "ok");
      showToast(msg, "ok");
    } catch (err) {
      setStatus(`标定预设失败：${err.message}`, "error");
      showToast(`标定预设失败：${err.message}`, "error");
    }
  };
  el("calibFile").addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    if (file) handleCalibFile(file);
  });
  setupDropzone(el("calibDropzone"), handleCalibFile);

  const handleJftFile = (file) =>
    importJft(file).catch((err) => {
      setStatus(`.JFT 导入失败：${err.message}`, "error");
      showToast(`.JFT 导入失败：${err.message}`, "error");
    });
  el("jftFile").addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    if (file) handleJftFile(file);
  });
  setupDropzone(el("jftDropzone"), handleJftFile);

  el("linkMat").addEventListener("change", () => {
    if (el("linkMat").checked) { state.hw.m1 = state.hw.m2.slice(); draw(); }
    syncMatrixInputs();
    updateTabDots();
    scheduleScopes();
  });

  el("amount").addEventListener("input", (ev) => {
    state.amount = Number(ev.target.value) / 100;
    el("amountOut").textContent = `${ev.target.value}%`;
    draw();
  });
  el("amountToggle").addEventListener("change", (ev) => {
    state.amount = ev.target.checked ? Number(el("amount").value) / 100 : 1;
    draw();
  });

  el("nativeContrast").addEventListener("change", async (ev) => {
    const on = ev.target.checked;
    state.nativeContrastOn = on;
    el("contrastLevel").disabled = !on;
    if (on) {
      const level = Number(el("contrastLevel").value);
      state.nativeContrastLevel = level;
      el("contrastOut").textContent = level > 0 ? `+${level}` : String(level);
      await applyNativeContrast(level);
    } else {
      state.nativeContrastSeq += 1;
      state.nativeContrastTone = null;
      state.nativeContrastSourceTone = null;
      uploadTone();
      draw();
      scheduleScopes();
      el("nativeMeta").textContent = "";
    }
  });
  el("contrastLevel").addEventListener("input", (ev) => {
    const level = Number(ev.target.value);
    state.nativeContrastLevel = level;
    el("contrastOut").textContent = level > 0 ? `+${level}` : String(level);
    if (el("nativeContrast").checked) applyNativeContrast(level);
  });
  el("contrastLevel").addEventListener("dblclick", () => {
    if (el("contrastLevel").disabled) return;
    el("contrastLevel").value = "0";
    state.nativeContrastLevel = 0;
    el("contrastOut").textContent = "0";
    if (el("nativeContrast").checked) applyNativeContrast(0);
  });
  if (el("nativeSaturation") && el("saturationLevel")) {
    const syncNativeSat = () => {
      const on = el("nativeSaturation").checked;
      const level = Number(el("saturationLevel").value);
      state.nativeSatOn = on;
      state.nativeSatLevel = level;
      el("saturationLevel").disabled = !on;
      el("saturationOut").textContent = level > 0 ? `+${level}` : String(level);
      draw();
      scheduleScopes();
      if (on) {
        const gain = (1 + level * 0.1).toFixed(2);
        el("nativeMeta").textContent = `机内饱和度近似预览 ${level > 0 ? "+" : ""}${level}（YCbCr 色度 ${gain}×，不写入 .JFT）`;
      } else {
        el("nativeMeta").textContent = "";
      }
    };
    el("nativeSaturation").addEventListener("change", syncNativeSat);
    el("saturationLevel").addEventListener("input", syncNativeSat);
    el("saturationLevel").addEventListener("dblclick", () => {
      if (el("saturationLevel").disabled) return;
      el("saturationLevel").value = "0";
      syncNativeSat();
    });
  }

  if (el("fixComplianceBtn")) {
    el("fixComplianceBtn").addEventListener("click", fixComplianceIssues);
  }
  if (el("fitSaveLookBtn")) {
    el("fitSaveLookBtn").addEventListener("click", () => {
      saveCurrentLookAndToast().catch((err) => {
        showToast(`保存风格失败：${err.message}`, "error");
      });
    });
  }

  initLookStripUI();
  initStockModesUI();
  initModuleToolbars();
  initMatrixPanel();
  initCurvePanel();
  initCeqPanel();
  initKneePanel();
  initYgamPanel();
}

// ------------------------------------------------------------------ stock modes
function cloneHw(hw) {
  return {
    shift: hw.shift,
    m2: hw.m2.slice(),
    m1: hw.m1.slice(),
    ycmat: hw.ycmat.slice(),
    ceq: hw.ceq.map((p) => p.slice()),
    ygam: hw.ygam.slice(),
    knee: hw.knee ? hw.knee.slice() : null,
    tone: new Uint16Array(hw.tone),
  };
}

function syncAbCornerBadges() {
  const wrap = el("abCornerBadges");
  if (!wrap) return;
  const show = state.view === 9 || state.view === 10;
  wrap.hidden = !show;
  if (!show) return;
  const refName = state.compareMode
    ? (state.compareMode.isCubeDirect
      ? `原始 .cube 直套 (${state.compareMode.inputSpace} · ${state.compareMode.colorMatrix})`
      : (state.compareMode.isStock !== false ? `原厂 ${state.compareMode.name}` : state.compareMode.name))
    : "Original";
  const curName = state.editMeta?.name || "当前 LUT";
  const aEl = el("abBadgeA");
  const bEl = el("abBadgeB");
  if (aEl) aEl.textContent = `A: ${refName}`;
  if (bEl) bEl.textContent = `B: ${curName}`;
}

function setViewMode(viewNum) {
  state.view = Number(viewNum);
  syncViewButtons();

  document.querySelectorAll("#viewerCsSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setDisplayMode(btn.dataset.display));
  });
  syncSplitHandlePosition();
  syncAbCornerBadges();
  draw();
}

function syncViewButtons() {
  document.querySelectorAll(".views button[data-view]").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.view) === state.view);
  });
  const splitBtn = document.querySelector('.views button[data-view="2"]');
  if (splitBtn) {
    const legacyText = state.compareMode ? "分屏 原厂 | 当前" : "分屏 Original | ISP";
    splitBtn.innerHTML = `左右划像<span class="sr-only"> ${legacyText}</span>`;
  }
  const swapBtn = el("swapAbBtn");
  if (swapBtn) swapBtn.disabled = !state.compareMode || Boolean(state.compareMode.isCubeDirect);
}

function float32ToB64(f32) {
  const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function invalidateDirectCube() {
  state.cubeDirectSeq += 1;
  clearTimeout(state.cubeDirectTimer);
  state.cubeDirectTimer = null;
}

function scheduleDirectCubeRefresh(delayMs = 120) {
  if (!state.compareMode || !state.compareMode.isCubeDirect || !state.cubeToken) return;
  clearTimeout(state.cubeDirectTimer);
  state.cubeDirectTimer = setTimeout(() => {
    setCompareDirectCube({ keepView: true, silent: true }).catch(() => { /* ignore transient */ });
  }, delayMs);
}

async function setCompareDirectCube(options = {}) {
  const { gl } = glState;
  const s = state.sample;
  if (!gl || !s || !state.cubeToken) {
    if (!options.silent) showToast("请先载入 .cube 文件", "warning", 1800);
    return null;
  }
  const seq = ++state.cubeDirectSeq;
  const inputSpace = selectedFitInputSpace();
  const colorMatrix = selectedFitColorMatrix();
  const btn = el("cubeDirectCompareBtn");
  if (btn && !options.silent) {
    btn.disabled = true;
    btn.textContent = "正在生成原始 .cube 预览…";
  }
  try {
    const payload = {
      cube_token: state.cubeToken,
      input_space: inputSpace,
      color_matrix: colorMatrix,
      source_output: selectedSourceOutput(),
      isp_output: selectedIspOutput(),
      input_range: selectedFitInputRange(),
      exposure_ev: state.exposureEv,
      wb_gain: state.wbGain,
      calib: state.calib,
      // the same pixels the viewer shows: no 1024-vs-1600 resample mismatch
      max_side: Math.max(s.width, s.height),
    };
    if (state.sampleToken) {
      payload.sample_token = state.sampleToken;
    } else {
      payload.image_b64 = float32ToB64(s.data);
      payload.width = s.width;
      payload.height = s.height;
    }
    const res = await api("/api/cube/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (seq !== state.cubeDirectSeq) return null;
    const w = Number(res.headers.get("X-Width")) || s.width;
    const h = Number(res.headers.get("X-Height")) || s.height;
    const buf = await res.arrayBuffer();
    if (seq !== state.cubeDirectSeq) return null;
    const floats = new Float32Array(buf);
    gl.bindTexture(gl.TEXTURE_2D, glState.compareTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, floats);
    glState.compareWidth = w;
    glState.compareHeight = h;
    glState.compareIsFloat = true;

    state.compareExplicitlyCleared = false;
    state.compareMode = {
      id: "__cube_direct__",
      name: `原始 ${state.cubeName || ".cube"} 直套`,
      isStock: false,
      isCubeDirect: true,
      cubeToken: state.cubeToken,
      inputSpace,
      colorMatrix,
    };
    const isCompareView = state.view === 2 || state.view === 8 || state.view === 9 || state.view === 10;
    if (!options.keepView && !isCompareView) {
      state.view = 2;
    }
    syncViewButtons();
    updateStockModeSelectionUI();
    syncLookStripSelection();
    syncAbCornerBadges();
    draw();
    if (!options.silent) {
      showToast(`参考基准 A 已设为原始 .cube 3D 直套 (${inputSpace} · ${colorMatrix})`, "ok", 2600);
    }
    return state.compareMode;
  } finally {
    if (btn && !options.silent) {
      btn.disabled = !state.cubeToken;
      btn.textContent = "设为 A 对比：原始 .cube 直套";
    }
  }
}

function swapAB() {
  if (!state.compareMode || !state.hw || state.compareMode.isCubeDirect) {
    showToast("原始 3D .cube 仅支持作为参考基准 A，无法交换到硬件编辑 B", "warning", 2000);
    return;
  }
  const prevHw = cloneHw(state.hw);
  const prevEditMeta = {
    ...(state.editMeta || { id: null, name: "当前 LUT", isp_key: null, isStock: false, summary: null }),
  };
  const prevCmp = state.compareMode;

  state.hw = cloneHw(prevCmp.hw);
  state.editMeta = {
    id: prevCmp.id || null,
    name: prevCmp.name || "参考 A",
    isp_key: prevCmp.isp_key ?? null,
    isStock: prevCmp.isStock !== false,
    summary: prevCmp.summary || null,
  };
  state.ycSatShape = Math.hypot(...state.hw.ycmat.slice(3, 7)) > 2
    ? state.hw.ycmat.slice(3, 7)
    : NEUTRAL_YC.slice(3, 7);
  el("linkMat").checked = !state.hw.m1.some((v, i) => v !== state.hw.m2[i]);

  state.compareMode = {
    id: prevEditMeta.id || "__swapped_b__",
    name: prevEditMeta.name || "当前 LUT",
    isp_key: prevEditMeta.isp_key ?? null,
    hw: prevHw,
    summary: prevEditMeta.summary || null,
    isStock: Boolean(prevEditMeta.isStock),
  };
  renderCompareTexture();
  syncViewButtons();

  document.querySelectorAll("#viewerCsSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setDisplayMode(btn.dataset.display));
  });
  updateStockModeSelectionUI();
  syncLookStripSelection();
  syncAll();
  drawScopes();
  showToast(`已交换 A/B：A=${state.compareMode.name} · B=${state.editMeta.name}`, "info", 2000);
}

function formatStockModeSummary(mode) {
  if (!mode || !mode.summary) return "";
  const s = mode.summary;
  const chText = s.three_channel_curve ? "3ch曲线" : "1ch曲线";
  const matText = s.m1_eq_m2 ? "M1=M2" : "M1≠M2";
  const satLo = s.ceq_sat_range[0].toFixed(2);
  const satHi = s.ceq_sat_range[1].toFixed(2);
  const ycText = `YCMAT ${s.ycmat_chroma_gain.toFixed(2)}×`;
  const issueText = s.fp_l_issues && s.fp_l_issues.length ? ` · ⚠${s.fp_l_issues.length}项边界` : "";
  const orgNote = s.ceq_org_standard ? "" : ` (ORG=${s.ceq_org_sat_base})`;
  return `Key ${mode.isp_key} · ${chText} · ${matText} · ${ycText} · CEQ Sat ${satLo}×~${satHi}×${orgNote}${issueText}`;
}

function updateStockModeSelectionUI() {
  const sel = el("stockModeSelect");
  const summaryEl = el("stockModeSummary");
  const keyBadge = el("stockModeKeyBadge");
  const loadBtn = el("stockLoadBtn");
  const cmpBtn = el("stockCompareBtn");
  if (!sel) return;
  const mode = state.stockModes.find((m) => m.id === sel.value) || null;
  if (!mode) {
    if (loadBtn) loadBtn.disabled = true;
    if (cmpBtn) {
      cmpBtn.disabled = true;
      cmpBtn.classList.remove("active");
      cmpBtn.setAttribute("aria-pressed", "false");
      cmpBtn.textContent = "设为分屏对比基准";
    }
    return;
  }
  if (loadBtn) loadBtn.disabled = false;
  if (cmpBtn) {
    cmpBtn.disabled = false;
    const isComparingThis = Boolean(state.compareMode && state.compareMode.id === mode.id);
    cmpBtn.classList.toggle("active", isComparingThis);
    cmpBtn.setAttribute("aria-pressed", String(isComparingThis));
    cmpBtn.textContent = isComparingThis ? "取消对比基准" : "设为分屏对比基准";
  }
  if (keyBadge) keyBadge.textContent = `Key ${mode.isp_key}`;
  if (summaryEl) summaryEl.textContent = formatStockModeSummary(mode);
}

async function fetchStockModeDetail(modeId) {
  if (state.stockModeCache[modeId]) return state.stockModeCache[modeId];
  const res = await api(`/api/stock-modes/${encodeURIComponent(modeId)}`);
  const info = await res.json();
  const detail = {
    id: info.id,
    name: info.name,
    fw_name: info.fw_name,
    isp_key: info.isp_key,
    hw: hwFromServer(info.hw),
    summary: info.summary,
  };
  state.stockModeCache[modeId] = detail;
  return detail;
}

async function loadStockModeIntoEditor(modeId) {
  const detail = await fetchStockModeDetail(modeId);
  state.hw = cloneHw(detail.hw);
  state.ycSatShape = Math.hypot(...state.hw.ycmat.slice(3, 7)) > 2
    ? state.hw.ycmat.slice(3, 7)
    : NEUTRAL_YC.slice(3, 7);
  el("linkMat").checked = !state.hw.m1.some((v, i) => v !== state.hw.m2[i]);
  state.lookSource = "stock-edit";
  clearCubeAssociation("原厂 Color Mode 没有源 .cube：导出将没有参考评分");
  state.lastFitStats = null;
  state.currentLookId = null;
  state.editMeta = {
    id: detail.id,
    name: detail.name,
    isp_key: detail.isp_key,
    isStock: true,
    summary: detail.summary,
  };
  const sel = el("stockModeSelect");
  if (sel && sel.value !== detail.id) {
    sel.value = detail.id;
  }
  const exportInput = el("exportName");
  if (exportInput && !state.cubeToken) {
    exportInput.value = `fpl_${detail.id}`;
    updateExportPathPreview();
  }
  syncAll();
  updateStockModeSelectionUI();
  syncLookStripSelection();
  drawScopes();
  const issueCount = detail.summary.fp_l_issues ? detail.summary.fp_l_issues.length : 0;
  setStatus(`已载入原厂 ${detail.name} (Key ${detail.isp_key})`, issueCount ? "" : "ok");
  showToast(
    issueCount
      ? `已载入原厂 ${detail.name}（含 ${issueCount} 项边界值，可微调或点击“修正边界”后导出）`
      : `已载入原厂 ${detail.name} (Key ${detail.isp_key})`,
    issueCount ? "warning" : "ok",
  );
  return detail;
}

async function fetchCustomLookDetail(lookId) {
  if (state.customLookCache[lookId]) return state.customLookCache[lookId];
  const res = await api(`/api/looks/${encodeURIComponent(lookId)}`);
  const info = await res.json();
  const detail = {
    ...info,
    hw: hwFromServer(info.hw),
  };
  state.customLookCache[lookId] = detail;
  return detail;
}

async function loadCustomLookIntoEditor(lookId) {
  const detail = await fetchCustomLookDetail(lookId);
  state.hw = cloneHw(detail.hw);
  state.ycSatShape = Math.hypot(...state.hw.ycmat.slice(3, 7)) > 2
    ? state.hw.ycmat.slice(3, 7)
    : NEUTRAL_YC.slice(3, 7);
  el("linkMat").checked = !state.hw.m1.some((v, i) => v !== state.hw.m2[i]);
  state.lookSource = detail.source || "manual";
  clearCubeAssociation("已保存风格没有保留源 LUT 字节：导出将没有参考评分");
  const oldCfg = detail.source_config || {};
  if (oldCfg.isp_output && el("ispOutput")) {
    el("ispOutput").value = oldCfg.isp_output;
  } else if (el("ispOutput") && !oldCfg.isp_output) {
    // looks saved before M6.5 were fitted under the legacy 709/2.4 output
    el("ispOutput").value = "rec709-gamma24";
    showToast("旧风格未记录输出编码，按 legacy 709/2.4 解释", "warning", 3600);
  }
  if (oldCfg.source_output && el("cubeSourceOutput")) {
    el("cubeSourceOutput").value = oldCfg.source_output;
  }
  state.fitInputRange = oldCfg.fit_input_range || null;
  syncOutputConfigUI();
  state.lastFitStats = detail.stats || null;
  state.currentLookId = detail.id;
  state.editMeta = {
    id: detail.id,
    name: detail.name,
    isp_key: null,
    isStock: false,
    summary: detail.summary || null,
  };
  const exportInput = el("exportName");
  if (exportInput && !state.cubeToken) {
    exportInput.value = safeCubeStem(detail.name);
    updateExportPathPreview();
  }
  syncAll();
  syncLookStripSelection();
  drawScopes();
  setStatus(`已载入风格 ${detail.name}`, "ok");
  showToast(`已载入风格 "${detail.name}"`, "ok");
  return detail;
}

async function setCompareBaseline(modeIdOrObj, options = {}) {
  if (!modeIdOrObj) {
    invalidateDirectCube();
    state.compareMode = null;
    state.compareExplicitlyCleared = true;
    syncViewButtons();

  document.querySelectorAll("#viewerCsSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setDisplayMode(btn.dataset.display));
  });
    updateStockModeSelectionUI();
    syncLookStripSelection();
    draw();
    return null;
  }
  state.compareExplicitlyCleared = false;
  let nextCompare;
  if (typeof modeIdOrObj === "object" && modeIdOrObj.hw) {
    const rawHw = modeIdOrObj.hw;
    const hw = typeof rawHw.tone === "string"
      ? hwFromServer(rawHw)
      : cloneHw(rawHw);
    nextCompare = {
      id: modeIdOrObj.id || "custom",
      name: modeIdOrObj.name || "参考基准",
      isp_key: modeIdOrObj.isp_key ?? null,
      hw,
      summary: modeIdOrObj.summary || null,
      isStock: Boolean(modeIdOrObj.isStock),
    };
  } else {
    const isStock = state.stockModes.some((m) => m.id === modeIdOrObj) || Boolean(options.isStock);
    if (isStock) {
      const detail = await fetchStockModeDetail(modeIdOrObj);
      nextCompare = {
        id: detail.id,
        name: detail.name,
        isp_key: detail.isp_key,
        hw: cloneHw(detail.hw),
        summary: detail.summary,
        isStock: true,
      };
    } else {
      const detail = await fetchCustomLookDetail(modeIdOrObj);
      nextCompare = {
        id: detail.id,
        name: detail.name,
        isp_key: null,
        hw: cloneHw(detail.hw),
        summary: detail.summary || null,
        isStock: false,
      };
    }
  }
  state.compareMode = nextCompare;
  const isCompareView = state.view === 2 || state.view === 8 || state.view === 9 || state.view === 10;
  if (!options.keepView && !isCompareView) {
    state.view = 2;
  }
  renderCompareTexture();
  syncViewButtons();

  document.querySelectorAll("#viewerCsSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setDisplayMode(btn.dataset.display));
  });
  updateStockModeSelectionUI();
  syncLookStripSelection();
  draw();
  if (!options.silent) {
    const label = nextCompare.isStock ? `原厂 ${nextCompare.name} (Key ${nextCompare.isp_key})` : nextCompare.name;
    showToast(`参考基准 A 已设为 ${label}`, "info", 2200);
  }
  return state.compareMode;
}

async function saveCurrentLook(name, options = {}) {
  if (!state.hw) throw new Error("no hardware table loaded");
  const lookName = (name && String(name).trim())
    || (el("exportName") && el("exportName").value.trim())
    || state.editMeta?.name
    || "studio";
  const body = {
    id: options.id || undefined,
    name: lookName,
    source: options.source || state.lookSource || "manual",
    source_cube_name: options.source_cube_name !== undefined
      ? options.source_cube_name
      : (state.cubeName || null),
    source_cube_token: state.cubeToken || null,
    source_config: state.cubeToken ? {
      input_space: selectedFitInputSpace(),
      color_matrix: selectedFitColorMatrix(),
      source_output: selectedSourceOutput(),
      isp_output: selectedIspOutput(),
      fit_input_range: state.fitInputRange || null,
    } : null,
    stats: options.stats !== undefined ? options.stats : (state.lastFitStats || null),
    color_mgmt: options.color_mgmt !== undefined
      ? options.color_mgmt
      : (state.cubeToken ? selectedExportMetadata() : null),
    hw: hwForUpload(),
  };
  const res = await api("/api/looks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const saved = await res.json();
  state.customLookCache[saved.id] = {
    ...saved,
    hw: hwFromServer(saved.hw),
  };
  state.currentLookId = saved.id;
  state.editMeta = {
    id: saved.id,
    name: saved.name,
    isp_key: null,
    isStock: false,
    summary: null,
  };
  await fetchLooks({ skipPrefetch: true });
  renderLookStrip();
  syncLookStripSelection();
  flushThumbnailQueue();
  draw();
  return saved;
}

async function saveCurrentLookAndToast(name) {
  const saved = await saveCurrentLook(name);
  showToast(`已保存 "${saved.name}" 到我的风格库`, "ok", 2200);
  return saved;
}

async function renameCustomLook(lookId, newName) {
  const trimmed = String(newName || "").trim();
  if (!trimmed) return null;
  const res = await api(`/api/looks/${encodeURIComponent(lookId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: trimmed }),
  });
  const updated = await res.json();
  state.customLookCache[lookId] = {
    ...updated,
    hw: hwFromServer(updated.hw),
  };
  if (state.editMeta && !state.editMeta.isStock && state.editMeta.id === lookId) {
    state.editMeta.name = updated.name;
  }
  if (state.compareMode && !state.compareMode.isStock && state.compareMode.id === lookId) {
    state.compareMode.name = updated.name;
  }
  await fetchLooks({ skipPrefetch: true });
  renderLookStrip();
  syncLookStripSelection();
  flushThumbnailQueue();
  draw();
  showToast(`已重命名为 "${updated.name}"`, "ok", 1800);
  return updated;
}

async function deleteCustomLook(lookId) {
  const target = state.customLooks.find((l) => l.id === lookId);
  await api(`/api/looks/${encodeURIComponent(lookId)}`, { method: "DELETE" });
  delete state.customLookCache[lookId];
  if (state.currentLookId === lookId) state.currentLookId = null;
  if (state.editMeta && !state.editMeta.isStock && state.editMeta.id === lookId) {
    state.editMeta.id = null;
  }
  if (state.compareMode && !state.compareMode.isStock && state.compareMode.id === lookId) {
    await setCompareBaseline(null, { silent: true });
  }
  await fetchLooks({ skipPrefetch: true });
  renderLookStrip();
  syncLookStripSelection();
  flushThumbnailQueue();
  showToast(`已删除风格${target ? ` "${target.name}"` : ""}`, "info", 1800);
}

// ------------------------------------------------------------------ look filmstrip & batch WebGL2 thumbnails
let thumbTimer = null;
let thumbRafId = null;
let prefetchSeq = 0;

function renderHwThumbnailToCanvas(hw, targetCanvas) {
  const { gl, thumbFbo, thumbToneTex, thumbWidth, thumbHeight, thumbPixelBuf } = glState;
  if (!gl || !thumbFbo || !state.sample || !hw || !targetCanvas) return false;
  uploadToneTo(thumbToneTex, hw);
  gl.bindFramebuffer(gl.FRAMEBUFFER, thumbFbo);
  gl.viewport(0, 0, thumbWidth, thumbHeight);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, glState.imageTex);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, thumbToneTex);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, glState.imageTex);
  // uDisplayMode = 1: Rec.709 2.4 -> sRGB 2.2, the label a default 2D canvas
  // (always sRGB) interprets correctly.  Previously the raw P3/709 codes were
  // written into an sRGB ImageData, which shifted every thumbnail colour.
  applyUniforms(0, hw, 1.0, 0.0, 1);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.readPixels(0, 0, thumbWidth, thumbHeight, gl.RGBA, gl.UNSIGNED_BYTE, thumbPixelBuf);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  if (targetCanvas.width !== thumbWidth || targetCanvas.height !== thumbHeight) {
    targetCanvas.width = thumbWidth;
    targetCanvas.height = thumbHeight;
  }
  const ctx = targetCanvas.getContext("2d");
  if (!glState.thumbImageData) {
    glState.thumbImageData = ctx.createImageData(thumbWidth, thumbHeight);
  }
  const out = glState.thumbImageData.data;
  const stride = thumbWidth * 4;
  for (let y = 0; y < thumbHeight; y++) {
    const srcOff = (thumbHeight - 1 - y) * stride;
    const dstOff = y * stride;
    out.set(thumbPixelBuf.subarray(srcOff, srcOff + stride), dstOff);
  }
  ctx.putImageData(glState.thumbImageData, 0, 0);
  targetCanvas.dataset.renderedGen = String(state.thumbGen);
  return true;
}

function getCachedHwForCard(kind, id) {
  if (kind === "stock") return state.stockModeCache[id]?.hw || null;
  return state.customLookCache[id]?.hw || null;
}

function flushThumbnailQueue() {
  if (thumbRafId) {
    cancelAnimationFrame(thumbRafId);
    thumbRafId = null;
  }
  if (state.lookStripCollapsed || !state.sample || !glState.gl) return;
  const track = el("lookTrack");
  if (!track) return;
  const genStr = String(state.thumbGen);
  const pending = [];
  track.querySelectorAll(".look-card").forEach((card) => {
    const canvas = card.querySelector(".look-thumb-canvas");
    if (!canvas || canvas.dataset.renderedGen === genStr) return;
    const hw = getCachedHwForCard(card.dataset.kind, card.dataset.id);
    if (hw) pending.push({ canvas, hw });
  });
  if (!pending.length) return;

  const CHUNK = 6;
  let idx = 0;
  const step = () => {
    thumbRafId = null;
    if (state.lookStripCollapsed || String(state.thumbGen) !== genStr) return;
    const end = Math.min(idx + CHUNK, pending.length);
    for (; idx < end; idx++) {
      renderHwThumbnailToCanvas(pending[idx].hw, pending[idx].canvas);
    }
    if (idx < pending.length) {
      thumbRafId = requestAnimationFrame(step);
    }
  };
  step();
}

function scheduleThumbnailRefresh(delay = 120) {
  state.thumbGen += 1;
  clearTimeout(thumbTimer);
  thumbTimer = setTimeout(() => {
    flushThumbnailQueue();
  }, delay);
}

async function prefetchLookDetailsAndRender() {
  const seq = ++prefetchSeq;
  const tasks = [];
  for (const l of state.customLooks) {
    if (!state.customLookCache[l.id]) {
      tasks.push(() => fetchCustomLookDetail(l.id).catch(() => null));
    }
  }
  for (const m of state.stockModes) {
    if (!state.stockModeCache[m.id]) {
      tasks.push(() => fetchStockModeDetail(m.id).catch(() => null));
    }
  }
  const BATCH = 4;
  for (let i = 0; i < tasks.length; i += BATCH) {
    if (seq !== prefetchSeq) return;
    await Promise.all(tasks.slice(i, i + BATCH).map((fn) => fn()));
    if (seq !== prefetchSeq) return;
    flushThumbnailQueue();
  }
}

function formatCustomLookTitle(look) {
  const parts = [look.name];
  if (look.source_cube_name) parts.push(`来源: ${look.source_cube_name}`);
  else if (look.source) parts.push(`来源: ${look.source}`);
  if (look.stats && look.stats.match != null) {
    if (look.stats.kind === "protocol" && (look.stats.metrics_version || 0) >= 3) {
      const de = look.stats.de00_mean != null
        ? ` · ΔE00 ${Number(look.stats.de00_mean).toFixed(3)}` : "";
      parts.push(`Match ${look.stats.match}%${de}`);
    } else {
      parts.push("旧评分未验证");
    }
  }
  if (look.summary && look.summary.fp_l_issues && look.summary.fp_l_issues.length) {
    parts.push(`⚠ ${look.summary.fp_l_issues.length} 项边界`);
  }
  return parts.join(" · ");
}

function syncLookStripSelection() {
  const track = el("lookTrack");
  if (!track) return;
  track.querySelectorAll(".look-card").forEach((card) => {
    const isStock = card.dataset.kind === "stock";
    const id = card.dataset.id;
    const isEdit = Boolean(state.editMeta && state.editMeta.id === id && Boolean(state.editMeta.isStock) === isStock);
    const isRef = Boolean(state.compareMode && state.compareMode.id === id && Boolean(state.compareMode.isStock) === isStock);
    card.classList.toggle("is-edit", isEdit);
    card.classList.toggle("is-ref", isRef);

    const badges = card.querySelector(".look-card-badges");
    if (badges) {
      badges.innerHTML =
        (isRef ? '<span class="look-badge is-ref">REF</span>' : "") +
        (isEdit ? '<span class="look-badge is-edit">EDIT</span>' : "");
    }
    const refBtn = card.querySelector(".is-ref-btn");
    if (refBtn) {
      refBtn.classList.toggle("is-active", isRef);
      refBtn.setAttribute("aria-pressed", String(isRef));
    }
  });
}

function startInlineRename(card, look) {
  const nameEl = card.querySelector(".look-card-name");
  if (!nameEl || card.querySelector(".look-rename-input")) return;
  const input = document.createElement("input");
  input.type = "text";
  input.className = "look-rename-input";
  input.value = look.name;
  input.setAttribute("aria-label", `重命名 ${look.name}`);
  nameEl.replaceWith(input);
  input.focus();
  input.select();

  let finished = false;
  const cleanup = (revert) => {
    if (finished) return;
    finished = true;
    const span = document.createElement("span");
    span.className = "look-card-name";
    span.textContent = revert ? look.name : (input.value.trim() || look.name);
    input.replaceWith(span);
  };

  input.addEventListener("click", (ev) => ev.stopPropagation());
  input.addEventListener("keydown", (ev) => {
    ev.stopPropagation();
    if (ev.key === "Enter") {
      ev.preventDefault();
      const next = input.value.trim();
      cleanup(false);
      if (next && next !== look.name) {
        renameCustomLook(look.id, next).catch((err) => {
          showToast(`重命名失败：${err.message}`, "error");
          renderLookStrip();
        });
      }
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      cleanup(true);
    }
  });
  input.addEventListener("blur", () => {
    if (finished) return;
    const next = input.value.trim();
    cleanup(false);
    if (next && next !== look.name) {
      renameCustomLook(look.id, next).catch((err) => {
        showToast(`重命名失败：${err.message}`, "error");
        renderLookStrip();
      });
    }
  });
}

function buildLookCard(item) {
  const isStock = item.kind === "stock";
  const card = document.createElement("div");
  card.className = "look-card";
  card.setAttribute("role", "listitem");
  card.dataset.kind = item.kind;
  card.dataset.id = item.id;
  card.title = isStock ? `${item.name} · ${formatStockModeSummary(item)}` : formatCustomLookTitle(item);

  const thumbWrap = document.createElement("div");
  thumbWrap.className = "look-card-thumb-wrap";

  const canvas = document.createElement("canvas");
  canvas.className = "look-thumb-canvas";
  canvas.width = glState.thumbWidth || 160;
  canvas.height = glState.thumbHeight || 106;

  const badges = document.createElement("div");
  badges.className = "look-card-badges";

  const actions = document.createElement("div");
  actions.className = "look-card-actions";

  const refBtn = document.createElement("button");
  refBtn.type = "button";
  refBtn.className = "look-action-btn is-ref-btn";
  refBtn.textContent = "REF";
  refBtn.title = "设为分屏对比基准 A";
  refBtn.setAttribute("aria-pressed", "false");
  refBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const isAlreadyRef = Boolean(
      state.compareMode && state.compareMode.id === item.id && Boolean(state.compareMode.isStock) === isStock
    );
    setCompareBaseline(isAlreadyRef ? null : item.id, { isStock }).catch((err) => {
      showToast(`设置对比基准失败：${err.message}`, "error");
    });
  });
  actions.appendChild(refBtn);

  if (!isStock) {
    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.className = "look-action-btn look-action-rename";
    renameBtn.textContent = "✎";
    renameBtn.title = "重命名风格";
    renameBtn.setAttribute("aria-label", `重命名 ${item.name}`);
    renameBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      startInlineRename(card, item);
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "look-action-btn look-action-delete";
    delBtn.textContent = "×";
    delBtn.title = "删除风格";
    delBtn.setAttribute("aria-label", `删除 ${item.name}`);
    delBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      deleteCustomLook(item.id).catch((err) => {
        showToast(`删除风格失败：${err.message}`, "error");
      });
    });
    actions.append(renameBtn, delBtn);
  }

  thumbWrap.append(canvas, badges, actions);

  const meta = document.createElement("div");
  meta.className = "look-card-meta";
  const nameEl = document.createElement("span");
  nameEl.className = "look-card-name";
  nameEl.textContent = item.name;

  const tagEl = document.createElement("span");
  if (isStock) {
    tagEl.className = "look-card-tag is-stock";
    tagEl.textContent = "fp L";
  } else if (item.stats && item.stats.match != null
             && item.stats.kind === "protocol" && (item.stats.metrics_version || 0) >= 3) {
    tagEl.className = "look-card-tag is-match";
    tagEl.textContent = `Match ${item.stats.match}%`;
  } else if (item.stats && item.stats.match != null) {
    tagEl.className = "look-card-tag is-custom";
    tagEl.textContent = "未验证";
  } else {
    tagEl.className = "look-card-tag is-custom";
    tagEl.textContent = item.source === "jft-import" ? "JFT" : "自定义";
  }
  meta.append(nameEl, tagEl);
  card.append(thumbWrap, meta);

  card.addEventListener("click", (ev) => {
    if (card.querySelector(".look-rename-input")) return;
    if (ev.shiftKey) {
      setCompareBaseline(item.id, { isStock }).catch((err) => {
        showToast(`设置对比基准失败：${err.message}`, "error");
      });
      return;
    }
    const loader = isStock ? loadStockModeIntoEditor(item.id) : loadCustomLookIntoEditor(item.id);
    loader.catch((err) => {
      showToast(`载入风格失败：${err.message}`, "error");
    });
  });

  card.addEventListener("contextmenu", (ev) => {
    ev.preventDefault();
    setCompareBaseline(item.id, { isStock }).catch((err) => {
      showToast(`设置对比基准失败：${err.message}`, "error");
    });
  });

  return card;
}

function renderLookStrip() {
  const track = el("lookTrack");
  if (!track) return;
  const stockCountEl = el("stockLookCount");
  const customCountEl = el("customLookCount");
  if (stockCountEl) stockCountEl.textContent = String(state.stockModes.length);
  if (customCountEl) customCountEl.textContent = String(state.customLooks.length);
  updateExportAllLooksButtons();

  const items = [];
  if (state.lookFilter === "all" || state.lookFilter === "custom") {
    for (const l of state.customLooks) items.push({ ...l, kind: "custom" });
  }
  if (state.lookFilter === "all" || state.lookFilter === "stock") {
    for (const m of state.stockModes) items.push({ ...m, kind: "stock" });
  }

  track.innerHTML = "";
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "look-track-empty";
    empty.textContent = state.lookFilter === "custom"
      ? "本地风格库为空，点击右侧「+ 保存当前到风格库」即可永久保存。"
      : "暂无可用的 Look 预设。";
    track.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const item of items) {
    frag.appendChild(buildLookCard(item));
  }
  track.appendChild(frag);
  syncLookStripSelection();
  flushThumbnailQueue();
}

function setLookFilter(filter) {
  state.lookFilter = filter || "all";
  document.querySelectorAll("#lookFilterSeg .seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.filter === state.lookFilter);
  });
  renderLookStrip();
}

function setLookStripCollapsed(collapsed) {
  state.lookStripCollapsed = Boolean(collapsed);
  const strip = el("lookStrip");
  const hdrBtn = el("toggleLookStripBtn");
  const barBtn = el("collapseLookStripBtn");
  if (strip) strip.classList.toggle("is-collapsed", state.lookStripCollapsed);
  if (hdrBtn) {
    hdrBtn.classList.toggle("active", !state.lookStripCollapsed);
    hdrBtn.setAttribute("aria-expanded", String(!state.lookStripCollapsed));
    hdrBtn.textContent = state.lookStripCollapsed ? "风格画廊 ▸" : "风格画廊 ▾";
  }
  if (barBtn) {
    barBtn.setAttribute("aria-expanded", String(!state.lookStripCollapsed));
    barBtn.textContent = state.lookStripCollapsed ? "展开 ▾" : "收起 ▴";
  }
  requestAnimationFrame(() => {
    syncSplitHandlePosition();
    if (!state.lookStripCollapsed) flushThumbnailQueue();
  });
}

function initLookStripUI() {
  document.querySelectorAll("#lookFilterSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setLookFilter(btn.dataset.filter));
  });
  if (el("saveLookBtn")) {
    el("saveLookBtn").addEventListener("click", () => {
      saveCurrentLookAndToast().catch((err) => {
        showToast(`保存风格失败：${err.message}`, "error");
      });
    });
  }
  if (el("stripExportAllBtn")) {
    el("stripExportAllBtn").addEventListener("click", exportAllLooksSd);
  }
  updateExportAllLooksButtons();
  if (el("toggleLookStripBtn")) {
    el("toggleLookStripBtn").addEventListener("click", () => {
      setLookStripCollapsed(!state.lookStripCollapsed);
    });
  }
  if (el("collapseLookStripBtn")) {
    el("collapseLookStripBtn").addEventListener("click", () => {
      setLookStripCollapsed(!state.lookStripCollapsed);
    });
  }
  const track = el("lookTrack");
  if (track) {
    track.addEventListener("wheel", (ev) => {
      if (Math.abs(ev.deltaY) > Math.abs(ev.deltaX)) {
        track.scrollLeft += ev.deltaY;
        ev.preventDefault();
      }
    }, { passive: false });
  }
}

async function fetchLooks(options = {}) {
  try {
    const res = await api("/api/looks");
    const info = await res.json();
    state.customLooks = info.looks || [];
    const validIds = new Set(state.customLooks.map((l) => l.id));
    for (const k of Object.keys(state.customLookCache)) {
      if (!validIds.has(k)) delete state.customLookCache[k];
    }
    renderLookStrip();
    if (!options.skipPrefetch) {
      prefetchLookDetailsAndRender();
    }
  } catch (err) {
    state.customLooks = [];
    renderLookStrip();
  }
}

async function fetchStockModes() {
  const sel = el("stockModeSelect");
  const summaryEl = el("stockModeSummary");
  const keyBadge = el("stockModeKeyBadge");
  try {
    const res = await api("/api/stock-modes");
    const info = await res.json();
    if (!info.available || !info.modes || !info.modes.length) {
      state.stockModes = [];
      if (sel) {
        sel.innerHTML = '<option value="">未检测到本地固件镜像</option>';
        sel.disabled = true;
      }
      if (keyBadge) keyBadge.textContent = "未检测到";
      if (summaryEl) summaryEl.textContent = "未检测到本地 fp L 3.02 MAIN/DATA 镜像（可设置 $FPL_MAIN / $FPL_DATA）";
      updateStockModeSelectionUI();
      renderLookStrip();
      return;
    }
    state.stockModes = info.modes;
    if (sel) {
      sel.innerHTML = "";
      for (const m of info.modes) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = `${m.name} (Key ${m.isp_key})`;
        sel.appendChild(opt);
      }
      sel.disabled = false;
    }
    updateStockModeSelectionUI();
    renderLookStrip();
    if (!state.compareMode && !state.compareExplicitlyCleared && state.stockModes.some((m) => m.id === "standard")) {
      await setCompareBaseline("standard", { silent: true, keepView: true });
    }
    prefetchLookDetailsAndRender();
  } catch (err) {
    if (keyBadge) keyBadge.textContent = "不可用";
    if (summaryEl) summaryEl.textContent = `原厂模式加载失败：${err.message}`;
    renderLookStrip();
  }
}

function initStockModesUI() {
  const sel = el("stockModeSelect");
  const loadBtn = el("stockLoadBtn");
  const cmpBtn = el("stockCompareBtn");
  if (sel) {
    sel.addEventListener("change", updateStockModeSelectionUI);
  }
  if (loadBtn) {
    loadBtn.addEventListener("click", () => {
      const id = sel && sel.value;
      if (!id) return;
      loadStockModeIntoEditor(id).catch((err) => {
        setStatus(`载入原厂模式失败：${err.message}`, "error");
        showToast(`载入原厂模式失败：${err.message}`, "error");
      });
    });
  }
  if (cmpBtn) {
    cmpBtn.addEventListener("click", () => {
      const id = sel && sel.value;
      if (!id) return;
      const nextId = state.compareMode && state.compareMode.id === id ? null : id;
      setCompareBaseline(nextId).catch((err) => {
        setStatus(`设置对比基准失败：${err.message}`, "error");
        showToast(`设置对比基准失败：${err.message}`, "error");
      });
    });
  }
}

// ------------------------------------------------------------------ stage zoom, pan, split & eyedropper
let lastHoverClient = null;
let stageDraggingSplit = false;
let stagePanDrag = null;

function outputCodeToLab(rCode, gCode, bCode, encoding = state.ispOutput || "srgb-g22") {
  const gamma = encoding === "rec709-gamma24" ? 2.4 : 2.2;
  const r = Math.pow(clamp(rCode, 0, 1), gamma);
  const g = Math.pow(clamp(gCode, 0, 1), gamma);
  const b = Math.pow(clamp(bCode, 0, 1), gamma);
  const x = (0.4123907993 * r + 0.3575843394 * g + 0.1804807884 * b) / 0.95047;
  const y = 0.2126390059 * r + 0.7151686788 * g + 0.0721923154 * b;
  const z = (0.0193308187 * r + 0.1191947798 * g + 0.9505321522 * b) / 1.08883;
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x), fy = f(y), fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function rec709CodeToLab(rCode, gCode, bCode) {
  // legacy explicit 2.4 helper kept for the compatibility path
  return outputCodeToLab(rCode, gCode, bCode, "rec709-gamma24");
}

function rec709Rgb8ToLab(r8, g8, b8) {
  return rec709CodeToLab(r8 / 255, g8 / 255, b8 / 255);
}

function syncSplitHandlePosition() {
  const handle = el("splitHandle");
  const view = el("view");
  const stage = el("stage");
  const resetBtn = el("resetSplitBtn");
  const isWipe = state.view === 2 || state.view === 8;
  if (resetBtn) resetBtn.hidden = !isWipe;
  if (!handle || !view || !stage) return;
  handle.style.display = isWipe ? "block" : "none";
  if (!isWipe) return;
  const isHoriz = state.view === 8;
  handle.classList.toggle("is-horizontal", isHoriz);
  handle.title = isHoriz ? "上下拖动改变分屏位置" : "左右拖动改变分屏位置";
  const vr = view.getBoundingClientRect();
  const sr = stage.getBoundingClientRect();
  if (isHoriz) {
    handle.style.left = "";
    if (vr.height > 0 && sr.height > 0) {
      const y = vr.top - sr.top + (1 - state.split) * vr.height;
      handle.style.top = `${clamp(y, 0, sr.height)}px`;
    } else {
      handle.style.top = `${(1 - state.split) * 100}%`;
    }
  } else {
    handle.style.top = "";
    if (vr.width > 0 && sr.width > 0) {
      const x = vr.left - sr.left + state.split * vr.width;
      handle.style.left = `${clamp(x, 0, sr.width)}px`;
    } else {
      handle.style.left = `${state.split * 100}%`;
    }
  }
}

function applyStageTransform() {
  const stage = el("stage");
  const vt = el("viewTransform");
  const canvas = el("view");
  const readout = el("zoomReadout");
  if (!stage || !vt || !canvas) return;
  if (state.zoomMode === "fit") {
    stage.classList.add("is-fit");
    stage.classList.remove("is-zoomed", "is-zoom-200");
    vt.style.transform = "none";
    state.panX = 0;
    state.panY = 0;
    if (readout) readout.textContent = "Fit";
  } else {
    const z = Number(state.zoomMode) || 1;
    stage.classList.remove("is-fit");
    stage.classList.add("is-zoomed");
    stage.classList.toggle("is-zoom-200", z >= 2);
    const maxPanX = Math.max(120, canvas.width * z * 0.6);
    const maxPanY = Math.max(120, canvas.height * z * 0.6);
    state.panX = clamp(state.panX, -maxPanX, maxPanX);
    state.panY = clamp(state.panY, -maxPanY, maxPanY);
    vt.style.transform = `translate(${state.panX.toFixed(1)}px, ${state.panY.toFixed(1)}px) scale(${z})`;
    if (readout) readout.textContent = `${Math.round(z * 100)}%`;
  }
  syncSplitHandlePosition();
}

function displayRgb8ToOutputCode(r8, g8, b8, mode = state.displayMode,
                                encoding = state.ispOutput || "srgb-g22") {
  const r = r8 / 255;
  const g = g8 / 255;
  const b = b8 / 255;
  const outGamma = encoding === "rec709-gamma24" ? 2.4 : 2.2;
  if (mode === "p3_22") {
    const lr = Math.pow(r, 2.2);
    const lg = Math.pow(g, 2.2);
    const lb = Math.pow(b, 2.2);
    const l709r = clamp(M_P3_TO_709[0] * lr + M_P3_TO_709[1] * lg + M_P3_TO_709[2] * lb, 0, 1);
    const l709g = clamp(M_P3_TO_709[3] * lr + M_P3_TO_709[4] * lg + M_P3_TO_709[5] * lb, 0, 1);
    const l709b = clamp(M_P3_TO_709[6] * lr + M_P3_TO_709[7] * lg + M_P3_TO_709[8] * lb, 0, 1);
    return [Math.pow(l709r, 1 / outGamma), Math.pow(l709g, 1 / outGamma),
            Math.pow(l709b, 1 / outGamma)];
  }
  // sRGB-primaries canvas with a pure 2.2 target: a 2.2 code is passed through
  if (encoding !== "rec709-gamma24") return [r, g, b];
  return [Math.pow(r, 2.2 / 2.4), Math.pow(g, 2.2 / 2.4), Math.pow(b, 2.2 / 2.4)];
}

// compatibility name used by older call sites
function displayRgb8ToRec709Code(r8, g8, b8, mode = state.displayMode) {
  return displayRgb8ToOutputCode(r8, g8, b8, mode);
}

function ensurePickTarget(width, height) {
  const { gl, pickTex, pickFbo } = glState;
  if (!gl || !pickTex || !pickFbo || !glState.floatPickAvailable) return false;
  if (glState.pickWidth !== width || glState.pickHeight !== height) {
    gl.bindTexture(gl.TEXTURE_2D, pickTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, pickFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, pickTex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      glState.floatPickAvailable = false;
      return false;
    }
    glState.pickWidth = width;
    glState.pickHeight = height;
  }
  return true;
}

function readPreDisplayPixel(gx, gy) {
  const { gl, canvas, pickFbo } = glState;
  if (!ensurePickTarget(canvas.width, canvas.height)) return null;
  gl.bindFramebuffer(gl.FRAMEBUFFER, pickFbo);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, glState.imageTex);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, glState.toneTex);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, glState.compareTex);
  applyUniforms(state.view, null, null, state.compareMode ? 1.0 : 0.0, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const out = new Float32Array(4);
  gl.readPixels(gx, gy, 1, 1, gl.RGBA, gl.FLOAT, out);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  if (!Number.isFinite(out[0]) || !Number.isFinite(out[1]) || !Number.isFinite(out[2])) return null;
  return [out[0], out[1], out[2]];
}

function refreshPixelReadout(clientPos = lastHoverClient) {
  const box = el("pixelReadout");
  const view = el("view");
  const { gl, canvas } = glState;
  if (!box || !view || !gl || !state.sample || !clientPos || stagePanDrag || stageDraggingSplit) {
    if (box) box.hidden = true;
    return;
  }
  const rect = view.getBoundingClientRect();
  if (
    rect.width <= 0 || rect.height <= 0 ||
    clientPos.x < rect.left || clientPos.x > rect.right ||
    clientPos.y < rect.top || clientPos.y > rect.bottom
  ) {
    box.hidden = true;
    return;
  }
  const nx = (clientPos.x - rect.left) / rect.width;
  const ny = (clientPos.y - rect.top) / rect.height;
  const ix = clamp(Math.floor(nx * canvas.width), 0, canvas.width - 1);
  const iy = clamp(Math.floor(ny * canvas.height), 0, canvas.height - 1);
  const gx = ix;
  const gy = canvas.height - 1 - iy;
  const isDebugView = state.view >= 3 && state.view <= 7;
  // read the pre-display float result first: it is already Rec.709 2.4 and does
  // not need an inverse transfer.  Fall back to the displayed RGBA8 only when
  // the float attachment/read-back is unavailable, and say so.
  let picked = readPreDisplayPixel(gx, gy);
  let precision = "float";
  let rc, gc, bc;
  if (picked) {
    [rc, gc, bc] = isDebugView
      ? [clamp(picked[0], 0, 1), clamp(picked[1], 0, 1), clamp(picked[2], 0, 1)]
      : [clamp(picked[0], 0, 1), clamp(picked[1], 0, 1), clamp(picked[2], 0, 1)];
  } else {
    precision = "8bit";
    const px = new Uint8Array(4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.readPixels(gx, gy, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    [rc, gc, bc] = isDebugView
      ? [px[0] / 255, px[1] / 255, px[2] / 255]
      : displayRgb8ToOutputCode(px[0], px[1], px[2], state.displayMode,
                               state.ispOutput || "srgb-g22");
  }
  const r8 = clamp(Math.round(rc * 255), 0, 255);
  const g8 = clamp(Math.round(gc * 255), 0, 255);
  const b8 = clamp(Math.round(bc * 255), 0, 255);
  const [L, a, b] = outputCodeToLab(rc, gc, bc, state.ispOutput || "srgb-g22");

  el("prSwatch").style.background = `rgb(${r8}, ${g8}, ${b8})`;
  if (isDualCompareView()) {
    const W = state.sample.width;
    const isLeft = ix < W;
    const side = isLeft ? "A" : "B";
    const origX = isLeft
      ? ix
      : (state.view === 10 ? clamp(2 * W - 1 - ix, 0, W - 1) : clamp(ix - W, 0, W - 1));
    el("prCoords").textContent = `${side} (${origX}, ${iy})`;
  } else {
    el("prCoords").textContent = `(${ix}, ${iy})`;
  }
  el("prRgb").textContent = `RGB ${r8}, ${g8}, ${b8}`;
  el("prLab").textContent =
    `Lab ${L.toFixed(1)}, ${a >= 0 ? "+" : ""}${a.toFixed(1)}, ${b >= 0 ? "+" : ""}${b.toFixed(1)}` +
    (precision === "8bit" ? " · 8-bit 回退" : "");
  box.hidden = false;
}

function initStageControls() {
  const stage = el("stage");
  const viewport = el("stageViewport");
  const view = el("view");
  const handle = el("splitHandle");

  handle.addEventListener("pointerdown", (ev) => {
    stageDraggingSplit = true;
    el("pixelReadout").hidden = true;
    ev.preventDefault();
    ev.stopPropagation();
  });

  window.addEventListener("pointermove", (ev) => {
    if (stageDraggingSplit) {
      const vr = view.getBoundingClientRect();
      if (state.view === 8 && vr.height > 0) {
        state.split = clamp(1 - (ev.clientY - vr.top) / vr.height, 0.02, 0.98);
        syncSplitHandlePosition();
        draw();
      } else if (vr.width > 0) {
        state.split = clamp((ev.clientX - vr.left) / vr.width, 0.02, 0.98);
        syncSplitHandlePosition();
        draw();
      }
      return;
    }
    if (stagePanDrag) {
      state.panX = stagePanDrag.origX + (ev.clientX - stagePanDrag.startX);
      state.panY = stagePanDrag.origY + (ev.clientY - stagePanDrag.startY);
      applyStageTransform();
    }
  });

  window.addEventListener("pointerup", () => {
    if (stageDraggingSplit) stageDraggingSplit = false;
    if (stagePanDrag) {
      stagePanDrag = null;
      stage.classList.remove("is-panning");
    }
  });
  window.addEventListener("pointercancel", () => {
    stageDraggingSplit = false;
    stagePanDrag = null;
    stage.classList.remove("is-panning");
  });

  viewport.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || state.zoomMode === "fit") return;
    stagePanDrag = {
      startX: ev.clientX,
      startY: ev.clientY,
      origX: state.panX,
      origY: state.panY,
    };
    stage.classList.add("is-panning");
    el("pixelReadout").hidden = true;
    ev.preventDefault();
  });

  viewport.addEventListener("dblclick", () => {
    if (state.zoomMode !== "fit") {
      state.panX = 0;
      state.panY = 0;
      applyStageTransform();
    }
  });

  view.addEventListener("pointermove", (ev) => {
    lastHoverClient = { x: ev.clientX, y: ev.clientY };
    refreshPixelReadout(lastHoverClient);
  });
  view.addEventListener("pointerleave", () => {
    lastHoverClient = null;
    el("pixelReadout").hidden = true;
  });

  document.querySelectorAll("#zoomSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = btn.dataset.zoom;
      if (state.zoomMode === next && next !== "fit") {
        state.panX = 0;
        state.panY = 0;
      } else if (next === "fit") {
        state.panX = 0;
        state.panY = 0;
      }
      state.zoomMode = next;
      document.querySelectorAll("#zoomSeg .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      applyStageTransform();
    });
  });

  el("resetSplitBtn").addEventListener("click", () => {
    state.split = 0.5;
    syncSplitHandlePosition();
    draw();
  });

  window.addEventListener("resize", () => {
    syncSplitHandlePosition();
    if (!state.scopesCollapsed) drawScopes();
  });

  applyStageTransform();
}

function setScopesCollapsed(collapsed) {
  state.scopesCollapsed = Boolean(collapsed);
  const scopes = el("scopes");
  const headerBtn = el("toggleScopesBtn");
  if (scopes) scopes.classList.toggle("is-collapsed", state.scopesCollapsed);
  if (headerBtn) {
    headerBtn.classList.toggle("active", !state.scopesCollapsed);
    headerBtn.setAttribute("aria-expanded", String(!state.scopesCollapsed));
    headerBtn.textContent = state.scopesCollapsed ? "示波器 ▸" : "示波器 ▾";
  }
  requestAnimationFrame(() => {
    syncSplitHandlePosition();
    if (!state.scopesCollapsed) drawScopes();
  });
}

function setAdvancedVisible(on) {
  state.advanced = Boolean(on);
  document.body.classList.toggle("advanced-on", state.advanced);
  const btn = el("toggleAdvancedBtn");
  if (btn) {
    btn.classList.toggle("active", state.advanced);
    btn.setAttribute("aria-expanded", String(state.advanced));
    btn.textContent = state.advanced ? "高级 ▴" : "高级 ▾";
  }
  try {
    localStorage.setItem("sigma.advanced", state.advanced ? "1" : "0");
  } catch (_) { /* private mode */ }
  // the stage gained/lost the right panel: re-measure the dependent canvases
  resizeScopeCanvases();
  syncSplitHandlePosition();
  draw();
}

function initAdvancedControls() {
  let saved = null;
  try { saved = localStorage.getItem("sigma.advanced"); } catch (_) { saved = null; }
  setAdvancedVisible(saved === "1");
  if (el("toggleAdvancedBtn")) {
    el("toggleAdvancedBtn").addEventListener("click", () => setAdvancedVisible(!state.advanced));
  }
}

function initScopesControls() {
  const scopes = el("scopes");
  const resizer = el("scopesResizer");
  if (scopes) scopes.style.height = `${state.scopesHeight}px`;

  if (el("toggleScopesBtn")) {
    el("toggleScopesBtn").addEventListener("click", () => setScopesCollapsed(!state.scopesCollapsed));
  }
  if (el("collapseScopesBtn")) {
    el("collapseScopesBtn").addEventListener("click", () => setScopesCollapsed(true));
  }

  document.querySelectorAll("#waveModeSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.waveMode = btn.dataset.wavemode;
      document.querySelectorAll("#waveModeSeg .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      drawScopes();
    });
  });

  document.querySelectorAll("#vecZoomSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.vecZoom = Number(btn.dataset.veczoom) || 1;
      document.querySelectorAll("#vecZoomSeg .seg-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      drawScopes();
    });
  });

  if (resizer && scopes) {
    let resizeDrag = null;
    resizer.addEventListener("pointerdown", (ev) => {
      if (state.scopesCollapsed) return;
      resizeDrag = { startY: ev.clientY, startH: scopes.getBoundingClientRect().height };
      resizer.classList.add("is-dragging");
      ev.preventDefault();
    });
    window.addEventListener("pointermove", (ev) => {
      if (!resizeDrag) return;
      const nextH = clamp(Math.round(resizeDrag.startH + (resizeDrag.startY - ev.clientY)), 160, 360);
      state.scopesHeight = nextH;
      scopes.style.height = `${nextH}px`;
      syncSplitHandlePosition();
      drawScopes();
    });
    const endResize = () => {
      if (!resizeDrag) return;
      resizeDrag = null;
      resizer.classList.remove("is-dragging");
      syncSplitHandlePosition();
      drawScopes();
    };
    window.addEventListener("pointerup", endResize);
    window.addEventListener("pointercancel", endResize);
  }
}

async function applyNativeContrast(level) {
  if (!state.hw) return;
  const seq = ++state.nativeContrastSeq;
  const srcTone = state.hw.tone;
  if (level === 0) {
    state.nativeContrastTone = null;
    state.nativeContrastSourceTone = srcTone;
    uploadTone();
    draw();
    scheduleScopes();
    el("nativeMeta").textContent = "机内对比度预览 0（中性，不写入 .JFT）";
    return;
  }
  try {
    const res = await api("/api/native/contrast", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tone: hwForUpload().tone, level: level + 5 }),
    });
    if (seq !== state.nativeContrastSeq || !state.nativeContrastOn || state.hw.tone !== srcTone) return;
    const info = await res.json();
    const bin = atob(info.tone);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    state.nativeContrastTone = new Uint16Array(bytes.buffer);
    state.nativeContrastSourceTone = srcTone;
    uploadTone();
    draw();
    scheduleScopes();
    el("nativeMeta").textContent = `机内对比度预览 ${level > 0 ? "+" : ""}${level}（fp L 原厂曲线，不写入 .JFT）`;
  } catch (err) {
    if (seq !== state.nativeContrastSeq) return;
    el("nativeMeta").textContent = `对比度预览失败：${err.message}`;
  }
}

// ------------------------------------------------------------------ boot
const ready = (async () => {
  const [vert, frag] = await Promise.all([
    fetch("shaders/fullscreen.vert").then((r) => r.text()),
    fetch("shaders/sigma_isp.frag").then((r) => r.text()),
  ]);
  glState.vertSource = vert;
  glState.fragSource = frag;
  initGL();
  state.hw = defaultHw();
  initUI();
  loadTestPattern("stress");
  syncAll();
  syncOutputConfigUI();
  setStatus("就绪");
  const health = await api("/api/health").then((r) => r.json()).catch(() => null);
  if (health) state.firmware = health.native_controls.available;
  await Promise.all([fetchStockModes(), fetchLooks()]);
  setInterval(drawScopes, 350);
  drawScopes();
})();

window.addEventListener("error", (ev) => state.errors.push(String(ev.message)));
window.addEventListener("unhandledrejection", (ev) => state.errors.push(String(ev.reason)));

// test hooks (M4): everything the Playwright suite needs, nothing it can fake
window.__sigma = {
  ready,
  errors: state.errors,
  async setImageFloatB64(b64, width, height) {
    await ready;
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    setSampleImage(width, height, new Float32Array(bytes.buffer));
  },
  async setHw(hw) {
    await ready;
    const next = JSON.parse(JSON.stringify({ ...state.hw, ...hw, tone: undefined }));
    if (typeof hw.tone === "string") {
      next.tone = hwFromServer({ ...hw, tone: hw.tone }).tone;
    } else {
      next.tone = new Uint16Array(hw.tone);
    }
    state.hw = next;
    state.ycSatShape = Math.hypot(...state.hw.ycmat.slice(3, 7)) > 2
      ? state.hw.ycmat.slice(3, 7)
      : NEUTRAL_YC.slice(3, 7);
    if (state.hw.m1.some((v, i) => v !== state.hw.m2[i])) el("linkMat").checked = false;
    syncAll();
  },
  setAmount(v) { state.amount = v; draw(); },
  setCalib(m) {
    if (!Array.isArray(m) || m.length !== 9) throw new Error("calibration matrix must be 9 numbers");
    state.calib = m.slice();
    if (state.compareMode) renderCompareTexture();
    draw();
    scheduleThumbnailRefresh(120);
  },
  getCalib() { return state.calib.slice(); },
  setExposure(ev) {
    state.exposureEv = Number(ev) || 0;
    syncPreControlsUI();
    if (state.compareMode) renderCompareTexture();
    draw();
    scheduleThumbnailRefresh(120);
  },
  setWbGain(g) {
    if (!Array.isArray(g) || g.length !== 3) throw new Error("wbGain must be 3 numbers");
    state.wbGain = g.map(Number);
    if (state.compareMode) renderCompareTexture();
    draw();
    scheduleThumbnailRefresh(120);
  },
  setView(v) { setViewMode(v); },
  getView() { return state.view; },
  setDisplayMode(mode) { return setDisplayMode(mode); },
  getDisplayMode() { return state.displayMode; },
  setIspOutput(enc) {
    if (!["srgb-g22", "rec709-gamma24"].includes(enc)) throw new Error("bad encoding");
    state.ispOutput = enc;
    if (el("ispOutput")) el("ispOutput").value = enc;
    syncOutputConfigUI();
    return state.ispOutput;
  },
  getIspOutput() { return state.ispOutput; },
  setSourceOutput(enc) {
    state.sourceOutput = enc;
    if (el("cubeSourceOutput")) el("cubeSourceOutput").value = enc;
    syncOutputConfigUI();
    return state.sourceOutput;
  },
  getFitStats() { return state.lastFitStats; },
  getTransformFingerprint() { return currentTransformFingerprint(); },
  getDisplayModeInfo() {
    return {
      requested: state.requestedDisplayMode,
      effective: state.effectiveDisplayMode,
      canvasColorSpace: state.canvasColorSpace,
      floatPick: Boolean(glState.floatPickAvailable),
      activeButton: (document.querySelector("#viewerCsSeg .seg-btn.active") || {}).dataset?.display || null,
    };
  },
  getEvaluation() { return state.lastEvaluation; },
  setSplit(v) { state.split = clamp(Number(v), 0.02, 0.98); syncSplitHandlePosition(); draw(); },
  swapAB() { swapAB(); },
  async loadStockMode(id) { await ready; return loadStockModeIntoEditor(id); },
  async setCompareMode(id, opts) { await ready; return setCompareBaseline(id, opts); },
  async setCompareDirectCube(opts) { await ready; return setCompareDirectCube(opts); },
  getCompareMode() {
    if (!state.compareMode) return null;
    return {
      id: state.compareMode.id,
      name: state.compareMode.name,
      isp_key: state.compareMode.isp_key,
      isStock: state.compareMode.isStock !== false,
      summary: state.compareMode.summary || null,
    };
  },
  async saveCurrentLook(name, opts) { await ready; return saveCurrentLook(name, opts); },
  async loadCustomLook(id) { await ready; return loadCustomLookIntoEditor(id); },
  getLooks() { return state.customLooks.slice(); },
  async renderOffscreen(width, height, view, amount) {
    await ready;
    const out = renderOffscreen(width, height, view === undefined ? 0 : view,
                                amount === undefined ? 1 : amount);
    let bin = "";
    const chunk = 0x8000;
    for (let i = 0; i < out.data.length; i += chunk) {
      bin += String.fromCharCode.apply(null, out.data.subarray(i, i + chunk));
    }
    return { width: out.width, height: out.height, b64: btoa(bin) };
  },
  hwSummary() {
    const hw = state.hw;
    if (!hw) return null;
    return { m2: hw.m2.slice(), m1: hw.m1.slice(), ycmat: hw.ycmat.slice(),
      ceq0: hw.ceq[0].slice(0, 3), ceq1: hw.ceq[1].slice(0, 3), ceq2: hw.ceq[2].slice(0, 3),
      ygam: hw.ygam.slice(0, 3), tone: [hw.tone[0], hw.tone[100], hw.tone[2047],
        hw.tone[2048], hw.tone[4095]],
      knee: hw.knee, shift: hw.shift, toneType: hw.tone.constructor.name, toneLen: hw.tone.length };
  },
  debug() {
    const { gl } = glState;
    return { error: gl.getError(), imageTex: !!glState.imageTex, toneTex: !!glState.toneTex,
      canvas: [glState.canvas.width, glState.canvas.height],
      sample: state.sample ? [state.sample.width, state.sample.height, state.sample.data.length] : null };
  },
  state() {
    return { hasSample: !!state.sample, width: state.sample?.width, height: state.sample?.height,
      amount: state.amount, view: state.view, displayMode: state.displayMode,
      knee: !!state.hw.knee, firmware: state.firmware };
  },
};
