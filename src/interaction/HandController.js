import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { mediaPipeAssetLoader } from './MediaPipeAssetLoader.js';

const FIREWORKS_GESTURES = [3, 2, 1];
const FIREWORKS_POSE_HOLD_MS = 140;
const FIREWORKS_STEP_WINDOW_MS = 2200;

const MODE_HOLD_STEADY_MS = 155;
const MODE_HOLD_MOTION_MS = 105;
const MODE_NEUTRAL_GRACE_MS = 115;
const MODE_DROPOUT_GRACE_MS = 170;
const MODE_SWITCH_COOLDOWN_MS = 320;
const MODE_REPEAT_COOLDOWN_MS = 900;
const MODE_TRANSITION_LOCK_MS = 240;
const MODE_CONFIRM_LABEL_MS = 750;
const OPENNESS_HISTORY_WINDOW_MS = 360;

// [mcp, pip, dip, tip] for index, middle, ring, pinky
const FINGER_CHAINS = [
  [5, 6, 7, 8],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
  [17, 18, 19, 20],
];
// 小拇指天然较短，按手指解剖比例分配伸展阈值，避免自然张掌时小拇指漏检而误入三指烟花
const FINGER_EXT_MARGINS = [0.17, 0.18, 0.17, 0.11];
const FINGER_MARGIN_SCALES = [0.36, 0.40, 0.36, 0.24];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

function hasValid3DLandmarks(worldLm) {
  if (!Array.isArray(worldLm) || worldLm.length < 21) return false;
  const w = worldLm[0];
  const m = worldLm[9];
  const i = worldLm[8];
  return (
    Number.isFinite(w?.x) && Number.isFinite(w?.y) && Number.isFinite(w?.z) &&
    Number.isFinite(m?.x) && Number.isFinite(m?.y) && Number.isFinite(m?.z) &&
    Number.isFinite(i?.x) && Number.isFinite(i?.y) && Number.isFinite(i?.z)
  );
}

/**
 * 综合 3D worldLandmarks（优先，免受纵横比与手掌倾角透视畸变影响）或纵横比矫正后的 2D 关键点，
 * 解析每根手指的伸展/蜷曲状态、连续张合度 openness (0..1) 与捏合比例。
 */
export function analyzeHandPose(lm, worldLm = null, aspect = 1) {
  const is3D = hasValid3DLandmarks(worldLm);
  const pts = is3D ? worldLm : lm;
  const sx = is3D ? 1 : (Number.isFinite(aspect) && aspect > 0 ? aspect : 1);

  const dist = (a, b) => {
    const dx = (a.x - b.x) * sx;
    const dy = a.y - b.y;
    const dz = is3D ? a.z - b.z : 0;
    return Math.hypot(dx, dy, dz);
  };

  const wrist = pts[0];
  const palmLen = dist(pts[9], wrist);
  const palmWidth = dist(pts[5], pts[17]);
  const palmMin = is3D ? 0.02 : 0.03;
  const palmSize = Math.max(palmMin, palmLen, palmWidth * (is3D ? 1.08 : 1.15));

  let sumTipDist = 0;
  let sumMarginNorm = 0;
  let sumStraightNorm = 0;
  let fullChainCount = 0;
  let extendedFingers = 0;
  let extendedCount = 0;
  let curledCount = 0;
  let indexCurled = false;
  let indexExtMargin = 0;
  let pinkyCurled = false;

  for (let f = 0; f < FINGER_CHAINS.length; f++) {
    const [mcpIdx, pipIdx, dipIdx, tipIdx] = FINGER_CHAINS[f];
    const mcp = pts[mcpIdx];
    const pip = pts[pipIdx];
    const dip = pts[dipIdx];
    const tip = pts[tipIdx];

    const tipDist = dist(tip, wrist);
    const pipDist = dist(pip, wrist);
    const extMargin = (tipDist - pipDist) / palmSize;
    sumTipDist += tipDist;
    sumMarginNorm += clamp((extMargin + 0.06) / (FINGER_MARGIN_SCALES[f] + 0.06), 0, 1);

    let extended = false;
    let curled = false;

    if (is3D) {
      const seg1 = dist(mcp, pip);
      const seg2 = dist(pip, dip);
      const seg3 = dist(dip, tip);
      const boneSum = seg1 + seg2 + seg3;
      if (boneSum > palmSize * 0.22 && seg1 > 1e-4 && seg2 > 1e-4 && seg3 > 1e-4) {
        const straightness = clamp(dist(mcp, tip) / boneSum, 0, 1);
        const vx1 = pip.x - mcp.x;
        const vy1 = pip.y - mcp.y;
        const vz1 = pip.z - mcp.z;
        const vx2 = tip.x - pip.x;
        const vy2 = tip.y - pip.y;
        const vz2 = tip.z - pip.z;
        const len2 = Math.hypot(vx2, vy2, vz2);
        const cosOverall = len2 > 1e-4 ? (vx1 * vx2 + vy1 * vy2 + vz1 * vz2) / (seg1 * len2) : 0;

        sumStraightNorm += clamp((straightness - 0.48) / (0.88 - 0.48), 0, 1);
        fullChainCount++;

        extended =
          (extMargin > FINGER_EXT_MARGINS[f] && straightness > 0.70) ||
          (straightness > 0.83 && tipDist > pipDist * 1.04);
        curled =
          !extended &&
          (straightness < 0.65 || tipDist <= pipDist * 1.05 || cosOverall < 0.14);
      } else {
        extended = extMargin > FINGER_EXT_MARGINS[f];
        curled = extMargin <= 0.06;
      }
    } else {
      extended = extMargin > FINGER_EXT_MARGINS[f];
      curled = extMargin <= 0.06;
    }

    if (extended) {
      extendedFingers |= 1 << f;
      extendedCount++;
    }
    if (curled) {
      curledCount++;
    }
    if (f === 0) {
      indexCurled = curled;
      indexExtMargin = extMargin;
    } else if (f === 3) {
      pinkyCurled = curled;
    }
  }

  const openScore = sumTipDist / (4 * palmSize);
  const scoreNorm = clamp((openScore - 1.12) / (1.72 - 1.12), 0, 1);
  const marginNorm = sumMarginNorm / 4;
  const openness =
    fullChainCount === 4
      ? 0.45 * (sumStraightNorm / 4) + 0.35 * marginNorm + 0.20 * scoreNorm
      : 0.55 * marginNorm + 0.45 * scoreNorm;

  const pinchRatio = dist(pts[4], pts[8]) / palmSize;

  // 自然握拳（包括大拇指贴在食指上）不应被误判为捏合；
  // 真正捏合时食指会向外探出迎合大拇指，不会像握拳那样四指整体蜷入掌心。
  const isFist =
    (curledCount === 4 && openness <= 0.44) ||
    (curledCount >= 3 && indexCurled && extendedCount === 0 && openness <= 0.40);
  const indexReachingForPinch = !indexCurled && (curledCount < 3 || indexExtMargin > 0.10);
  const canPinch = !isFist && indexReachingForPinch;

  // 仅当小拇指明确收起时才视作“三指烟花起手”，防止张掌时小拇指稍弯就误触烟花倒计时
  let fingerCount = 0;
  if (extendedFingers === 7 && pinkyCurled) fingerCount = 3;
  else if (extendedFingers === 3 && curledCount >= 2) fingerCount = 2;
  else if (extendedFingers === 1 && curledCount >= 3) fingerCount = 1;

  return {
    is3D,
    palmSize,
    openScore,
    openness,
    pinchRatio,
    extendedFingers,
    extendedCount,
    curledCount,
    indexCurled,
    indexExtMargin,
    pinkyCurled,
    isFist,
    canPinch,
    fingerCount,
  };
}

export class HandController {
  constructor(options = {}) {
    this.video = options.video;
    this.previewCanvas = options.previewCanvas;
    this.previewCtx = this.previewCanvas?.getContext('2d') || null;
    this.onStateChange = options.onStateChange || (() => {});
    this.onGestureLabel = options.onGestureLabel || (() => {});
    this.onModeCommand = options.onModeCommand || (() => {});
    this.onFireworksGesture = options.onFireworksGesture || (() => {});
    this.onPinchSpark = options.onPinchSpark || (() => {});
    this.onPinchGrab = options.onPinchGrab || (() => {});
    this.onPinchRelease = options.onPinchRelease || (() => {});
    this.hasPhotos = options.hasPhotos || (() => false);
    this.getMode = options.getMode || null;
    this.onFrame = options.onFrame || (() => {});

    this.handLandmarker = null;
    this.stream = null;
    this.enabled = false;
    this.loading = false;
    this.preloadScheduled = false;
    this.resolvedWasmFiles = null;
    this.rafId = 0;
    this.lastVideoTime = -1;
    this.lastDetectTs = 0;
    this.lastFrameTs = 0;

    // 防抖与手势状态
    this.pendingMode = null;
    this.pendingSince = 0;
    this.pendingHoldMs = MODE_HOLD_STEADY_MS;
    this.pendingNeutralSince = 0;
    this.lastModeCommand = null;
    this.lastModeCommandTs = -Infinity;
    this.transitionLockUntil = 0;
    this.confirmFeedback = null;
    this.smoothedOpenness = null;
    this.opennessHistory = [];
    this.lastSeenTs = -Infinity;
    this.fireworksGesture = null;
    this.lastPinchBurstTs = 0;
    this.isPinching = false;
    this.pinchReleaseSince = 0;
    this.smoothedPalmSpan = null;
    this.hadSkeleton = false;
    this.lastLabelText = '';
    this.lastLabelDetected = null;
    this.lastLabelMetaKey = '';
    this.visualFeedback = { intent: 'idle', progress: 0 };

    this.previewVisible = true;
    this.handState = {
      detected: false,
      x: 0,
      y: 0,
      pointerX: 0.5,
      pointerY: 0.5,
      ndcX: 0,
      ndcY: 0,
      pinching: false,
      aimFrozen: false,
      modeTransitioning: false,
      isFist: false,
      zoomFactor: null,
    };

    this.mobile =
      window.matchMedia('(pointer: coarse)').matches ||
      Math.min(window.innerWidth, window.innerHeight) < 650;
    this.adaptiveInterval = this.mobile ? 55 : 33;
  }

  setPreviewVisible(visible) {
    this.previewVisible = Boolean(visible);
    if (!this.previewVisible && this.hadSkeleton && this.previewCanvas && this.previewCtx) {
      this.previewCtx.clearRect(0, 0, this.previewCanvas.width, this.previewCanvas.height);
      this.hadSkeleton = false;
    }
  }

  async toggle() {
    if (this.loading) return this.enabled;
    if (this.enabled) {
      this.stop();
      return false;
    }
    await this.start();
    return this.enabled;
  }

  async _openCameraStream() {
    const primaryVideo = {
      width: this.mobile ? { ideal: 240, max: 480 } : { ideal: 320, max: 640 },
      height: this.mobile ? { ideal: 180, max: 360 } : { ideal: 240, max: 480 },
      frameRate: this.mobile ? { ideal: 18, max: 24 } : { ideal: 24, max: 30 },
      facingMode: 'user',
    };
    try {
      return await navigator.mediaDevices.getUserMedia({ video: primaryVideo, audio: false });
    } catch (err) {
      if (err?.name === 'OverconstrainedError' || err?.name === 'ConstraintNotSatisfiedError') {
        return navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user' },
          audio: false,
        });
      }
      throw err;
    }
  }

  async start() {
    if (this.enabled || this.loading) return;
    this.loading = true;
    this.onStateChange({ active: false, loading: true, message: '请求摄像头权限…' });

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('当前浏览器或非 HTTPS/Localhost 环境不支持摄像头调用');
      }

      this.stream = await this._openCameraStream();

      this.video.srcObject = this.stream;
      await this.video.play();

      if (!this.handLandmarker) {
        this.onStateChange({ active: false, loading: true, progress: 2, message: '加载模型 0%…' });
        this.handLandmarker = await this._createLandmarker((pct) => {
          this.onStateChange({
            active: false,
            loading: true,
            progress: pct,
            message: pct >= 100 ? '初始化手势引擎…' : `加载模型 ${pct}%…`,
          });
        });
      }

      this.enabled = true;
      this.loading = false;
      this.lastVideoTime = -1;
      this.lastFrameTs = performance.now();
      this.onStateChange({ active: true, loading: false, progress: null, message: '摄像头已开启' });
      this._emitLabel('等待手势…', false);
      this._loop();
    } catch (err) {
      this.stop();
      this.loading = false;
      const msg = this._friendlyError(err);
      this.onStateChange({ active: false, loading: false, progress: null, error: msg });
    }
  }

  async _resolveWasmFilenames() {
    if (this.resolvedWasmFiles) return this.resolvedWasmFiles;
    try {
      const fileset = await FilesetResolver.forVisionTasks('');
      const loaderFile = (fileset?.wasmLoaderPath || '').replace(/^\/+/, '') || 'vision_wasm_internal.js';
      const wasmFile = (fileset?.wasmBinaryPath || '').replace(/^\/+/, '') || 'vision_wasm_internal.wasm';
      this.resolvedWasmFiles = { loaderFile, wasmFile };
    } catch {
      this.resolvedWasmFiles = {
        loaderFile: 'vision_wasm_internal.js',
        wasmFile: 'vision_wasm_internal.wasm',
      };
    }
    return this.resolvedWasmFiles;
  }

  schedulePreload() {
    if (this.preloadScheduled || this.handLandmarker || navigator.connection?.saveData) return;
    this.preloadScheduled = true;

    const run = async () => {
      if (this.handLandmarker) return;
      try {
        const { loaderFile, wasmFile } = await this._resolveWasmFilenames();
        await mediaPipeAssetLoader.loadBundle({ loaderFile, wasmFile });
      } catch {
        // 静默预加载失败时不干扰主画面与用户交互
      }
    };

    if (typeof requestIdleCallback === 'function') {
      requestIdleCallback(() => {
        run();
      }, { timeout: 2500 });
    } else {
      setTimeout(run, 1200);
    }
  }

  async _createLandmarker(onProgress) {
    const { loaderFile, wasmFile } = await this._resolveWasmFilenames();
    const { loaderBytes, wasmBytes, modelBytes } = await mediaPipeAssetLoader.loadBundle({
      loaderFile,
      wasmFile,
      onProgress,
    });

    const loaderUrl = URL.createObjectURL(new Blob([loaderBytes], { type: 'text/javascript' }));
    const wasmUrl = URL.createObjectURL(new Blob([wasmBytes], { type: 'application/wasm' }));
    const vision = {
      wasmLoaderPath: loaderUrl,
      wasmBinaryPath: wasmUrl,
    };

    const makeOpts = (delegate) => ({
      baseOptions: {
        modelAssetBuffer: modelBytes.slice(),
        delegate,
      },
      runningMode: 'VIDEO',
      numHands: 1,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.42,
      minTrackingConfidence: 0.42,
    });

    try {
      try {
        return await HandLandmarker.createFromOptions(vision, makeOpts('GPU'));
      } catch {
        return await HandLandmarker.createFromOptions(vision, makeOpts('CPU'));
      }
    } finally {
      URL.revokeObjectURL(loaderUrl);
      URL.revokeObjectURL(wasmUrl);
    }
  }

  _friendlyError(err) {
    const name = err?.name || '';
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      return '未获得摄像头权限，请在浏览器地址栏允许访问后重试。';
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return '未检测到可用摄像头设备，仍可直接使用鼠标/触控交互。';
    }
    if (name === 'NotReadableError') {
      return '摄像头正被其他程序占用，请关闭占用后重试。';
    }
    if (name === 'AbortError' || /timeout/i.test(err?.message || '')) {
      return '手势模型下载超时，当前网络较慢，请稍后重试。';
    }
    if (name === 'TypeError' || /failed to fetch|networkerror/i.test(err?.message || '')) {
      return '手势模型下载失败，请检查网络连接后重试。';
    }
    return err?.message || '无法启动手势识别，请检查网络或浏览器权限。';
  }

  _emitLabel(text, detected, meta = { intent: 'idle', progress: 0 }) {
    const progress = clamp(meta?.progress || 0, 0, 1);
    const intent = meta?.intent || 'idle';
    const metaKey = `${intent}:${Math.round(progress * 20)}`;
    if (text === this.lastLabelText && detected === this.lastLabelDetected && metaKey === this.lastLabelMetaKey) {
      return;
    }
    this.lastLabelText = text;
    this.lastLabelDetected = detected;
    this.lastLabelMetaKey = metaKey;
    this.onGestureLabel(text, detected, { intent, progress });
  }

  _loop() {
    if (!this.enabled) return;
    this.rafId = requestAnimationFrame(() => this._loop());

    const now = performance.now();
    const wasDetected = this.handState.detected;
    const dt = this.lastFrameTs ? Math.min((now - this.lastFrameTs) / 1000, 0.08) : 0.016;
    this.lastFrameTs = now;

    if (
      this.video.readyState >= 2 &&
      this.handLandmarker &&
      this.video.currentTime !== this.lastVideoTime &&
      now - this.lastDetectTs >= this.adaptiveInterval
    ) {
      this.lastDetectTs = now;
      this.lastVideoTime = this.video.currentTime;
      try {
        const t0 = performance.now();
        const res = this.handLandmarker.detectForVideo(this.video, now);
        const inferMs = performance.now() - t0;
        const baseInterval = this.mobile ? 55 : 33;
        this.adaptiveInterval = Math.min(150, Math.max(baseInterval, inferMs * 2.0));

        const landmarks = res?.landmarks?.[0] || null;
        const worldLandmarks = res?.worldLandmarks?.[0] || null;
        this._processLandmarks(landmarks, now, worldLandmarks);
        if (this.previewVisible) {
          this._drawSkeleton(landmarks);
        }
      } catch (e) {
        console.warn('Hand detection error:', e);
      }
    }

    if (this.handState.detected || wasDetected) {
      this.onFrame(this.handState, dt);
    }
  }

  _recordOpenness(openness, now) {
    this.opennessHistory.push({ t: now, v: openness });
    const cutoff = now - OPENNESS_HISTORY_WINDOW_MS;
    while (this.opennessHistory.length > 1 && this.opennessHistory[0].t < cutoff) {
      this.opennessHistory.shift();
    }
  }

  _hasDynamicMotion(targetMode, currentOpenness) {
    if (this.opennessHistory.length < 2) return false;
    let minV = currentOpenness;
    let maxV = currentOpenness;
    for (const sample of this.opennessHistory) {
      if (sample.v < minV) minV = sample.v;
      if (sample.v > maxV) maxV = sample.v;
    }
    if (targetMode === 'SCATTER') return currentOpenness - minV >= 0.22;
    if (targetMode === 'TREE') return maxV - currentOpenness >= 0.22;
    return false;
  }

  _clearPendingMode() {
    this.pendingMode = null;
    this.pendingSince = 0;
    this.pendingNeutralSince = 0;
  }

  _processLandmarks(lm, now, worldLm = null) {
    if (!lm) {
      this.handState.detected = false;
      this.handState.pinching = false;
      this.handState.aimFrozen = false;
      this.handState.modeTransitioning = false;
      this.handState.isFist = false;
      this.handState.zoomFactor = null;
      this.smoothedPalmSpan = null;
      this.fireworksGesture = null;
      this.isPinching = false;
      this.pinchReleaseSince = 0;
      this.visualFeedback = { intent: 'idle', progress: 0 };

      // 超过短时丢检宽限期后彻底清理张合平滑与充能状态，避免单帧暗光握拳丢检打断切换
      if (now - this.lastSeenTs > MODE_DROPOUT_GRACE_MS) {
        this._clearPendingMode();
        this.smoothedOpenness = null;
        this.opennessHistory.length = 0;
      }
      this._emitLabel('未检测到手掌', false, this.visualFeedback);
      return;
    }

    const hadDropout = now - this.lastSeenTs > MODE_DROPOUT_GRACE_MS;
    if (hadDropout) {
      this._clearPendingMode();
      this.smoothedOpenness = null;
      this.opennessHistory.length = 0;
    }
    this.lastSeenTs = now;

    // 视频为镜像预览，lm[9].x 翻转后更符合直觉：手向右移 -> x 为正
    const rawX = (0.5 - lm[9].x) * 2;
    const rawY = (lm[9].y - 0.5) * 2;
    const wasDetected = this.handState.detected;
    if (!wasDetected) {
      this.handState.x = rawX;
      this.handState.y = rawY;
    } else {
      this.handState.x += (rawX - this.handState.x) * 0.82;
      this.handState.y += (rawY - this.handState.y) * 0.82;
    }
    this.handState.detected = true;

    const hasVideoAspect = Boolean(this.video?.videoWidth && this.video?.videoHeight);
    const videoAspect = hasVideoAspect ? this.video.videoWidth / this.video.videoHeight : 4 / 3;
    const poseAspect = hasVideoAspect ? videoAspect : 1;
    const metrics = analyzeHandPose(lm, worldLm, poseAspect);
    const { openScore, openness, pinchRatio, extendedCount, curledCount, pinkyCurled, isFist, canPinch, fingerCount } = metrics;

    if (this.smoothedOpenness === null) {
      this.smoothedOpenness = openness;
    } else {
      this.smoothedOpenness += (openness - this.smoothedOpenness) * 0.62;
    }
    this._recordOpenness(openness, now);

    // 滞回张合判定：进入结合平滑值防单帧毛刺并覆盖自然手势，维持阶段进一步放宽抖动容忍度
    const isOpenCandidate =
      this.pendingMode === 'SCATTER'
        ? curledCount === 0 && this.smoothedOpenness >= 0.50
        : this.smoothedOpenness >= 0.50 &&
          ((extendedCount >= 4 && openness >= 0.60) ||
            (extendedCount === 3 && !pinkyCurled && curledCount === 0 && openness >= 0.66) ||
            (openScore > 1.72 && curledCount === 0));

    const isFistCandidate =
      this.pendingMode === 'TREE'
        ? extendedCount === 0 && this.smoothedOpenness <= 0.48
        : this.smoothedOpenness <= 0.52 &&
          (isFist || (extendedCount === 0 && curledCount >= 3 && openness <= 0.38));

    // 明确的张掌或握拳立即解除误触的烟花倒计时，不再让用户白等 2.2 秒
    if ((isOpenCandidate || isFistCandidate) && this.fireworksGesture?.step) {
      this.fireworksGesture.step = 0;
    }

    const fireworksCount =
      canPinch && pinchRatio >= 0.36 && !this.isPinching && !isOpenCandidate && !isFistCandidate
        ? fingerCount
        : 0;
    const fireworksLabel = this._trackFireworksGesture(fireworksCount, now);

    // 手指接近闭合时提前锁住准星，避免捏合动作本身带偏位置。
    const midX = (lm[4].x + lm[8].x) * 0.5;
    const midY = (lm[4].y + lm[8].y) * 0.5;
    const rawPx = clamp((1 - midX - 0.10) / 0.80, 0, 1);
    const rawPy = clamp((midY - 0.10) / 0.80, 0, 1);
    if (!wasDetected || pinchRatio >= 0.44 || !canPinch) {
      this.handState.pointerX = rawPx;
      this.handState.pointerY = rawPy;
    }
    this.handState.ndcX = this.handState.pointerX * 2 - 1;
    this.handState.ndcY = 1 - this.handState.pointerY * 2;

    // 计算不受握拳/张掌/捏合影响的手掌刚性骨架尺寸，估算手距离摄像头的远近
    const wrist = lm[0];
    const palmLen = Math.hypot((lm[9].x - wrist.x) * videoAspect, lm[9].y - wrist.y);
    const palmWidth = Math.hypot((lm[5].x - lm[17].x) * videoAspect, lm[5].y - lm[17].y);
    const rawSpan = Math.max(palmLen, palmWidth * 1.15);

    if (this.smoothedPalmSpan === null) {
      this.smoothedPalmSpan = rawSpan;
    } else if (Math.abs(rawSpan - this.smoothedPalmSpan) > 0.008) {
      this.smoothedPalmSpan += (rawSpan - this.smoothedPalmSpan) * 0.22;
    }
    this.handState.zoomFactor = clamp((this.smoothedPalmSpan - 0.12) / (0.40 - 0.12), 0, 1);

    const currentMode = this.getMode ? this.getMode() : null;
    let label = this._idleLabelForMode(currentMode);
    let feedback = { intent: 'idle', progress: 0 };

    // 若已进入明确握拳，立即跳出误锁的捏合态，确保收起手势随时可用
    if (isFistCandidate && this.isPinching) {
      this.isPinching = false;
      this.pinchReleaseSince = 0;
      this.onPinchRelease();
    }

    if (canPinch && pinchRatio < 0.36) {
      this.pinchReleaseSince = 0;
      const started = !this.isPinching;
      this.isPinching = true;
      const ndcX = this.handState.ndcX;
      const ndcY = this.handState.ndcY;
      if (this.hasPhotos()) {
        label = '捏合 · 聚焦照片';
        if (started) this.onPinchGrab(ndcX, ndcY);
      } else {
        label = '捏合 · 撒落星光';
        if (now - this.lastPinchBurstTs > 650) {
          this.lastPinchBurstTs = now;
          this.onPinchSpark(ndcX, ndcY);
        }
      }
      this._clearPendingMode();
      feedback = { intent: 'pinch', progress: 1 };
    } else {
      if (this.isPinching) {
        if (pinchRatio > 0.56 || isOpenCandidate) {
          if (!this.pinchReleaseSince) this.pinchReleaseSince = now;
          else if (now - this.pinchReleaseSince >= (isOpenCandidate ? 90 : 180)) {
            this.isPinching = false;
            this.pinchReleaseSince = 0;
            this.onPinchRelease();
          }
        } else {
          this.pinchReleaseSince = 0;
        }
      }

      if (this.isPinching) {
        this._clearPendingMode();
        label = this.hasPhotos() ? '捏合 · 聚焦照片' : '捏合 · 撒落星光';
        feedback = { intent: 'pinch', progress: 1 };
      } else if (fireworksLabel || fireworksCount === 3) {
        label = fireworksLabel || '稳住三指 · 准备烟花';
        this._clearPendingMode();
      } else if (isOpenCandidate) {
        const result = this._handleModeIntent('SCATTER', currentMode, openness, now);
        label = result.label;
        feedback = result.feedback;
      } else if (isFistCandidate) {
        const result = this._handleModeIntent('TREE', currentMode, openness, now);
        label = result.label;
        feedback = result.feedback;
      } else {
        // 中性区短时防抖宽限：避免张开/收起过程中的单帧临界抖动把充能清零
        if (this.pendingMode) {
          if (!this.pendingNeutralSince) this.pendingNeutralSince = now;
          if (now - this.pendingNeutralSince >= MODE_NEUTRAL_GRACE_MS) {
            this._clearPendingMode();
          } else {
            const progress = clamp((now - this.pendingSince) / this.pendingHoldMs, 0, 0.99);
            const isExpand = this.pendingMode === 'SCATTER';
            label = isExpand ? '张掌 · 展开星云…' : '握拳 · 收起成树…';
            feedback = { intent: isExpand ? 'expand' : 'collapse', progress };
          }
        }
      }
    }

    if (this.confirmFeedback && now <= this.confirmFeedback.until && feedback.intent === 'idle') {
      label = this.confirmFeedback.label;
      feedback = { intent: this.confirmFeedback.intent, progress: 1 };
    } else if (this.confirmFeedback && now > this.confirmFeedback.until) {
      this.confirmFeedback = null;
    }

    this.visualFeedback = feedback;
    this.handState.pinching = this.isPinching;
    this.handState.aimFrozen = (canPinch && pinchRatio < 0.44) || this.isPinching;
    this.handState.isFist = isFistCandidate;
    this.handState.modeTransitioning =
      Boolean(this.pendingMode) || now < this.transitionLockUntil;
    this._emitLabel(label, true, feedback);
  }

  _idleLabelForMode(currentMode) {
    if (currentMode === 'SCATTER') return '移手旋转 · 握拳收起';
    if (currentMode === 'TREE') return '移手旋转 · 张掌展开';
    return '移手旋转 · 远近缩放';
  }

  _handleModeIntent(targetMode, currentMode, currentOpenness, now) {
    const isExpand = targetMode === 'SCATTER';
    const intent = isExpand ? 'expand' : 'collapse';

    // 如果已经处于目标形态（或聚焦态下张掌保持聚焦），不再重复充能，直接流畅旋转/缩放
    if (currentMode === targetMode || (isExpand && currentMode === 'FOCUS')) {
      this._clearPendingMode();
      if (this.confirmFeedback && now <= this.confirmFeedback.until) {
        return {
          label: this.confirmFeedback.label,
          feedback: { intent: this.confirmFeedback.intent, progress: 1 },
        };
      }
      return {
        label: this._idleLabelForMode(currentMode),
        feedback: { intent: 'idle', progress: 0 },
      };
    }

    // 切换后短暂冷却，防止放松手指时误触发反向回弹
    const cooldown =
      this.lastModeCommand === targetMode ? MODE_REPEAT_COOLDOWN_MS : MODE_SWITCH_COOLDOWN_MS;
    if (now - this.lastModeCommandTs < cooldown) {
      this._clearPendingMode();
      if (this.confirmFeedback && now <= this.confirmFeedback.until) {
        return {
          label: this.confirmFeedback.label,
          feedback: { intent: this.confirmFeedback.intent, progress: 1 },
        };
      }
      return {
        label: isExpand ? '张掌 · 星云散开' : '握拳 · 聚合成树',
        feedback: { intent, progress: 0 },
      };
    }

    this.pendingNeutralSince = 0;
    if (this.pendingMode !== targetMode) {
      this.pendingMode = targetMode;
      this.pendingSince = now;
      this.pendingHoldMs = this._hasDynamicMotion(targetMode, currentOpenness)
        ? MODE_HOLD_MOTION_MS
        : MODE_HOLD_STEADY_MS;
    } else if (
      this.pendingHoldMs > MODE_HOLD_MOTION_MS &&
      this._hasDynamicMotion(targetMode, currentOpenness)
    ) {
      this.pendingHoldMs = MODE_HOLD_MOTION_MS;
    }

    const elapsed = now - this.pendingSince;
    if (elapsed >= this.pendingHoldMs) {
      this.onModeCommand(targetMode);
      this.lastModeCommand = targetMode;
      this.lastModeCommandTs = now;
      this.transitionLockUntil = now + MODE_TRANSITION_LOCK_MS;
      this._clearPendingMode();
      const confirmedLabel = isExpand ? '✨ 已展开星云' : '🎄 已聚合成树';
      this.confirmFeedback = {
        label: confirmedLabel,
        intent: `${intent}-confirmed`,
        until: now + MODE_CONFIRM_LABEL_MS,
      };
      return {
        label: confirmedLabel,
        feedback: { intent: `${intent}-confirmed`, progress: 1 },
      };
    }

    const progress = clamp(elapsed / this.pendingHoldMs, 0.12, 0.99);
    return {
      label: isExpand ? '张掌 · 展开星云…' : '握拳 · 收起成树…',
      feedback: { intent, progress },
    };
  }

  _trackFireworksGesture(count, now) {
    const gesture = this.fireworksGesture ??= { candidate: 0, since: 0, pose: 0, step: 0, deadline: 0 };
    if (now > gesture.deadline) gesture.step = 0;
    if (count !== gesture.candidate) {
      gesture.candidate = count;
      gesture.since = now;
    } else if (count !== gesture.pose && now - gesture.since >= FIREWORKS_POSE_HOLD_MS) {
      gesture.pose = count;
      if (count === FIREWORKS_GESTURES[gesture.step]) gesture.step++;
      else gesture.step = count === FIREWORKS_GESTURES[0] ? 1 : 0;
      gesture.deadline = now + FIREWORKS_STEP_WINDOW_MS;
      if (gesture.step === FIREWORKS_GESTURES.length) {
        gesture.step = 0;
        this.onFireworksGesture();
        return '3 · 2 · 1 · 烟花秀';
      }
    }
    return gesture.step ? `烟花手势 · 请比 ${FIREWORKS_GESTURES[gesture.step]}` : '';
  }

  _drawSkeleton(lm) {
    const c = this.previewCanvas;
    const ctx = this.previewCtx;
    if (!c || !ctx) return;

    if (!lm) {
      if (this.hadSkeleton) {
        ctx.clearRect(0, 0, c.width, c.height);
        this.hadSkeleton = false;
      }
      return;
    }

    ctx.clearRect(0, 0, c.width, c.height);
    const { intent, progress } = this.visualFeedback;
    const isExpand = intent === 'expand' || intent === 'expand-confirmed';
    const isCollapse = intent === 'collapse' || intent === 'collapse-confirmed';
    const isPinch = intent === 'pinch';

    // 镜像映射手部关键点骨架（视频已通过 CSS scaleX(-1) 零拷贝展示）
    ctx.strokeStyle = isExpand
      ? 'rgba(148, 228, 255, 0.95)'
      : isCollapse
        ? 'rgba(130, 244, 184, 0.95)'
        : isPinch
          ? 'rgba(255, 166, 226, 0.92)'
          : 'rgba(249, 221, 160, 0.88)';
    ctx.lineWidth = isExpand || isCollapse ? 2.0 : 1.6;
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      const ax = (1 - lm[a].x) * c.width;
      const ay = lm[a].y * c.height;
      const bx = (1 - lm[b].x) * c.width;
      const by = lm[b].y * c.height;
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
    }
    ctx.stroke();

    // 张掌展开 / 握拳收起充能时，在掌心绘制直观进度环
    if ((isExpand || isCollapse) && progress > 0.05) {
      const cx = (1 - lm[9].x) * c.width;
      const cy = lm[9].y * c.height;
      const radius = 15;
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = isExpand ? '#8ce4ff' : '#7ef4b4';
      ctx.lineWidth = 2.8;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.arc(cx, cy, radius, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * progress);
      ctx.stroke();
      ctx.restore();
    }

    for (let i = 0; i < lm.length; i++) {
      const x = (1 - lm[i].x) * c.width;
      const y = lm[i].y * c.height;
      ctx.fillStyle = i === 4 || i === 8 ? '#ff9ee2' : '#fff6dc';
      ctx.beginPath();
      ctx.arc(x, y, i === 4 || i === 8 ? 3 : 2, 0, Math.PI * 2);
      ctx.fill();
    }
    this.hadSkeleton = true;
  }

  stop() {
    this.enabled = false;
    this.fireworksGesture = null;
    this._clearPendingMode();
    this.lastModeCommand = null;
    this.lastModeCommandTs = -Infinity;
    this.transitionLockUntil = 0;
    this.confirmFeedback = null;
    this.smoothedOpenness = null;
    this.opennessHistory.length = 0;
    this.lastSeenTs = -Infinity;
    this.visualFeedback = { intent: 'idle', progress: 0 };
    cancelAnimationFrame(this.rafId);
    this.handState.detected = false;
    this.handState.pinching = false;
    this.handState.aimFrozen = false;
    this.handState.modeTransitioning = false;
    this.handState.isFist = false;
    this.handState.zoomFactor = null;
    this.smoothedPalmSpan = null;
    this.isPinching = false;
    this.pinchReleaseSince = 0;
    this.hadSkeleton = false;
    this.lastLabelText = '';
    this.lastLabelDetected = null;
    this.lastLabelMetaKey = '';
    this.adaptiveInterval = this.mobile ? 55 : 33;

    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
    }
    if (this.previewCanvas && this.previewCtx) {
      this.previewCtx.clearRect(0, 0, this.previewCanvas.width, this.previewCanvas.height);
    }
    this.onFrame(this.handState, 0);
    this.onStateChange({ active: false, loading: false, message: '摄像头已关闭' });
  }

  dispose() {
    this.stop();
    this.handLandmarker?.close?.();
    this.handLandmarker = null;
  }
}
