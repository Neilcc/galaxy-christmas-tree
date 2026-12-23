import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { HandController, analyzeHandPose } from '../src/interaction/HandController.js';
import { Experience } from '../src/scene/Experience.js';

globalThis.window ??= { matchMedia: () => ({ matches: false }), innerWidth: 1280, innerHeight: 720 };

/**
 * 构造符合人体手掌比例的 21 点 3D worldLandmarks（米）与对应投影的 2D landmarks，
 * 支持自由设定四指弯曲度、大拇指贴拳/捏合位置、3D 前倾透视角度、平面旋转与画面纵横比。
 */
function buildRealisticHand({
  curls = [0, 0, 0, 0], // 0 = 完全伸直, 0.2 = 自然放松张掌, 0.75 = 放松握拳, 1.0 = 紧握拳
  thumbOverIndex = false,
  thumbPinch = false,
  tiltX = 0, // 绕 X 轴向摄像头倾斜（弧度），产生强烈 2D 透视缩短
  rollZ = 0, // 绕 Z 轴平面旋转（弧度），如横掌
  aspect = 16 / 9,
  centerX = 0.5,
  centerY = 0.58,
  scale2D = 1.6,
} = {}) {
  const pts = Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  // 腕部在原点，+y 向上（对应 2D 中 y 减小），+z 朝向摄像头（掌心朝前）
  pts[0] = { x: 0, y: 0, z: 0 };

  const mcps = [
    { x: -0.032, y: 0.086, z: 0 }, // 5: index MCP
    { x: -0.008, y: 0.092, z: 0 }, // 9: middle MCP (palmLen ≈ 0.092m)
    { x: 0.016, y: 0.087, z: 0 },  // 13: ring MCP
    { x: 0.038, y: 0.076, z: 0 },  // 17: pinky MCP
  ];
  const segLengths = [
    [0.038, 0.024, 0.020], // index (~0.082m)
    [0.043, 0.027, 0.022], // middle (~0.092m)
    [0.039, 0.025, 0.020], // ring (~0.084m)
    [0.030, 0.019, 0.016], // pinky (~0.065m，天然明显短于其余三指)
  ];
  const mcpIndices = [5, 9, 13, 17];

  for (let f = 0; f < 4; f++) {
    const base = mcpIndices[f];
    const mcp = mcps[f];
    pts[base] = { ...mcp };
    const c = curls[f];
    // 三个关节角随弯曲度递增：自然握拳时指尖绕回掌心内侧
    const a1 = c * 1.45;
    const a2 = a1 + c * 1.55;
    const a3 = a2 + c * 0.95;
    const [l1, l2, l3] = segLengths[f];

    const pip = {
      x: mcp.x,
      y: mcp.y + Math.cos(a1) * l1,
      z: mcp.z + Math.sin(a1) * l1,
    };
    const dip = {
      x: pip.x,
      y: pip.y + Math.cos(a2) * l2,
      z: pip.z + Math.sin(a2) * l2,
    };
    const tip = {
      x: dip.x,
      y: dip.y + Math.cos(a3) * l3,
      z: dip.z + Math.sin(a3) * l3,
    };
    pts[base + 1] = pip;
    pts[base + 2] = dip;
    pts[base + 3] = tip;
  }

  // 大拇指骨架
  pts[1] = { x: -0.028, y: 0.025, z: 0.008 };
  pts[2] = { x: -0.048, y: 0.050, z: 0.016 };
  pts[3] = { x: -0.062, y: 0.072, z: 0.022 };
  pts[4] = { x: -0.076, y: 0.094, z: 0.026 };

  if (thumbOverIndex) {
    // 真实自然握拳：大拇指尖搭在蜷曲的食指/中指外侧，距食指尖非常近（pinchRatio ≈ 0.16）
    pts[3] = { x: pts[8].x - 0.014, y: pts[8].y - 0.006, z: pts[8].z + 0.012 };
    pts[4] = { x: pts[8].x + 0.008, y: pts[8].y + 0.006, z: pts[8].z + 0.010 };
  } else if (thumbPinch) {
    // 真实捏合：食指前探成环，大拇指尖与食指尖在掌前贴合
    pts[6] = { x: -0.032, y: 0.122, z: 0.014 };
    pts[7] = { x: -0.034, y: 0.136, z: 0.034 };
    pts[8] = { x: -0.036, y: 0.132, z: 0.052 };
    pts[3] = { x: -0.044, y: 0.104, z: 0.044 };
    pts[4] = { x: -0.038, y: 0.126, z: 0.054 };
  }

  // 应用 3D 旋转（先俯仰前倾，再平面旋转）
  const cosX = Math.cos(tiltX);
  const sinX = Math.sin(tiltX);
  const cosZ = Math.cos(rollZ);
  const sinZ = Math.sin(rollZ);

  const worldLandmarks = pts.map((p) => {
    const y1 = p.y * cosX - p.z * sinX;
    const z1 = p.y * sinX + p.z * cosX;
    const x2 = p.x * cosZ - y1 * sinZ;
    const y2 = p.x * sinZ + y1 * cosZ;
    return { x: x2, y: -y2, z: z1 }; // MediaPipe worldLandmarks 中 +y 向下
  });

  // 投影为 2D 归一化屏幕坐标 [0..1]
  const landmarks = worldLandmarks.map((p) => ({
    x: centerX + (p.x * scale2D) / aspect,
    y: centerY + p.y * scale2D,
    z: p.z,
  }));

  return { landmarks, worldLandmarks };
}

test('natural fist with thumb resting over index collapses to TREE and never triggers pinch', () => {
  let mode = 'SCATTER';
  const commands = [];
  let grabs = 0;
  let sparks = 0;
  const hand = new HandController({
    video: { videoWidth: 320, videoHeight: 240 },
    hasPhotos: () => true,
    getMode: () => mode,
    onModeCommand: (m) => {
      mode = m;
      commands.push(m);
    },
    onPinchGrab: () => grabs++,
    onPinchSpark: () => sparks++,
  });

  const fist = buildRealisticHand({
    curls: [0.85, 0.88, 0.88, 0.86],
    thumbOverIndex: true,
    aspect: 4 / 3,
  });

  const pose3D = analyzeHandPose(fist.landmarks, fist.worldLandmarks, 4 / 3);
  assert.ok(pose3D.pinchRatio < 0.36, `expected thumb close to index in natural fist, got ${pose3D.pinchRatio}`);
  assert.equal(pose3D.isFist, true);
  assert.equal(pose3D.canPinch, false);

  // 同样验证 2D 兜底模式也不会把握拳误判成捏合
  const pose2D = analyzeHandPose(fist.landmarks, null, 4 / 3);
  assert.equal(pose2D.isFist, true);
  assert.equal(pose2D.canPinch, false);

  hand._processLandmarks(fist.landmarks, 1000, fist.worldLandmarks);
  hand._processLandmarks(fist.landmarks, 1060, fist.worldLandmarks);
  hand._processLandmarks(fist.landmarks, 1180, fist.worldLandmarks);

  assert.deepEqual(commands, ['TREE']);
  assert.equal(grabs, 0);
  assert.equal(sparks, 0);
  assert.equal(hand.handState.pinching, false);
});

test('clenching a fist breaks out of a previously latched pinch instead of getting stuck', () => {
  let mode = 'SCATTER';
  const commands = [];
  let releases = 0;
  const hand = new HandController({
    video: { videoWidth: 320, videoHeight: 240 },
    hasPhotos: () => true,
    getMode: () => mode,
    onModeCommand: (m) => {
      mode = m;
      commands.push(m);
    },
    onPinchRelease: () => releases++,
  });

  const pinch = buildRealisticHand({ curls: [0.25, 0.15, 0.15, 0.15], thumbPinch: true, aspect: 4 / 3 });
  hand._processLandmarks(pinch.landmarks, 100, pinch.worldLandmarks);
  assert.equal(hand.handState.pinching, true);

  const fist = buildRealisticHand({ curls: [0.88, 0.9, 0.9, 0.88], thumbOverIndex: true, aspect: 4 / 3 });
  hand._processLandmarks(fist.landmarks, 160, fist.worldLandmarks);
  assert.equal(hand.handState.pinching, false);
  assert.equal(releases, 1);

  hand._processLandmarks(fist.landmarks, 220, fist.worldLandmarks);
  hand._processLandmarks(fist.landmarks, 330, fist.worldLandmarks);
  assert.deepEqual(commands, ['TREE']);
});

test('relaxed open palm with slightly curved pinky expands to SCATTER without triggering 3-finger fireworks', () => {
  let mode = 'TREE';
  const commands = [];
  let fireworks = 0;
  const labels = [];
  const hand = new HandController({
    video: { videoWidth: 640, videoHeight: 360 },
    getMode: () => mode,
    onModeCommand: (m) => {
      mode = m;
      commands.push(m);
    },
    onFireworksGesture: () => fireworks++,
    onGestureLabel: (text) => labels.push(text),
  });

  // 自然放松张掌（非僵硬绷直），小拇指略弯且画面为 16:9 宽屏
  const relaxedOpen = buildRealisticHand({
    curls: [0.22, 0.22, 0.24, 0.30],
    aspect: 16 / 9,
  });

  hand._processLandmarks(relaxedOpen.landmarks, 1000, relaxedOpen.worldLandmarks);
  hand._processLandmarks(relaxedOpen.landmarks, 1080, relaxedOpen.worldLandmarks);
  hand._processLandmarks(relaxedOpen.landmarks, 1180, relaxedOpen.worldLandmarks);

  assert.deepEqual(commands, ['SCATTER']);
  assert.equal(fireworks, 0);
  assert.ok(!labels.some((l) => l.includes('烟花')), `unexpected fireworks label: ${labels.join(', ')}`);
});

test('foreshortened tilted 3D open palm and sideways 3D fist classify reliably', () => {
  let mode = 'TREE';
  const commands = [];
  const hand = new HandController({
    video: { videoWidth: 360, videoHeight: 640 }, // 手机竖屏 9:16
    getMode: () => mode,
    onModeCommand: (m) => {
      mode = m;
      commands.push(m);
    },
  });

  // 手掌向摄像头前倾 42° 且横置 70°
  const tiltedOpen = buildRealisticHand({
    curls: [0.18, 0.18, 0.20, 0.22],
    tiltX: 0.73,
    rollZ: 1.22,
    aspect: 9 / 16,
  });
  hand._processLandmarks(tiltedOpen.landmarks, 100, tiltedOpen.worldLandmarks);
  hand._processLandmarks(tiltedOpen.landmarks, 200, tiltedOpen.worldLandmarks);
  hand._processLandmarks(tiltedOpen.landmarks, 280, tiltedOpen.worldLandmarks);
  assert.deepEqual(commands, ['SCATTER']);

  // 冷却过后做斜角放松握拳收起
  const tiltedFist = buildRealisticHand({
    curls: [0.76, 0.78, 0.78, 0.76],
    thumbOverIndex: true,
    tiltX: -0.55,
    rollZ: -1.1,
    aspect: 9 / 16,
  });
  hand._processLandmarks(tiltedFist.landmarks, 700, tiltedFist.worldLandmarks);
  hand._processLandmarks(tiltedFist.landmarks, 780, tiltedFist.worldLandmarks);
  hand._processLandmarks(tiltedFist.landmarks, 880, tiltedFist.worldLandmarks);
  assert.deepEqual(commands, ['SCATTER', 'TREE']);
});

test('single-frame neutral flicker or brief tracking dropout does not reset expand/collapse charging', () => {
  let mode = 'TREE';
  const commands = [];
  const hand = new HandController({
    video: { videoWidth: 320, videoHeight: 240 },
    getMode: () => mode,
    onModeCommand: (m) => {
      mode = m;
      commands.push(m);
    },
  });

  const open = buildRealisticHand({ curls: [0.15, 0.15, 0.18, 0.20], aspect: 4 / 3 });
  const neutral = buildRealisticHand({ curls: [0.48, 0.50, 0.52, 0.52], aspect: 4 / 3 });

  hand._processLandmarks(open.landmarks, 1000, open.worldLandmarks);
  // 第 2 帧掉检一次（仅 45ms），不应把充能清零
  hand._processLandmarks(null, 1045, null);
  // 第 3 帧轻微抖到中性区 40ms，也不应清零
  hand._processLandmarks(neutral.landmarks, 1090, neutral.worldLandmarks);
  // 回到张掌，总计跨过 155ms 即可完成展开
  hand._processLandmarks(open.landmarks, 1170, open.worldLandmarks);

  assert.deepEqual(commands, ['SCATTER']);
});

test('dynamic open/close motion switches faster than a static hold and cancels accidental fireworks wait', () => {
  let mode = 'TREE';
  const commands = [];
  const hand = new HandController({
    video: { videoWidth: 320, videoHeight: 240 },
    getMode: () => mode,
    onModeCommand: (m) => {
      mode = m;
      commands.push(m);
    },
  });

  // 先误触三指烟花准备状态（index/middle/ring 伸直，小指卷起）
  const threeFingers = buildRealisticHand({ curls: [0.1, 0.1, 0.1, 0.92], aspect: 4 / 3 });
  hand._processLandmarks(threeFingers.landmarks, 100, threeFingers.worldLandmarks);
  hand._processLandmarks(threeFingers.landmarks, 260, threeFingers.worldLandmarks);
  assert.equal(hand.fireworksGesture.step, 1);

  // 立刻张开全掌，应立即解除烟花等待并展开，无需干等 2.2 秒
  const open = buildRealisticHand({ curls: [0.1, 0.1, 0.12, 0.14], aspect: 4 / 3 });
  hand._processLandmarks(open.landmarks, 320, open.worldLandmarks);
  hand._processLandmarks(open.landmarks, 490, open.worldLandmarks);
  assert.deepEqual(commands, ['SCATTER']);
  assert.equal(hand.fireworksGesture.step, 0);

  // 冷却过后，从张掌主动握拳：动态变化触发更快（~105ms 即可完成收起）
  hand._processLandmarks(open.landmarks, 900, open.worldLandmarks);
  const fist = buildRealisticHand({ curls: [0.86, 0.88, 0.88, 0.86], thumbOverIndex: true, aspect: 4 / 3 });
  hand._processLandmarks(fist.landmarks, 940, fist.worldLandmarks);
  hand._processLandmarks(fist.landmarks, 1050, fist.worldLandmarks); // 仅 110ms
  assert.deepEqual(commands, ['SCATTER', 'TREE']);
});

test('Experience pauses camera drift and dismisses photo reticle while transitioning or making a fist', () => {
  let reticle = null;
  const experience = Object.assign(Object.create(Experience.prototype), {
    mode: 'SCATTER',
    canvas: { clientWidth: 1280, clientHeight: 720 },
    photoWall: { shouldRender: () => true },
    _handAim: new THREE.Vector2(),
    _reticleVisible: false,
    _handDetected: false,
    _handSmoothX: null,
    _handSmoothY: null,
    _handMovingX: false,
    _handMovingY: false,
    yaw: 0,
    pitch: 0.36,
    distance: 24,
    targetYaw: 0,
    targetPitch: 0.36,
    targetDistance: 24,
    resolveHandPhotoAtNDC: () => 'photo-1',
    onReticleUpdate: (st) => {
      reticle = st;
    },
  });

  // 正常星云态下准星可见
  const hand = {
    detected: true,
    x: 0,
    y: 0,
    pointerX: 0.5,
    pointerY: 0.5,
    zoomFactor: 0.5,
    pinching: false,
    isFist: false,
    modeTransitioning: false,
  };
  experience.applyHandInput(hand, 1 / 60);
  assert.equal(reticle.visible, true);

  // 开始握拳/模式切换期间：准星隐藏、镜头角度与距离保持稳定不跳变
  hand.isFist = true;
  hand.modeTransitioning = true;
  hand.x = 0.45;
  hand.y = -0.35;
  hand.zoomFactor = 0.95;
  experience.applyHandInput(hand, 1 / 60);
  assert.equal(reticle.visible, false);
  assert.equal(experience.hoveredPhotoId, null);
  assert.equal(experience.targetYaw, 0);
  assert.equal(experience.targetPitch, 0.36);
  assert.equal(experience.targetDistance, 24);

  // 切换完成后，手仍在原地不会产生跳变
  hand.modeTransitioning = false;
  hand.isFist = false;
  experience.applyHandInput(hand, 1 / 60);
  assert.equal(experience.targetYaw, 0);
  assert.equal(experience.targetPitch, 0.36);
});

test('real OK-pinch and closed-finger pinch still grab and release photos cleanly', () => {
  let grabbed = 0;
  let released = 0;
  const modes = [];
  const hand = new HandController({
    video: { videoWidth: 320, videoHeight: 240 },
    hasPhotos: () => true,
    getMode: () => 'SCATTER',
    onPinchGrab: () => grabbed++,
    onPinchRelease: () => released++,
    onModeCommand: (m) => modes.push(m),
  });

  // 1. OK 式捏合（其余三指放松张开）
  const okPinch = buildRealisticHand({ curls: [0.25, 0.15, 0.15, 0.15], thumbPinch: true, aspect: 4 / 3 });
  hand._processLandmarks(okPinch.landmarks, 100, okPinch.worldLandmarks);
  assert.equal(grabbed, 1);
  assert.equal(hand.handState.pinching, true);

  // 松开成张掌，应快速释放照片
  const open = buildRealisticHand({ curls: [0.15, 0.15, 0.15, 0.18], aspect: 4 / 3 });
  hand._processLandmarks(open.landmarks, 200, open.worldLandmarks);
  hand._processLandmarks(open.landmarks, 310, open.worldLandmarks);
  assert.equal(released, 1);
  assert.equal(hand.handState.pinching, false);

  // 2. 其余三指微蜷时的前探捏合（食指前探迎合拇指）
  const closedPinch = buildRealisticHand({ curls: [0.2, 0.85, 0.88, 0.88], thumbPinch: true, aspect: 4 / 3 });
  hand._processLandmarks(closedPinch.landmarks, 500, closedPinch.worldLandmarks);
  assert.equal(grabbed, 2);
  assert.deepEqual(modes, []);
});

test('2D fallback corrects camera aspect ratio for horizontal open palm on 16:9 webcam', () => {
  let mode = 'TREE';
  const commands = [];
  const hand = new HandController({
    video: { videoWidth: 640, videoHeight: 360 },
    getMode: () => mode,
    onModeCommand: (m) => {
      mode = m;
      commands.push(m);
    },
  });

  // 模拟无 worldLandmarks 时，16:9 摄像头下横置 90° 的自然张掌
  const horizontalOpen = buildRealisticHand({
    curls: [0.18, 0.18, 0.20, 0.22],
    rollZ: Math.PI / 2,
    aspect: 16 / 9,
  });
  hand._processLandmarks(horizontalOpen.landmarks, 100, null);
  hand._processLandmarks(horizontalOpen.landmarks, 200, null);
  hand._processLandmarks(horizontalOpen.landmarks, 280, null);
  assert.deepEqual(commands, ['SCATTER']);
});
