// The map viewer's engine: every open voxel face as an instanced quad, WebGL 2.
// One copy for both pages that show a map: the self-contained viewer.html a
// generated map gets (viewer.py pastes this file into it) and the generator's
// site (site/index.html loads it).
//
//   const view = createMapView(canvas, message => ...);
//   view.load({size, counts, sky, water, scale}, bytes);    // bytes: 8 a face (x u16, y u16, z, r, g, b), the six directions in a row;
//                                                          // scale > 1: the places are in cells of `scale` blocks
//   view.goTo({x, y, h});  view.whole();
function createMapView(cv, fail) {
  const gl = cv.getContext('webgl2', {antialias: true});
  if (!gl) { fail('This browser has no WebGL 2.'); return null; }
  let S = 512, water = 63, scale = 1, sky = [0.6, 0.75, 0.9];
  const cam = {tx: S / 2, ty: 14, tz: S / 2, yaw: 0.7, pitch: 0.72, dist: S * 1.05};
  let dirty = true, running = false, vaos = [], bufs = [];

  const VS = `#version 300 es
layout(location=0) in vec2 a_q;
layout(location=1) in vec2 a_xy;
layout(location=2) in vec4 a_zc;
uniform mat4 u_mvp; uniform vec3 u_o, u_a, u_b; uniform float u_shade; uniform float u_w; uniform float u_s;
out vec3 v_col; out float v_w;
void main() {
  vec3 p = (vec3(a_xy.x, u_w / u_s - a_zc.x, a_xy.y) + u_o + a_q.x * u_a + a_q.y * u_b) * u_s;
  gl_Position = u_mvp * vec4(p, 1.0);
  v_col = a_zc.yzw / 255.0 * u_shade;
  v_w = gl_Position.w;
}`;
  const FS = `#version 300 es
precision mediump float;
in vec3 v_col; in float v_w;
uniform vec3 u_sky; uniform float u_far;
out vec4 o;
void main() {
  float f = smoothstep(u_far * 0.55, u_far, v_w) * 0.75;
  o = vec4(mix(v_col, u_sky, f), 1.0);
}`;
  const DIRS = [   // origin, edge a, edge b, shade: top, bottom, +x, -x, +y, -y (the map's y is the scene's z)
    [[0, 1, 0], [1, 0, 0], [0, 0, 1], 1.00],
    [[0, 0, 0], [1, 0, 0], [0, 0, 1], 0.45],
    [[1, 0, 0], [0, 0, 1], [0, 1, 0], 0.80],
    [[0, 0, 0], [0, 0, 1], [0, 1, 0], 0.60],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0], 0.70],
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], 0.54],
  ];

  function shader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  const prog = gl.createProgram(), U = {};
  try {
    gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  } catch (e) { fail(String(e.message || e)); return null; }
  for (const n of ['u_mvp', 'u_o', 'u_a', 'u_b', 'u_shade', 'u_w', 'u_s', 'u_sky', 'u_far']) U[n] = gl.getUniformLocation(prog, n);
  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);

  function whole() { cam.tx = S / 2; cam.tz = S / 2; cam.ty = 14; cam.dist = S * 1.05; cam.pitch = 0.72; dirty = true; }
  function goTo(p) { cam.tx = p.x; cam.tz = p.y; cam.ty = p.h; cam.dist = 95; cam.pitch = 0.62; dirty = true; }

  // a new map replaces the one shown; returns its number of faces
  function load(meta, bytes) {
    for (const [vao] of vaos) gl.deleteVertexArray(vao);
    for (const b of bufs) gl.deleteBuffer(b);
    vaos = []; bufs = [];
    S = meta.size; sky = meta.sky; water = meta.water || 63; scale = meta.scale || 1;
    let off = 0, total = 0;
    for (let d = 0; d < 6; d++) {
      const n = meta.counts[d];
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, quad);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, bytes.subarray(off, off + n * 8), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.UNSIGNED_SHORT, false, 8, 0); gl.vertexAttribDivisor(1, 1);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, false, 8, 4); gl.vertexAttribDivisor(2, 1);
      vaos.push([vao, n]); bufs.push(buf);
      off += n * 8; total += n;
    }
    gl.bindVertexArray(null);
    cam.yaw = 0.7;
    whole();
    if (!running) { running = true; requestAnimationFrame(frame); }
    return total;
  }

  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }
  function lookAt(e, c) {
    let zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2];
    let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
    let xx = zz, xy = 0, xz = -zx;                    // up x z, up = (0, 1, 0)
    l = Math.hypot(xx, xz) || 1; xx /= l; xz /= l;
    const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
            -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1];
  }
  function mul(a, b) {
    const o = new Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  }

  function frame() {
    requestAnimationFrame(frame);
    keys();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (!w || !h) return;
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; dirty = true; }
    if (!dirty) return;
    dirty = false;
    cam.pitch = Math.min(1.55, Math.max(0.06, cam.pitch));
    cam.dist = Math.min(S * 3, Math.max(5, cam.dist));
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const eye = [cam.tx + cam.dist * cp * Math.sin(cam.yaw), cam.ty + cam.dist * sp, cam.tz + cam.dist * cp * Math.cos(cam.yaw)];
    const far = Math.max(600, cam.dist * 2.5 + S * 1.6);
    const mvp = mul(perspective(0.9, w / h, Math.max(0.5, cam.dist * 0.02), far), lookAt(eye, [cam.tx, cam.ty, cam.tz]));
    gl.viewport(0, 0, w, h);
    gl.clearColor(sky[0], sky[1], sky[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(prog);
    gl.uniformMatrix4fv(U.u_mvp, false, new Float32Array(mvp));
    gl.uniform3fv(U.u_sky, sky);
    gl.uniform1f(U.u_far, far);
    for (let d = 0; d < vaos.length; d++) {
      const [o, a, b, shade] = DIRS[d];
      gl.uniform3fv(U.u_o, o); gl.uniform3fv(U.u_a, a); gl.uniform3fv(U.u_b, b); gl.uniform1f(U.u_shade, shade); gl.uniform1f(U.u_w, water); gl.uniform1f(U.u_s, scale);
      gl.bindVertexArray(vaos[d][0]);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, vaos[d][1]);
    }
  }

  // ---- moving the view
  function pan(dx, dy) {
    const k = cam.dist * 0.0016;
    const sx = Math.cos(cam.yaw), sz = -Math.sin(cam.yaw);          // the screen's right, on the ground
    const fx = -Math.sin(cam.yaw), fz = -Math.cos(cam.yaw);         // away from the eye, on the ground
    cam.tx += (-dx * sx + dy * fx) * k;
    cam.tz += (-dx * sz + dy * fz) * k;
    cam.tx = Math.min(S, Math.max(0, cam.tx)); cam.tz = Math.min(S, Math.max(0, cam.tz));
    dirty = true;
  }
  const ptr = new Map();
  let pinch = 0;
  cv.addEventListener('contextmenu', e => e.preventDefault());
  cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); ptr.set(e.pointerId, {x: e.clientX, y: e.clientY, b: e.button, shift: e.shiftKey}); pinch = 0; });
  cv.addEventListener('pointerup', e => { ptr.delete(e.pointerId); pinch = 0; });
  cv.addEventListener('pointercancel', e => { ptr.delete(e.pointerId); pinch = 0; });
  cv.addEventListener('pointermove', e => {
    const p = ptr.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (ptr.size >= 2) {
      const [a, b] = [...ptr.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinch) cam.dist *= pinch / d;
      pinch = d;
      pan(dx / 2, dy / 2);
    } else if (p.b === 2 || p.b === 1 || p.shift) pan(dx, dy);
    else { cam.yaw -= dx * 0.006; cam.pitch += dy * 0.005; }
    dirty = true;
  });
  cv.addEventListener('wheel', e => { e.preventDefault(); cam.dist *= Math.exp(e.deltaY * 0.0012); dirty = true; }, {passive: false});
  const down = new Set();
  const typing = e => /^(INPUT|SELECT|TEXTAREA)$/.test((e.target && e.target.tagName) || '');   // a key in a form field is text
  addEventListener('keydown', e => { if (!typing(e)) down.add(e.key.toLowerCase()); });
  addEventListener('keyup', e => down.delete(e.key.toLowerCase()));
  addEventListener('blur', () => down.clear());
  function keys() {
    if (!down.size) return;
    const s = 9;
    if (down.has('w') || down.has('arrowup')) pan(0, s);
    if (down.has('s') || down.has('arrowdown')) pan(0, -s);
    if (down.has('a') || down.has('arrowleft')) pan(s, 0);
    if (down.has('d') || down.has('arrowright')) pan(-s, 0);
    if (down.has('q')) { cam.yaw += 0.03; dirty = true; }
    if (down.has('e')) { cam.yaw -= 0.03; dirty = true; }
    if (down.has('r') || down.has('=') || down.has('+')) { cam.dist *= 0.97; dirty = true; }
    if (down.has('f') || down.has('-')) { cam.dist *= 1.03; dirty = true; }
  }
  addEventListener('resize', () => dirty = true);
  return {load, goTo, whole, cam};
}
