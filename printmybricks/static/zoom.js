// Mouse-wheel zoom for the 3D previews, the same in every browser.
// OrbitControls (three 0.160) divides the wheel delta by (devicePixelRatio | 0), which is 0
// when the page is zoomed out or the screen scale is below 100%: one wheel step then flings
// the camera to the far plane or into the model. It also ignores deltaMode, so browsers that
// send lines or pages zoom at very different speeds. This takes the wheel over: the delta is
// turned into pixels, capped per event, and the distance stays between the controls' limits.

const LINE = 16, PAGE = 400, MAX_STEP = 120;

// host: the element that holds the canvas. Listening there in the capture phase means the
// controls never see the wheel event; pinch zoom on touch screens stays with the controls.
export function wheelZoom(controls, host, speed = 1) {
  host.addEventListener("wheel", ev => {
    if (!controls.enabled || !controls.enableZoom) return;
    ev.preventDefault(); ev.stopPropagation();
    let d = ev.deltaY * (ev.deltaMode === 1 ? LINE : ev.deltaMode === 2 ? PAGE : 1);
    if (!Number.isFinite(d) || d === 0) return;
    d = Math.max(-MAX_STEP, Math.min(MAX_STEP, d));
    const cam = controls.object, off = cam.position.clone().sub(controls.target);
    const dist = off.length();
    if (!(dist > 0)) return;
    const want = dist * Math.pow(0.95, -d / 100 * speed);
    const next = Math.max(controls.minDistance, Math.min(controls.maxDistance, want));
    cam.position.copy(controls.target).add(off.multiplyScalar(next / dist));
    controls.update();
  }, { passive: false, capture: true });
}

// Zoom limits that fit the shown model: close enough for details, never lost far away.
export function zoomLimits(controls, radius) {
  controls.minDistance = radius * 0.15;
  controls.maxDistance = radius * 20;
}
