// Fit profiles (per-feature print clearance) and print scale. They are kept on the server
// (/api/fit/profiles, in the /data volume), so every browser sees the same ones; this
// browser keeps a copy for quick reading, and its own choice of profile and scale. Used by every page: PMBFit.mount(element) shows the small picker, PMBFit.current()
// gives the fit to send with a conversion ({stud: mm, ..., scale: factor}).
(function () {
  const CATEGORIES = [
    ["stud", "Studs", "Studs on top (and the outside of hollow studs): thinner."],
    ["tube", "Tubes", "Tubes under bricks and plates (outside): thinner."],
    ["bar", "Bars", "Bars and the small pins under 1 × N plates: thinner."],
    ["barhole", "Bar holes", "Inside of hollow studs and Technic pins: wider."],
    ["pin", "Technic pins", "Technic pins and their collars: thinner."],
    ["pinhole", "Pin holes", "Technic pin holes and their countersinks: wider."],
    ["axle", "Axles", "Technic axle arms: thinner."],
    ["axlehole", "Axle holes", "Technic axle holes: wider."],
  ];
  const KEYS = CATEGORIES.map(c => c[0]);
  const NONE = "No change (LEGO size)";
  const STORE = "pmb.fit.v1";

  function zero() { const f = {}; KEYS.forEach(k => f[k] = 0); return f; }
  function load() {
    let s = null;
    try { s = JSON.parse(localStorage.getItem(STORE)); } catch (e) { s = null; }
    if (!s || typeof s !== "object") s = {};
    s.profiles = Object.assign({ [NONE]: zero() }, s.profiles && typeof s.profiles === "object" ? s.profiles : {});
    s.profiles[NONE] = zero();
    if (!s.active || !s.profiles[s.active]) s.active = NONE;
    s.scale = +s.scale > 0 ? +s.scale : 1;
    return s;
  }
  function save(s) {
    localStorage.setItem(STORE, JSON.stringify(s));
    window.dispatchEvent(new Event("pmb-fit"));
    push();
  }

  // ---------- server copy (also used for the saved printers of the Models tab)
  // PMBShared({url, key, read, write, synced, changed}) keeps a set of items (an object
  // name or id -> item) on the server. read()/write(obj) give and set this browser's copy.
  // The server gets only what changed (items set and keys deleted), so two browsers that
  // are open at the same time don't wipe each other's new items. The first time a
  // browser meets the server, items that only it has are added (a clashing key gets a
  // number), so nothing made earlier is lost.
  function stable(v) {
    if (Array.isArray(v)) return "[" + v.map(stable).join(",") + "]";
    if (v && typeof v === "object") return "{" + Object.keys(v).sort().map(k => JSON.stringify(k) + ":" + stable(v[k])).join(",") + "}";
    return JSON.stringify(v);
  }
  function PMBShared(o) {
    let known = null;                     // the server's items as last seen; null: not yet
    let queue = Promise.resolve();
    const same = o.same || ((a, b) => stable(a) === stable(b));
    function send(set, del) {
      return fetch(o.url, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ set, delete: del }) }).then(r => r.json()).then(r => { if (r.error) throw new Error(r.error); return r; });
    }
    // base: this browser's items when the request left. Changes made since then are kept
    // (the next push sends them).
    function adopt(items, base) {
      known = items;
      const now = o.read(), before = stable(now), next = Object.assign({}, items);
      for (const [n, f] of Object.entries(now)) if (!base[n] || !same(base[n], f)) next[n] = f;
      for (const n of Object.keys(base)) if (!now[n]) delete next[n];
      o.write(next);
      if (stable(o.read()) !== before) o.changed();
    }
    function push() {
      queue = queue.then(() => {
        if (!known) return;               // the first sync uploads what is new
        const mine = o.read(), set = {}, del = [];
        for (const [n, f] of Object.entries(mine)) if (!known[n] || !same(known[n], f)) set[n] = f;
        for (const n of Object.keys(known)) if (!mine[n]) del.push(n);
        if (!Object.keys(set).length && !del.length) return;
        return send(set, del).then(r => adopt(r[o.key] || {}, mine));
      }).catch(e => console.warn(`Not saved on the server (${o.url}):`, e));
      return queue;
    }
    function sync() {
      queue = queue.then(async () => {
        const base = o.read();
        const srv = await (await fetch(o.url, { cache: "no-store" })).json();
        if (!srv || srv.error) return;
        const server = srv[o.key] || {}, set = {};
        if (localStorage.getItem(o.synced) !== "1") {
          const taken = Object.assign({}, server);
          for (const [name, item] of Object.entries(base)) {
            let n = name, i = 2;
            while (taken[n] && !same(taken[n], item)) n = `${name} (${i++})`;
            if (!taken[n]) taken[n] = set[n] = item;
          }
        }
        const r = Object.keys(set).length ? await send(set, []) : srv;
        localStorage.setItem(o.synced, "1");
        adopt(r[o.key] || {}, base);
      }).catch(e => console.warn(`Not read from the server (${o.url}):`, e));
      return queue;
    }
    sync();
    // back on this tab (maybe after a change in another browser): fetch them again
    document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") sync(); });
    return { push, sync };
  }
  window.PMBShared = PMBShared;

  function shared(s) { const p = Object.assign({}, s.profiles); delete p[NONE]; return p; }
  // the profiles are shared; which one is picked and the scale stay with this browser
  const server = PMBShared({
    url: "/api/fit/profiles", key: "profiles", synced: "pmb.fit.synced",
    same: (a, b) => stable(clean(a)) === stable(clean(b)),
    read: () => { const p = shared(load()); for (const k in p) p[k] = clean(p[k]); return p; },
    write: profiles => { const s = load(); s.profiles = profiles; localStorage.setItem(STORE, JSON.stringify(s)); localStorage.setItem(STORE, JSON.stringify(load())); },
    changed: () => { window.dispatchEvent(new Event("pmb-fit")); window.dispatchEvent(new Event("pmb-fit-synced")); },
  });
  const push = () => server.push();
  function clean(fit) {
    const f = zero();
    KEYS.forEach(k => { const v = parseFloat(fit && fit[k]); if (isFinite(v)) f[k] = Math.round(v * 1000) / 1000; });
    return f;
  }
  function current() {
    const s = load();
    return Object.assign(clean(s.profiles[s.active]), { scale: s.scale });
  }
  function summary(fit) {
    const used = CATEGORIES.filter(c => fit[c[0]]).map(c => `${c[1].toLowerCase()} ${fit[c[0]] > 0 ? "+" : ""}${fit[c[0]]}`);
    return used.length ? used.join(", ") + " mm" : "no clearance";
  }
  // fit codes: a profile as short text, to share it or keep it somewhere else
  function encode(name, fit) { return "PMB1." + btoa(unescape(encodeURIComponent(JSON.stringify({ name, fit: clean(fit) })))); }
  function decode(code) {
    const t = String(code || "").trim();
    if (!t.startsWith("PMB1.")) throw new Error("not a PrintMyBricks fit code");
    const o = JSON.parse(decodeURIComponent(escape(atob(t.slice(5)))));
    return { name: String(o.name || "Imported").slice(0, 60), fit: clean(o.fit) };
  }

  function mount(el) {
    el.innerHTML = `<div style="display:flex;gap:8px;align-items:end;flex-wrap:wrap">
        <label style="flex:1 1 160px">Fit profile <select data-pmb="profile"></select></label>
        <label style="flex:0 0 90px">Scale % <input data-pmb="scale" type="number" min="25" max="400" step="5"></label></div>
      <div class="hint" data-pmb="sum"></div>
      <div class="hint"><a href="/fit">Fit gauges and profiles</a></div>`;
    const sel = el.querySelector("[data-pmb=profile]"), sc = el.querySelector("[data-pmb=scale]");
    const sum = el.querySelector("[data-pmb=sum]");
    function draw() {
      const s = load();
      sel.innerHTML = Object.keys(s.profiles).map(n => `<option>${n.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</option>`).join("");
      sel.value = s.active;
      if (document.activeElement !== sc) sc.value = Math.round(s.scale * 1000) / 10;
      sum.textContent = summary(current()) + (s.scale !== 1 ? `; print scale ${Math.round(s.scale * 1000) / 10}%, clearances stay in real mm` : "");
    }
    sel.onchange = () => { const s = load(); s.active = sel.value; save(s); };
    sc.onchange = () => {
      const v = parseFloat(sc.value);
      if (!(v >= 25 && v <= 400)) { draw(); return; }
      const s = load(); s.scale = v / 100; save(s);
    };
    window.addEventListener("pmb-fit", draw);
    window.addEventListener("storage", e => { if (e.key === STORE) draw(); });
    draw();
  }

  window.PMBFit = { CATEGORIES, KEYS, NONE, load, save, clean, current, summary, encode, decode, mount, sync: () => server.sync() };
})();
