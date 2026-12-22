(() => {
  "use strict";
  const translated = [...document.querySelectorAll("[data-zh]")];
  const originals = new Map(translated.map(el => [el, el.textContent]));
  const alts = [...document.querySelectorAll("[data-zh-alt]")];
  const originalAlts = new Map(alts.map(el => [el, el.alt]));
  let lang = "en", mode = "language";
  const diagrams = [...document.querySelectorAll("[data-diagram]")];
  const modeText = {
    language: ["A language subgoal is encoded by the downstream VLA. This is the conventional S2 + S1 comparison.", "语言子目标由下游 VLA 编码。这是传统 S2 + S1 对照。"],
    hidden: ["In the original ACAA prototype, selected agent states condition a learned waypoint policy together with vision and robot state. A shared controller executes the waypoints.", "原始 ACAA 原型将选定的智能体状态与视觉、本体状态共同输入学习式航点策略，由共享控制器执行航点。"],
    residual: ["Conceptual research extension. Language remains available while a learned hidden-state adapter can supplement the VLA representation. The detailed implementation and results remain private.", "概念性研究扩展。保留语言路径，学习式隐藏状态适配器可补充 VLA 表征。详细实现与结果仍为私有。"]
  };
  function renderDiagram() {
    diagrams.forEach(el => {
      const suffix = lang === "zh" ? "-zh" : "";
      const base = "assets/figures/portal-" + mode;
      const source = el.querySelector("source"), img = el.querySelector("img");
      if (source) source.srcset = base + suffix + "-mobile.svg";
      if (img) { img.src = base + suffix + ".svg"; img.alt = modeText[mode][lang === "zh" ? 1 : 0]; }
    });
    const cap = document.getElementById("method-caption");
    if (cap) cap.textContent = modeText[mode][lang === "zh" ? 1 : 0];
    document.querySelectorAll("[data-portal-mode]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.portalMode === mode)));
  }
  function setLanguage(value) {
    lang = value === "zh" ? "zh" : "en";
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    translated.forEach(el => { el.textContent = lang === "zh" ? el.dataset.zh : originals.get(el); });
    alts.forEach(el => { el.alt = lang === "zh" ? el.dataset.zhAlt : originalAlts.get(el); });
    document.querySelectorAll("[data-lang]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
    try { localStorage.setItem("acaa-language", lang); } catch (_) {}
    document.querySelectorAll("[data-fixed-diagram]").forEach(el => {
      const base = el.dataset.fixedDiagram + (lang === "zh" ? "-zh" : "");
      el.querySelector("source").srcset = base + "-mobile.svg";
      el.querySelector("img").src = base + ".svg";
    });
    renderDiagram();
    document.querySelectorAll("[data-sync]").forEach(g => { if (g.setLabel) g.setLabel(); });
  }
  document.querySelectorAll("[data-lang]").forEach(b => b.addEventListener("click", () => setLanguage(b.dataset.lang)));
  document.querySelectorAll("[data-portal-mode]").forEach(b => b.addEventListener("click", () => { mode = b.dataset.portalMode; renderDiagram(); }));
  function syncGroup(group) {
    const videos = [...group.querySelectorAll("video")];
    const toggle = group.querySelector("[data-pair-toggle]");
    const seek = group.querySelector("[data-pair-seek]");
    const speedButtons = [...group.querySelectorAll("[data-pair-speed]")];
    if (!videos.length || !toggle || !seek) return;
    let ready = false, playing = false, speed = 1, duration = 0, cursor = 0, anchor = 0;
    function label() {
      toggle.textContent = lang === "zh" ? (playing ? "暂停配对" : "播放配对") : (playing ? "Pause pair" : "Play pair");
      toggle.setAttribute("aria-pressed", String(playing));
    }
    group.setLabel = label;
    function pos(now) { return cursor + (playing ? (now - anchor) * speed / 1000 : 0); }
    function play(value) {
      const now = performance.now(); cursor = Math.max(0, Math.min(duration, pos(now)));
      if (value && cursor >= duration - .02) cursor = 0;
      anchor = now; playing = value && ready;
      if (!playing) videos.forEach(v => v.pause());
      label();
    }
    function metadata() {
      if (!ready && videos.every(v => Number.isFinite(v.duration) && v.duration > 0)) {
        duration = Math.max(...videos.map(v => v.duration)); ready = true;
        play(!matchMedia("(prefers-reduced-motion: reduce)").matches);
      }
    }
    videos.forEach(v => { v.muted = true; v.loop = false; v.autoplay = false; v.pause(); v.addEventListener("loadedmetadata", metadata); });
    toggle.addEventListener("click", () => play(!playing));
    seek.addEventListener("input", () => { cursor = duration * Number(seek.value) / 1000; anchor = performance.now(); });
    speedButtons.forEach(b => b.addEventListener("click", () => {
      const now = performance.now(); cursor = pos(now); anchor = now; speed = Number(b.dataset.pairSpeed);
      speedButtons.forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    }));
    function tick(now) {
      if (ready) {
        let t = pos(now);
        if (t >= duration) { cursor = 0; anchor = now; t = 0; }
        t = Math.max(0, t); seek.value = String(Math.round(t / duration * 1000));
        videos.forEach(v => {
          const end = Math.max(0, v.duration - .015), target = Math.min(t, end);
          if (Math.abs(v.currentTime - target) > (playing ? .12 : .025)) {
            try { v.currentTime = target; } catch (_) {}
          }
          v.playbackRate = speed;
          if (playing && t < end && v.paused) v.play().catch(() => {});
          if ((!playing || t >= end) && !v.paused) v.pause();
        });
      }
      requestAnimationFrame(tick);
    }
    metadata(); label(); requestAnimationFrame(tick);
  }
  document.querySelectorAll("[data-sync]").forEach(syncGroup);
  let saved = "en"; try { saved = localStorage.getItem("acaa-language") || "en"; } catch (_) {}
  setLanguage(saved);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    document.querySelectorAll("video").forEach(v => { v.autoplay = false; v.pause(); });
  }
})();
