(() => {
  "use strict";
  let language = "en";
  const translated = [...document.querySelectorAll("[data-zh]")];
  const original = new Map(translated.map(el => [el, el.textContent]));
  const alts = [...document.querySelectorAll("[data-zh-alt]")];
  const originalAlt = new Map(alts.map(el => [el, el.getAttribute("alt")]));
  let method = "language";
  const methodFigure = document.getElementById("method-figure");
  const methodCaption = document.getElementById("method-caption");
  const captions = {
    language: [
      "The agent produces a textual subgoal. The policy encodes the text with current visual and robot-state inputs before predicting actions.",
      "智能体生成文本子目标。策略结合文本编码、当前视觉与机器人状态预测动作。"
    ],
    hidden: [
      "The frozen agent is replayed with the tool return. Selected layers and token positions feed the learned waypoint policy alongside vision and proprioception.",
      "冻结智能体在包含工具返回的输入上重放。选取的层与 Token 位置连同视觉和本体信息输入学习式航点策略。"
    ]
  };
  function renderMethod() {
    const suffix = language === "zh" ? "-zh" : "";
    methodFigure.src = (document.body.dataset.assetBase || "") + "assets/figures/" + method + (matchMedia("(max-width: 600px)").matches ? "-mobile" : "") + suffix + ".svg";
    methodFigure.alt = language === "zh" ? (method === "language" ? "语言接口数据流" : "隐藏状态接口数据流") : (method === "language" ? "Language interface data flow" : "Hidden-state interface data flow");
    methodCaption.textContent = captions[method][language === "zh" ? 1 : 0];
    document.querySelectorAll("[data-method]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.method === method)));
  }
  let playing = false, speed = 1, cursor = 0, anchor = 0, duration = 0, ready = false;
  const videos = ["hero-a","hero-b"].map(id => document.getElementById(id));
  const seek = document.getElementById("pair-seek");
  const toggle = document.getElementById("pair-toggle");
  function toggleLabel() {
    toggle.textContent = language === "zh" ? (playing ? "暂停配对" : "播放配对") : (playing ? "Pause pair" : "Play pair");
    toggle.setAttribute("aria-pressed", String(playing));
  }
  function position(now) {
    return playing ? cursor + (now - anchor) * speed / 1000 : cursor;
  }
  function setPlaying(value) {
    const now = performance.now();
    cursor = duration ? Math.min(duration, Math.max(0, position(now))) : 0;
    if (value && cursor >= duration - .02) cursor = 0;
    anchor = now; playing = value && ready;
    if (!playing) videos.forEach(v => v.pause());
    toggleLabel();
  }
  function updateLanguage(next) {
    language = next === "zh" ? "zh" : "en";
    document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
    translated.forEach(el => { el.textContent = language === "zh" ? el.dataset.zh : original.get(el); });
    alts.forEach(el => el.setAttribute("alt", language === "zh" ? el.dataset.zhAlt : originalAlt.get(el)));
    document.querySelectorAll("[data-lang]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.lang === language)));
    renderMethod(); toggleLabel();
    try { localStorage.setItem("acaa-language", language); } catch (_) {}
  }
  document.querySelectorAll("[data-lang]").forEach(b => b.addEventListener("click", () => updateLanguage(b.dataset.lang)));
  document.querySelectorAll("[data-method]").forEach(b => b.addEventListener("click", () => { method = b.dataset.method; renderMethod(); }));
  function sync(now) {
    if (ready) {
      let t = position(now);
      if (t >= duration) { cursor = 0; anchor = now; t = 0; }
      t = Math.max(0, t);
      seek.value = String(Math.round(t / duration * 1000));
      videos.forEach(v => {
        const end = Math.max(0, v.duration - .01);
        const target = Math.min(t, end);
        if (Math.abs(v.currentTime - target) > .12 || (!playing && Math.abs(v.currentTime - target) > .02)) {
          try { v.currentTime = target; } catch (_) {}
        }
        v.playbackRate = speed;
        if (playing && t < end && v.paused) v.play().catch(() => {});
        if ((!playing || t >= end) && !v.paused) v.pause();
      });
    }
    requestAnimationFrame(sync);
  }
  videos.forEach(v => { v.loop = false; v.autoplay = false; v.pause(); });
  function metadata() {
    if (videos.every(v => Number.isFinite(v.duration) && v.duration > 0)) {
      if (!ready) {
        duration = Math.max(...videos.map(v => v.duration)); ready = true;
        setPlaying(!matchMedia("(prefers-reduced-motion: reduce)").matches);
      }
    }
  }
  videos.forEach(v => v.addEventListener("loadedmetadata", metadata));
  metadata();
  toggle.addEventListener("click", () => setPlaying(!playing));
  seek.addEventListener("input", () => { cursor = duration * Number(seek.value) / 1000; anchor = performance.now(); });
  document.querySelectorAll("[data-speed]").forEach(b => b.addEventListener("click", () => {
    const now = performance.now(); cursor = position(now); anchor = now; speed = Number(b.dataset.speed);
    document.querySelectorAll("[data-speed]").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
  }));
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    document.querySelectorAll("video").forEach(v => { v.autoplay = false; v.pause(); });
  }
  matchMedia("(max-width: 600px)").addEventListener("change", renderMethod);
  let saved = "en"; try { saved = localStorage.getItem("acaa-language") || "en"; } catch (_) {}
  updateLanguage(saved);
  requestAnimationFrame(sync);
})();

(() => {
  const rows = [...document.querySelectorAll(".chart-row")];
  const initial = rows.map(r => [...r.querySelectorAll(".bar-track b")].map(b => b.textContent));
  function selectTask(task) {
    rows.forEach((r,i) => {
      r.querySelectorAll(".bar-track").forEach((track,j) => {
        const label = task === "0" ? initial[i][j] : "0/20";
        const count = Number(label.split("/")[0]);
        track.querySelector(".bar").style.setProperty("--v", (count * 5) + "%");
        track.querySelector("b").textContent = label;
      });
    });
    document.querySelectorAll("[data-task]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.task === task)));
  }
  document.querySelectorAll("[data-task]").forEach(b => b.addEventListener("click", () => selectTask(b.dataset.task)));
})();
