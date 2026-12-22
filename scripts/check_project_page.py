"""Validate the static project page and optionally exercise it in Chrome."""
import argparse
import hashlib
import json
import os
import re
from functools import partial
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PREFIX = "/Agent-Conditioned-Action-Adapter/"

class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.refs = []
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            if a["id"] in self.ids:
                raise ValueError("Duplicate id " + a["id"])
            self.ids.add(a["id"])
        for key in ("src", "href", "poster"):
            if a.get(key):
                self.refs.append((tag, a[key]))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def static():
    parser = PageParser()
    parser.feed((DOCS / "acaa/index.html").read_text(encoding="utf-8"))
    for tag, ref in parser.refs:
        url = urlsplit(ref)
        if url.scheme or url.netloc:
            continue
        if not url.path and url.fragment:
            if url.fragment not in parser.ids:
                raise ValueError("Missing anchor " + ref)
        elif url.path:
            path = (DOCS / "acaa" / unquote(url.path)).resolve()
            if path.is_dir():
                path = path / "index.html"
            if DOCS not in path.parents or not path.is_file():
                raise ValueError("Missing local resource " + ref)
    manifest = json.loads((DOCS / "data/media_manifest.json").read_text(encoding="utf-8"))
    if manifest != json.loads((ROOT / "research/project_page/MEDIA_MANIFEST.json").read_text(encoding="utf-8")):
        raise ValueError("Media manifests differ")
    for item in manifest["media"]:
        path = (DOCS / item["file"]).resolve()
        if DOCS not in path.parents or sha(path.read_bytes()) != item["sha256"]:
            raise ValueError("Media hash mismatch: " + item["file"])
    expert = [x for x in manifest["media"] if x["kind"] == "scripted expert"]
    if len(expert) != 8 or any(x["width"] != 512 or not x["exclusive_goal_success"] for x in expert):
        raise ValueError("Invalid expert media provenance")
    for p in [DOCS / "index.html", *DOCS.rglob("*.js"), *DOCS.rglob("*.css"),
              *DOCS.rglob("*.svg"), *DOCS.rglob("*.json")]:
        text = p.read_text(encoding="utf-8")
        patterns = [r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"gh[pousr]_[A-Za-z0-9]{30,}",
                    r"hf_[A-Za-z0-9]{30,}", r"[A-Za-z]:[\\/]Users[\\/]",
                    r"[A-Za-z]:[\\/]develop[\\/]", r"/data/" + "ly/"]
        if any(re.search(pattern, text, re.I) for pattern in patterns):
            raise ValueError("Private data pattern in " + p.name)
    print("Static resources, anchors, media hashes and privacy checks passed")

class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        path = urlsplit(self.path).path
        if not path.startswith(PREFIX):
            self.send_error(404)
            return
        self.path = self.path[len(PREFIX)-1:]
        super().do_GET()

def browser(url=None, screenshots=None):
    from playwright.sync_api import sync_playwright
    server = None
    if not url:
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(DOCS)))
        Thread(target=server.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d%s" % (server.server_port, PREFIX)
    if not url.endswith("/"):
        url += "/"
    url += "acaa/"
    try:
        with sync_playwright() as pw:
            opts = {"headless": True, "args": ["--disable-background-networking",
                    "--autoplay-policy=no-user-gesture-required"]}
            opts["channel"] = "chrome"
            b = pw.chromium.launch(**opts)
            page = b.new_page(viewport={"width": 1440, "height": 900})
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            response = page.goto(url, wait_until="domcontentloaded", timeout=60000)
            if not response or response.status != 200:
                raise ValueError("Page failed to load")
            page.wait_for_function("document.querySelector('#hero-a').readyState >= 1 && document.querySelector('#hero-b').readyState >= 1", timeout=60000)
            page.locator("#pair-toggle").click()
            page.locator("#pair-seek").fill("500")
            page.wait_for_timeout(250)
            page.locator('[data-speed="2"]').click()
            if page.locator("#hero-a").evaluate("(v) => v.playbackRate") not in (1, 2):
                raise ValueError("Unexpected playback rate")
            page.locator("#pair-toggle").click()
            page.wait_for_timeout(250)
            if page.locator("#hero-a").evaluate("(v) => v.playbackRate") != 2:
                raise ValueError("Speed control failed")
            page.locator("#pair-toggle").click()
            page.locator('[data-speed="1"]').click()
            page.locator('[data-method="hidden"]').click()
            if "hidden" not in page.locator("#method-figure").get_attribute("src"):
                raise ValueError("Method switch failed")
            page.locator('[data-task="1"]').click()
            if any(t != "0/20" for t in page.locator(".chart-row .bar-track b").all_text_contents()):
                raise ValueError("Task switch failed")
            page.locator('[data-task="0"]').click()
            page.locator('[data-lang="zh"]').click()
            if page.locator("html").get_attribute("lang") != "zh-CN":
                raise ValueError("Language switch failed")
            page.locator('[data-method="language"]').click()
            page.locator('[data-lang="en"]').click()
            page.locator(".prompt-details summary").click()
            page.locator(".prompt-details summary").click()
            media = page.evaluate("""async () => {
              const paths = [...new Set([...document.querySelectorAll('video source')].map(s=>s.src))];
              const results=[];
              for (const src of paths) {
                const v=document.createElement('video'); v.preload='metadata'; v.muted=true;
                const info=await new Promise((resolve,reject)=>{
                  const timer=setTimeout(()=>reject(Error('timeout '+src)),15000);
                  v.onloadedmetadata=()=>{clearTimeout(timer);resolve([v.videoWidth,v.videoHeight,v.duration]);};
                  v.onerror=()=>{clearTimeout(timer);reject(Error('video '+src));};
                  v.src=src; v.load();
                });
                if (!info[0] || !Number.isFinite(info[2]) || info[2]<=0) throw Error('invalid '+src);
                results.push(info); v.removeAttribute('src');v.load();
              }
              return results;
            }""")
            if len(media) != 11:
                raise ValueError("Expected eleven distinct videos")
            dimensions = [(1920,1080),(1440,900),(1366,768),(1280,800),(1024,768),
                          (768,1024),(430,932),(390,844),(375,812)]
            shot = Path(screenshots) if screenshots else None
            if shot:
                shot.mkdir(parents=True, exist_ok=True)
            for w,h in dimensions:
                page.set_viewport_size({"width":w,"height":h})
                page.wait_for_timeout(150)
                result = page.evaluate("""() => {
                  const root=document.documentElement;
                  const bad=[];
                  for(const sec of document.querySelectorAll('main section')) {
                    const fig=sec.querySelector('.figure-width');
                    if(!fig) continue;
                    const width=fig.getBoundingClientRect().width;
                    for(const el of sec.querySelectorAll('.text')) {
                      if(el.getBoundingClientRect().width>width+1) bad.push('text wider than figure');
                    }
                  }
                  for(const el of document.querySelectorAll('main img, main video, figcaption')) {
                    const r=el.getBoundingClientRect();
                    if(r.width && (r.left < -1 || r.right > innerWidth+1)) bad.push('overflow '+el.tagName);
                  }
                  return {width:root.scrollWidth,viewport:innerWidth,bad};
                }""")
                if result["width"] > w or result["bad"]:
                    raise ValueError("Layout %dx%d: %s" % (w,h,result))
                if shot and (w,h) in [(1440,900),(390,844)]:
                    page.evaluate("window.scrollTo(0,0)")
                    page.wait_for_timeout(150)
                    name = "desktop" if w == 1440 else "mobile"
                    page.screenshot(path=str(shot / (name+".png")), animations="disabled")
            if errors:
                raise ValueError("Browser errors: " + repr(errors[:5]))
            b.close()
            print("Browser checks passed at 9 viewports; 11 videos decoded")
    finally:
        if server:
            server.shutdown()
            server.server_close()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--static", action="store_true")
    p.add_argument("--browser", action="store_true")
    p.add_argument("--url")
    p.add_argument("--screenshots")
    a = p.parse_args()
    static()
    if a.browser:
        browser(a.url, a.screenshots)
