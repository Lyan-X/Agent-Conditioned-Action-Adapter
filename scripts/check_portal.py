"""Validate the ACAA research portal under its GitHub Pages subpath."""
import argparse
import hashlib
import json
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
PAGES = ["index.html", "acaa/index.html", "residual/index.html",
         "benchmark/index.html", "publications/index.html"]
VIEWPORTS = [(1920,1080),(1440,900),(1366,768),(1280,800),(1024,768),
             (768,1024),(430,932),(390,844),(375,812)]

class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.refs = set(), []
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            if a["id"] in self.ids:
                raise ValueError("Duplicate id " + a["id"])
            self.ids.add(a["id"])
        for key in ("href", "src", "poster", "srcset"):
            if a.get(key):
                self.refs.append((tag, a[key]))

def static():
    pages = {}
    for name in PAGES:
        p = Page()
        p.feed((DOCS / name).read_text(encoding="utf-8"))
        pages[(DOCS / name).resolve()] = p
    for name, page in pages.items():
        for tag, ref in page.refs:
            u = urlsplit(ref)
            if u.scheme or u.netloc:
                continue
            dest = (name.parent / unquote(u.path)).resolve() if u.path else name
            if dest.is_dir():
                dest = dest / "index.html"
            if DOCS.resolve() not in dest.parents or not dest.is_file():
                raise ValueError("Missing resource %s -> %s" % (name.name, ref))
            if u.fragment and dest in pages and unquote(u.fragment) not in pages[dest].ids:
                raise ValueError("Missing anchor %s -> %s" % (name.name, ref))
    legacy = {"main","top","teaser-heading","hero-a","hero-b","pair-toggle","pair-seek",
              "overview","motivation","method","method-figure","method-caption","results",
              "language","benchmark","limitations","evidence"}
    if not legacy <= pages[(DOCS / "index.html").resolve()].ids:
        raise ValueError("A legacy root anchor is missing")
    manifest = json.loads((DOCS / "data/media_manifest.json").read_text(encoding="utf-8"))
    for row in manifest["media"]:
        p = (DOCS / row["file"]).resolve()
        if DOCS.resolve() not in p.parents or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Media checksum mismatch: " + row["file"])
    for p in DOCS.rglob("*"):
        if p.suffix.lower() not in (".html", ".js", ".css", ".svg", ".json"):
            continue
        text = p.read_text(encoding="utf-8")
        patterns = [r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"gh[pousr]_[A-Za-z0-9]{30,}",
                    r"hf_[A-Za-z0-9]{30,}", r"[A-Za-z]:[\\/]Users[\\/]",
                    r"[A-Za-z]:[\\/]develop[\\/]", r"/data/" + "ly/"]
        if any(re.search(x, text, re.I) for x in patterns):
            raise ValueError("Private information pattern in " + str(p.relative_to(DOCS)))
    print("Static portal checks passed: 5 pages, legacy anchors and %d media hashes" % len(manifest["media"]))

class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if not urlsplit(self.path).path.startswith(PREFIX):
            self.send_error(404)
            return
        self.path = self.path[len(PREFIX)-1:]
        match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        p = Path(self.translate_path(self.path))
        if match and p.is_file():
            size = p.stat().st_size
            first = int(match.group(1))
            last = min(int(match.group(2)) if match.group(2) else size-1, size-1)
            if first > last:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(str(p)))
            self.send_header("Content-Range", "bytes %d-%d/%d" % (first,last,size))
            self.send_header("Content-Length", str(last-first+1))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with p.open("rb") as f:
                f.seek(first)
                self.wfile.write(f.read(last-first+1))
            return
        super().do_GET()

def browser(url=None, screenshots=None):
    from playwright.sync_api import sync_playwright
    server = None
    if not url:
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(DOCS)))
        Thread(target=server.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d%s" % (server.server_port, PREFIX)
    url = url.rstrip("/") + "/"
    shot = Path(screenshots) if screenshots else None
    if shot:
        shot.mkdir(parents=True, exist_ok=True)
    errors, media = [], set()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome", headless=True,
                args=["--disable-background-networking", "--autoplay-policy=no-user-gesture-required"])
            page = browser.new_page(viewport={"width":1440,"height":900}, reduced_motion="reduce")
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("response", lambda r: errors.append("%s %s" % (r.status,r.url)) if r.status >= 400 else None)
            for name in PAGES:
                path = name[:-10] if name.endswith("index.html") else name
                response = page.goto(url + path, wait_until="domcontentloaded", timeout=60000)
                if not response or response.status != 200:
                    raise ValueError("Page failed " + name)
                page.wait_for_function("document.readyState === 'complete'", timeout=60000)
                for language in ("en", "zh"):
                    page.locator('[data-lang="%s"]' % language).click()
                    if page.locator("html").get_attribute("lang") != ("en" if language == "en" else "zh-CN"):
                        raise ValueError("Language switch " + name)
                    for w,h in VIEWPORTS:
                        page.set_viewport_size({"width":w,"height":h})
                        result = page.evaluate("""() => {
                          const bad=[], root=document.documentElement;
                          for(const el of document.querySelectorAll('main img,main video,main svg,figcaption')) {
                            const r=el.getBoundingClientRect();
                            if(r.width && (r.left < -1 || r.right > innerWidth+1)) bad.push('overflow '+el.tagName);
                          }
                          for(const group of document.querySelectorAll('[data-align-group]')) {
                            const text=group.querySelector('[data-align-text]');
                            if(!text) continue;
                            const t=text.getBoundingClientRect();
                            for(const fig of group.querySelectorAll('[data-align-figure]')) {
                              const f=fig.getBoundingClientRect();
                              if(Math.abs(t.left-f.left)>2 || Math.abs(t.right-f.right)>2)
                                bad.push('alignment '+group.id+': '+[t.left,t.right,f.left,f.right]);
                            }
                          }
                          for(const sec of document.querySelectorAll('main section')) {
                            const text=sec.querySelector('.text'), fig=sec.querySelector('.figure-width');
                            if(text && fig) {
                              const t=text.getBoundingClientRect(), f=fig.getBoundingClientRect();
                              if(t.width > f.width+2) bad.push('legacy text wider than figure');
                            }
                          }
                          return {width:root.scrollWidth,bad};
                        }""")
                        if result["width"] > w or result["bad"]:
                            raise ValueError("%s %s %sx%s %s" % (name,language,w,h,result))
                    if language == "en" and shot and name == "index.html":
                        for w,h,label in [(1440,900,"desktop"),(390,844,"mobile")]:
                            page.set_viewport_size({"width":w,"height":h})
                            for section in ("top","method","benchmark"):
                                page.evaluate("(id)=>window.scrollTo(0,id==='top'?0:document.getElementById(id).offsetTop-12)", section)
                                page.wait_for_timeout(300)
                                page.screenshot(path=str(shot / ("after-%s-%s.png"%(label,section))), animations="disabled")
                media.update(page.locator("video source").evaluate_all("(xs)=>xs.map(x=>x.src)"))
                if name == "index.html":
                    page.locator('[data-lang="en"]').click()
                    for mode in ("hidden","residual","language"):
                        page.locator('[data-portal-mode="%s"]'%mode).click()
                        if mode not in page.locator("#method-figure").get_attribute("src"):
                            raise ValueError("Diagram switch " + mode)
                    page.locator("[data-pair-seek]").fill("500")
                    page.wait_for_timeout(250)
                    times=page.locator("[data-sync] video").evaluate_all("(vs)=>vs.map(v=>v.currentTime)")
                    if len(times)!=2 or abs(times[0]-times[1])>.2 or times[0]<1:
                        raise ValueError("Pair seek failed " + repr(times))
                    page.locator('[data-pair-speed="2"]').click()
                    page.locator("[data-pair-toggle]").click()
                    page.wait_for_timeout(300)
                    rates=page.locator("[data-sync] video").evaluate_all("(vs)=>vs.map(v=>v.playbackRate)")
                    if rates != [2,2]:
                        raise ValueError("Pair speed failed " + repr(rates))
                    page.locator("[data-pair-toggle]").click()
            # Decode metadata for every unique video, including lazy videos.
            page.goto(url, wait_until="domcontentloaded")
            info=page.evaluate("""async (paths)=>{
              const out=[];
              for(const src of paths) {
                const v=document.createElement('video');v.preload='metadata';v.muted=true;
                const d=await new Promise((ok,bad)=>{
                  const timer=setTimeout(()=>bad(Error('timeout '+src)),20000);
                  v.onloadedmetadata=()=>{clearTimeout(timer);ok([v.videoWidth,v.videoHeight,v.duration]);};
                  v.onerror=()=>{clearTimeout(timer);bad(Error('video '+src));};
                  v.src=src;v.load();
                });
                if(!d[0] || !Number.isFinite(d[2]) || d[2]<=0) throw Error('invalid '+src);
                out.push(d);v.removeAttribute('src');v.load();
              }return out;
            }""", sorted(media))
            if errors:
                raise ValueError("Browser errors: " + repr(errors[:8]))
            browser.close()
            print("Browser checks passed: 5 pages, 2 languages, 9 viewports, %d videos" % len(info))
    finally:
        if server:
            server.shutdown()
            server.server_close()

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--static", action="store_true")
    p.add_argument("--browser", action="store_true")
    p.add_argument("--url")
    p.add_argument("--screenshots")
    a=p.parse_args()
    if a.static or not a.browser:
        static()
    if a.browser:
        browser(a.url, a.screenshots)
