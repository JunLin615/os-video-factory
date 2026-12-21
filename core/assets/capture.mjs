import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { once } from "node:events";

const cfg = JSON.parse(readFileSync(0, "utf8"));
const { width, height, fps, frames } = cfg;
const browser = await chromium.launch({ headless: true });
let encoder;
try {
  const page = await browser.newPage({ viewport: {width, height}, deviceScaleFactor: 1,
    bypassCSP: true, reducedMotion: "reduce" });
  const response = await page.goto(cfg.url, {waitUntil: "load", timeout: 60000});
  if (response && !response.ok()) throw Error("HTTP " + response.status());
  await page.addStyleTag({content: `
    #onetrust-consent-sdk, #onetrust-banner-sdk, .cookie-banner, .cookie-consent,
    #cookie-banner, #cookie-consent, #CybotCookiebotDialog, .cc-window, [id*="cookieNotice"],
    [aria-label="Cookie banner" i], [class*="cookie-banner" i] { display:none!important }
    html, body { scroll-behavior:auto!important; scroll-snap-type:none!important }
  `});
  await page.evaluate(() => document.fonts.ready);
  if (cfg.highlight) {
    const target = page.locator(cfg.highlight).first();
    await target.waitFor({ state: "visible", timeout: 12000 });
    if (!cfg.scroll.length) await target.scrollIntoViewIfNeeded();
    await target.evaluate(el => {
      el.style.setProperty("outline", "5px solid #00b8dd", "important");
      el.style.setProperty("outline-offset", "-5px", "important");
    });
  }
  const [start, bottom] = await page.evaluate(() => [scrollY,
    Math.max(0, document.documentElement.scrollHeight - innerHeight)]);
  let stops = cfg.scroll.length ? cfg.scroll : [start, cfg.highlight ? start : bottom];
  if (stops.length === 1) stops = [stops[0], stops[0]];
  let finished;
  if (cfg.ffmpeg) {
    encoder = spawn(cfg.ffmpeg, ["-v","error","-f","image2pipe","-framerate",String(fps),
      "-c:v","png","-i","pipe:0","-an","-c:v","libx264","-pix_fmt","yuv420p",
      "-crf","15","-movflags","+faststart",cfg.output], {stdio:["pipe","ignore","inherit"]});
    finished = once(encoder, "close");
    encoder.stdin.on("error", () => {}); // exit code checked below
  }
  for (let i = 0; i < frames; i++) {
    const t = i / Math.max(1, frames - 1) * (stops.length - 1);
    const k = Math.min(Math.floor(t), stops.length - 2);
    const weight = (1 - Math.cos(Math.PI * (t-k))) * 0.5;
    await page.evaluate(y => {
      window.scrollTo(0, y);
      return new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done())));
    }, stops[k] + weight * (stops[k+1] - stops[k]));
    const png = await page.screenshot({ type: "png", animations: "disabled",
      path: encoder ? undefined : cfg.output });
    if (encoder) await new Promise((resolve, reject) =>
      encoder.stdin.write(png, err => err ? reject(err) : resolve()));
  }
  if (encoder) {
    encoder.stdin.end();
    if (await finished.then(([code]) => code) !== 0) throw Error("FFmpeg failed");
  }
} finally {
  if (encoder && encoder.exitCode === null) encoder.kill();
  await browser.close();
}
