// Dedicated Chinese platform bounds. HyperFrames' built-in portrait presets are for
// TikTok, Reels and Shorts. Visit every subtitle page and every shot, including a seek back.
import { chromium } from "playwright";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const { projects, width, height, bounds, samples } = JSON.parse(readFileSync(0,"utf8"));
const browser = await chromium.launch({ headless:true });
try {
  for (const [index, file] of projects.entries()) {
    const page = await browser.newPage({viewport:{width,height}});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("response", r => { if (!r.ok()) errors.push(r.status()+" "+r.url()); });
    await page.goto(pathToFileURL(file).href);
    await page.evaluate(() => document.fonts.ready);
    const failures = await page.evaluate(({bounds, samples}) => {
      const errors = new Set();
      for (const {ms, word, start, end, layout} of samples) {
        window.__timelines.main.seek(ms / 1000);
        const active = document.querySelectorAll(".live");
        if (word && (active.length !== 1 || active[0].textContent !== word ||
            Number(active[0].dataset.onset) !== start)) {
          errors.add("字幕时间偏差 "+ms+"ms");
        }
        if (word) {
          window.__timelines.main.seek(end / 1000);
          if (active[0]?.classList.contains("live") && active[0].isConnected)
            errors.add("词界结束后仍高亮 "+word);
          if (!layout) continue;
          window.__timelines.main.seek((start+end) / 2000);
        }
        const nodes = document.querySelectorAll(
          "header span,h1,.number,.note,.metric small,.metric strong,.word,svg text,.media b"
        );
        for (const node of nodes) {
          if (getComputedStyle(node).visibility !== "visible") continue;
          const r = node.getBoundingClientRect();
          if (r.width && (r.left < bounds.l-1 || r.top < bounds.t-1 ||
              r.right > innerWidth-bounds.r+1 || r.bottom > innerHeight-bounds.b+1)) {
            errors.add("文字超出平台安全区 "+node.textContent);
          }
        }
      }
      for (const img of document.images) if (!img.naturalWidth) errors.add("图片加载失败 "+img.src);
      return [...errors];
    }, {bounds,samples:index === 0 ? [...samples,samples[0]] : [{ms:1500}]});
    await page.close();
    if (errors.length || failures.length) throw Error([...errors,...failures].slice(0,8).join("\n"));
  }
} finally {
  await browser.close();
}
