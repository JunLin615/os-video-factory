// Dedicated Chinese platform bounds. HyperFrames' built-in portrait presets are for
// TikTok, Reels and Shorts. Visit every subtitle page and every shot, including a seek back.
import { chromium } from "playwright";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const { projects, width, height, bounds, samples, spans, duration } = JSON.parse(readFileSync(0,"utf8"));
const spoken = spans.at(-1)[1];
const checks = spans.flatMap(([a,b]) => [{ms:a}, {ms:(a+b)/2}, {ms:b-1}]);
if (duration > spoken) checks.push({ms:spoken, ending:true}, {ms:duration-1, ending:true});
checks.push(...samples, {ms:0});
const browser = await chromium.launch({ headless:true });
try {
  for (const [index, file] of projects.entries()) {
    const page = await browser.newPage({viewport:{width,height}});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("response", r => { if (!r.ok()) errors.push(r.status()+" "+r.url()); });
    await page.goto(pathToFileURL(file).href);
    await page.evaluate(() => document.fonts.ready);
    const failures = await page.evaluate(({bounds, samples, spans}) => {
      const errors = new Set();
      const root = document.querySelector("#root");
      const css = getComputedStyle(root);
      const ctx = document.createElement("canvas").getContext("2d", {willReadFrequently:true});
      function luminance(color) {
        ctx.fillStyle = color.trim();
        ctx.fillRect(0,0,1,1);
        const [r,g,b] = [...ctx.getImageData(0,0,1,1).data].slice(0,3).map(x => {
          x /= 255;
          return x <= .04045 ? x/12.92 : ((x+.055)/1.055)**2.4;
        });
        return .2126*r + .7152*g + .0722*b;
      }
      const background = css.getPropertyValue("--background");
      function contrast(color, bg, threshold, name) {
        const x = luminance(color), y = luminance(bg);
        if ((Math.max(x,y)+.05)/(Math.min(x,y)+.05) < threshold)
          errors.add("对比度不足 "+name);
      }
      for (const key of ["--foreground","--accent"])
        contrast(css.getPropertyValue(key),background,4.5,key);
      // Probe actual transforms in seek order. Offline render workers can revisit any frame.
      for (const aperture of document.querySelectorAll(".aperture")) {
        const scene = aperture.closest(".scene");
        const [a,b] = spans[Number(scene.id.slice(5))];
        const video = aperture.querySelector("video");
        const hold = Number(video?.dataset.holdFrom);
        if (video && !Number.isFinite(hold)) continue;
        const start = video ? a + hold*1000 : a;
        const box = aperture.querySelector(".focus-box");
        const scale = u => {
          window.__timelines.main.seek((start+u*(b-start))/1000);
          return aperture.getBoundingClientRect().width / aperture.parentElement.getBoundingClientRect().width;
        };
        const first = scale(0), middle = scale(.5), last = scale(.97);
        if (box && Number(getComputedStyle(box).opacity) < .99)
          errors.add("聚焦框未显现 "+scene.id);
        const fullFrame = box && Number(aperture.dataset.zoom) <= 1.0001;
        if (Math.abs(first-1) > .001 || (!fullFrame && !(first < middle && middle < last)) ||
            Math.abs(scale(.5)-middle) > .0001)
          errors.add("单向推镜或回跳校验失败 "+scene.id);
      }
      for (const {ms, word, start, end, layout, ending=false} of samples) {
        window.__timelines.main.seek(ms / 1000);
        const reference = document.querySelector("#reference");
        if (Boolean(reference && getComputedStyle(reference).visibility === "visible") !== ending ||
            (ending && (document.querySelector("#captions .word") ||
              [...document.querySelectorAll(".scene,header,#progress")].some(
                node => getComputedStyle(node).visibility === "visible"))))
          errors.add("参考尾帧起止或字幕异常 "+ms+"ms");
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
        const media = document.querySelector(".showcase.active .media,.cover .media");
        const stage = media?.getBoundingClientRect();
        if (stage) {
          const picture = media.querySelector("img,video");
          const w = picture.videoWidth || picture.naturalWidth;
          const h = picture.videoHeight || picture.naturalHeight;
          const safe = document.getElementById("safe").getBoundingClientRect();
          const fit = media.dataset.fit || "contain";
          const scale = (fit === "cover" ? Math.max : Math.min)(stage.width / w, stage.height / h);
          const offCenter = w === h && Math.abs(stage.left + stage.right - safe.left - safe.right) > 2;
          const tooSmall = w * innerHeight === h * innerWidth &&
            (innerWidth > innerHeight ? w * scale < safe.width / 2 : h * scale < safe.height / 2);
          if (!["contain","cover"].includes(fit) || getComputedStyle(picture).objectFit !== fit ||
              (innerHeight > innerWidth && !media.closest(".cover") && Math.abs(stage.width-safe.width)>2) ||
              (!media.closest(".cover") && (offCenter || tooSmall)))
            errors.add("素材构图过小、裁切或方图未居中 "+picture.getAttribute("src"));
          for (const focus of media.querySelectorAll(".focus-box,.focus-box b")) {
            const r = focus.getBoundingClientRect();
            if (r.left < stage.left-1 || r.right > stage.right+1 ||
                r.top < stage.top-1 || r.bottom > stage.bottom+1)
              errors.add("聚焦标注超出素材舞台 "+focus.textContent);
          }
        }
        const nodes = document.querySelectorAll(
          "header span,h1,.number,.note,.note span,.credit,.metric small,.metric strong,.word,svg text,.media,#reference h2,#reference p"
        );
        for (const node of nodes) {
          if (getComputedStyle(node).visibility !== "visible") continue;
          if (node.matches("h1,.word,.byline,.subject,.credit,.note span")) {
            const style = getComputedStyle(node);
            contrast(style.color,style.backgroundColor === "rgba(0, 0, 0, 0)" ?
              background : style.backgroundColor, 4.5, node.className || node.tagName);
          }
          const r = node.getBoundingClientRect();
          if (r.width && (r.left < bounds.l-1 || r.top < bounds.t-1 ||
              r.right > innerWidth-bounds.r+1 || r.bottom > innerHeight-bounds.b+1)) {
            errors.add("文字或素材超出平台安全区 "+node.textContent);
          }
          if (stage && !node.matches(".media") && r.width && r.left < stage.right - 1 &&
              r.right > stage.left + 1 && r.top < stage.bottom - 1 && r.bottom > stage.top + 1)
            errors.add("素材与文字重叠 "+node.textContent);
        }
      }
      for (const img of document.images) if (!img.naturalWidth) errors.add("图片加载失败 "+img.src);
      for (const video of document.querySelectorAll(".media video")) {
        const rate = Number(video.dataset.playbackRate || 1);
        const hold = Number(video.dataset.holdFrom);
        if (video.hasAttribute("data-hold-from") &&
            (video.loop || rate !== 1 || !(hold > 0 && hold < Number(video.dataset.duration))))
          errors.add("末帧停驻参数异常 "+video.id);
        if (!video.videoWidth || !Number.isFinite(video.duration))
          errors.add("视频加载失败 "+video.id);
        if (!video.muted || (!video.loop && video.duration + .001 < Number(video.dataset.duration)*rate))
          errors.add("视频未静音或时长不足 "+video.id);
      }
      return [...errors];
    }, {bounds,spans,samples:index === 0 ? checks : [{ms:1500}]});
    await page.close();
    if (errors.length || failures.length) throw Error([...errors,...failures].slice(0,8).join("\n"));
  }
} finally {
  await browser.close();
}
