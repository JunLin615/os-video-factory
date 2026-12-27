const tracks = Array.from(document.querySelectorAll(".scene")).map(node => ({
  node, paths:node.querySelectorAll(".draw,.bar"), beats:node.querySelectorAll(".pulse"),
  waves:node.querySelectorAll(".wave"),
  reveal:node.querySelectorAll(".reveal"), metrics:node.querySelectorAll(".metric"),
  showcase:node.classList.contains("showcase"), aperture:node.querySelector(".aperture"),
  focus:node.querySelector(".focus-box"),
  hold:Number(node.querySelector("video")?.dataset.holdFrom)
}));
const fills = [...document.querySelectorAll("#progress b")];
const captions = document.getElementById("captions");
const reference = document.getElementById("reference");
const clamp = x => Math.max(0,Math.min(1,x));
const ease = x => 1 - (1-clamp(x))**3;
let shown, tokens = [];
function subtitle(ms) {
  const page = pages.find(p => ms >= p.start && ms < p.end);
  if (page !== shown) {
    captions.replaceChildren();
    tokens = [];
    shown = page;
    if (page) for (const row of page.rows) {
      const line = document.createElement("div");
      line.className = "line";
      for (const [text,start,end] of row) {
        const span = document.createElement("span");
        span.textContent = text;
        span.dataset.onset = start;
        span.className = page.pause_after.includes(end) ? "word pause" : "word";
        line.appendChild(span);
        tokens.push({span,start,end});
      }
      captions.firstChild || captions.appendChild(document.createElement("div"));
      captions.firstChild.appendChild(line);
      fit(line, captions.clientWidth * .96);
    }
  }
  for (const {span,start,end} of tokens) {
    const live = ms >= start && ms < end;
    span.classList.toggle("live",live);
    const scale = live ? 1 + .055 * Math.sin(Math.PI*(ms-start)/(end-start)) : 1;
    span.style.transform = "scale("+scale+")";
  }
}
function fit(el,width) {
  el.style.fontSize = "";
  const current = parseFloat(getComputedStyle(el).fontSize);
  if (width > 0 && el.scrollWidth > width)
    el.style.fontSize = Math.floor(current * width / el.scrollWidth) + "px";
}
// Coordinates refer to the image pixels, excluding any object-fit letterbox.
function frameFocus(aperture,box) {
  const img = aperture.querySelector("img");
  if (!img.naturalWidth) return;
  const [x,y,w,h] = box.dataset.box.split(",").map(Number);
  const W = aperture.clientWidth, H = aperture.clientHeight;
  const fitScale = (getComputedStyle(img).objectFit === "cover" ? Math.max : Math.min)(W/img.naturalWidth,H/img.naturalHeight);
  const iw = img.naturalWidth*fitScale, ih = img.naturalHeight*fitScale;
  const left = (W-iw)/2+x*iw, top = (H-ih)/2+y*ih;
  const bw = w*iw, bh = h*ih;
  Object.assign(box.style,{left:left+"px",top:top+"px",width:bw+"px",height:bh+"px"});
  const zoom = Math.min(1.22,W/bw,H/bh);
  aperture.dataset.zoom = zoom;
  // Anchor the zoom in the box, limiting translation so all four edges stay visible.
  const origin = (start,size,limit) => zoom <= 1 ? limit/2 :
    Math.max(start+size-(limit-start-size)/(zoom-1),
      Math.min(start*zoom/(zoom-1), start+size/2));
  const ox = origin(left,bw,W), oy = origin(top,bh,H);
  aperture.style.transformOrigin = ox+"px "+oy+"px";
  const label = box.firstElementChild;
  if (label) {
    fit(label,W/zoom-32);
    const minX = ox*(1-1/zoom)+6, minY = oy*(1-1/zoom)+6;
    const lx = Math.max(minX,Math.min(left,minX+W/zoom-label.offsetWidth-12));
    const gap = parseFloat(getComputedStyle(label).getPropertyValue("--focus-gap"));
    const above = top-label.offsetHeight-gap, below = top+bh+gap;
    const ly = above >= minY ? above :
      below+label.offsetHeight <= minY+H/zoom-12 ? below : minY;
    label.style.left = (lx-left-box.clientLeft)+"px";
    label.style.top = (ly-top-box.clientTop)+"px";
  }
}
function pushIn(track,t,span) {
  const {aperture,focus,hold} = track;
  if (!aperture) return;
  const still = aperture.dataset.kind === "image";
  if (!still && !Number.isFinite(hold)) return;
  const start = still ? 0 : hold;
  const u = clamp((t-start)/(span-start));
  const smooth = u*u*(3-2*u);
  const zoom = focus ? Number(aperture.dataset.zoom || 1) : still ? 1.035 : 1.024;
  aperture.style.transform = "scale("+(1+(zoom-1)*smooth)+")";
  if (focus) focus.style.opacity = ease((u-.05)/.34);
}
function layout() {
  if (reference) {
    reference.style.fontSize = "";
    const body = reference.firstElementChild;
    while (body.offsetHeight > reference.clientHeight*.9 && parseFloat(getComputedStyle(reference).fontSize) > 12)
      reference.style.fontSize = (parseFloat(getComputedStyle(reference).fontSize)-1)+"px";
  }
  const subject = document.querySelector(".subject");
  fit(subject,subject.parentElement.clientWidth - subject.previousElementSibling.offsetWidth - 26);
  for (const {node,showcase,aperture,focus} of tracks) {
    const side = showcase && node.closest(".landscape");
    if (side) {
      const media = aperture.firstElementChild;
      const width = media.videoWidth || media.naturalWidth;
      const height = media.videoHeight || media.naturalHeight;
      if (width && height) node.classList.toggle("square",width === height);
    }
    const title = node.querySelector("h1");
    if (focus) frameFocus(aperture,focus);
    const num = node.querySelector(".number");
    fit(title,title.parentElement.clientWidth - (num && !side ? num.offsetWidth + 28 : 0));
    const note = node.querySelector(".note");
    if (showcase) {
      fit(note.lastElementChild,note.clientWidth * (side ? .99 : .55));
      fit(note.firstElementChild,note.clientWidth - (side ? 4 : note.lastElementChild.offsetWidth + 22));
    } else fit(note,node.clientWidth - 4);
    for (const label of node.querySelectorAll(".metric > *")) {
      const card = label.parentElement;
      const width = card.clientWidth - parseFloat(getComputedStyle(card).paddingLeft)*2 - 4;
      fit(label,showcase ? (width - 12) * (label.tagName === "SMALL" ? .44 : .56) : width);
    }
  }
  if (captions) for (const line of captions.querySelectorAll(".line")) fit(line,captions.clientWidth * .96);
}
function paint(seconds) {
  const ms = isCover ? 1500 : Math.round(seconds * 1e6) / 1000;
  const ending = reference && ms >= Number(reference.dataset.onset);
  if (reference) reference.parentElement.classList.toggle("ending",ending);
  for (const [i,track] of tracks.entries()) {
    const [start,end] = times[i];
    const active = isCover || (!ending && start <= ms && (ms < end || i === tracks.length-1));
    track.node.style.visibility = active ? "visible" : "hidden";
    if (track.showcase) track.node.classList.toggle("active",active);
    const progress = clamp((ms-start)/(end-start));
    if (fills[i]) fills[i].style.transform = "scaleX("+progress+")";
    if (!active) continue;
    const t = isCover ? 3 : (ms-start)/1000;
    pushIn(track,t,(end-start)/1000);
    track.paths.forEach((path,j) => {
      path.style.strokeDasharray = "1";
      path.style.strokeDashoffset = 1 - ease(.08+(t-j*.009)/1.32);
    });
    track.beats.forEach(el => el.style.opacity = .78+.22*Math.cos(t*4.7));
    track.waves.forEach(el => {
      el.style.opacity = isCover ? 0 : ease((t-.85)/.6);
      el.style.strokeDashoffset = -t*.52;
    });
    track.reveal.forEach(el => el.style.opacity = ease((t-.38)/.38));
    track.metrics.forEach((el,j) => {
      const k = ease((t-.04*j)/.44);
      el.style.transform = "translateY("+(1-k)*14+"px)";
      el.style.opacity = .55+.45*k;
    });
  }
  if (captions) subtitle(ms);
}
// A property setter runs even on suppressed GSAP seeks (unlike onUpdate callbacks).
const clock = { get seconds() { return 0; }, set seconds(value) { paint(value); } };
const tl = gsap.timeline({paused:true});
tl.to(clock,{seconds:duration,duration:duration,ease:"none"},0);
window.__timelines = window.__timelines || {};
window.__timelines["main"] = tl;
paint(0);
layout();
document.fonts.ready.then(layout);
window.addEventListener("load",layout,{once:true});
