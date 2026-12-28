// 考题页面共用的时间线。地址末尾带 #start=<毫秒时刻> 时到点自动开始（record.py 用），不带时按空格开始。
// at(秒, 做什么)；show(秒, id) 在那一秒换到另一屏（.scene）。开始前停在第 0 秒的样子。
const steps = [];
const $ = id => document.getElementById(id);
const at = (t, fn) => steps.push([t, fn]);
const show = (t, id) => at(t, () => document.querySelectorAll(".scene").forEach(s => s.classList.toggle("on", s.id === id)));
const say = (id, text) => { $(id).textContent = text; };

function begin(ms) {
  steps.sort((a, b) => a[0] - b[0]);
  const tick = () => {
    const t = (Date.now() - ms) / 1000;
    while (steps.length && steps[0][0] <= t) steps.shift()[1]();
    if (steps.length) requestAnimationFrame(tick);
  };
  tick();
}

addEventListener("load", () => {
  while (steps.length && steps[0][0] === 0) steps.shift()[1]();
  const start = /start=(\d+)/.exec(location.hash);
  if (start) begin(+start[1]);
  else addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); begin(Date.now()); } }, { once: true });
});

// 视频：一段接一段地放。list = [[文件名, 从第几秒放, 放几秒], ...]，文件放在 eval/videos/（不进仓库）
function playlist(list) {
  let t = 0;
  list.forEach(([file, from, seconds], i) => {
    const v = document.createElement("video");
    v.src = "../videos/" + encodeURIComponent(file) + "#t=" + from;
    v.muted = true; v.preload = "auto"; v.className = "scene"; v.id = "v" + i;
    document.body.append(v);
    show(t, v.id);
    at(t + 0.001, () => v.play());
    at(t + seconds, () => v.pause());
    t += seconds;
  });
}
