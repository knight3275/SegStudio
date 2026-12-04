import { $, qs } from './utils.js';
import { state } from './state.js';
import { createPoller } from './polling.js';

// ---------- 实时测试 ----------
const IMG_RE = /\.(jpe?g|png|bmp|webp|tiff?)$/i;
let imageUrl = null;
let liveRun = 0;            // 每次启动/停止递增；异步返回后必须仍属于当前运行
let liveSeenRunning = false; // 本次运行是否真正进入过 running，用于区分“启动中”和“已结束”

function setLiveStats(st) {
  $('#lv-fps').textContent = st.fps ?? '—';
  $('#lv-lat').textContent = st.latency_ms ?? '—';
  $('#lv-n').textContent = st.n ?? '—';
  $('#lv-conf-max').textContent = st.conf ?? '—';
}

async function liveTick({ isCurrent }) {
  let s;
  try {
    s = await (await fetch('/api/live/status')).json();
  } catch (e) { return; }
  if (!isCurrent()) return;
  const st = s.stats || {};
  setLiveStats(st);
  $('#lv-err').textContent = st.error || (s.running ? '运行中' : '未运行');
  if (s.running) liveSeenRunning = true;
  else if (liveSeenRunning) livePoller.stop();   // 只有运行过再结束才停止，避免启动瞬间误停
}

const livePoller = createPoller({ interval: 800, onTick: liveTick });

$('#lv-start').onclick = async () => {
  const model = $('#lv-model').value;
  if (!model) { alert('请选择模型 .pt'); return; }
  const source = $('#lv-source').value;
  const file = $('#lv-file').value.trim();
  if (source === 'file' && !file) { alert('请选择图片或视频文件'); return; }
  const params = qs({
    model, source,
    camera: source === 'file' ? '' : $('#lv-camera').value,
    path: source === 'file' ? file : '',
    loop: $('#lv-loop').checked ? 1 : 0,
    conf: $('#lv-conf-th').value, imgsz: $('#lv-imgsz').value, device: $('#lv-device').value });
  const box = $('#lv-box');
  const run = ++liveRun;
  liveSeenRunning = false;
  livePoller.stop();
  state.lv.streaming = true;

  // 图片：走一次性接口，直接拿带标注的 JPEG。
  // MJPEG 的单帧在部分浏览器里要等到下一段 boundary 才提交，容易显示成黑屏。
  if (source === 'file' && IMG_RE.test(file)) {
    box.textContent = '正在检测…';
    try {
      await fetch('/api/live/stop', { method: 'POST' });   // 停掉上一路相机/视频
      if (run !== liveRun) return;
      const r = await fetch(`/api/live/image?${params}`);
      if (run !== liveRun) return;
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        if (run !== liveRun) return;
        box.textContent = d.error || '检测失败';
        $('#lv-err').textContent = d.error || '检测失败';
        state.lv.streaming = false;
        return;
      }
      const blob = await r.blob();
      if (run !== liveRun) return;
      if (imageUrl) URL.revokeObjectURL(imageUrl);
      imageUrl = URL.createObjectURL(blob);
      const img = new Image();
      img.src = imageUrl;
      box.innerHTML = '';
      box.appendChild(img);
      setLiveStats(JSON.parse(decodeURIComponent(
        r.headers.get('X-Live-Stats') || '%7B%7D')));
      $('#lv-err').textContent = '图片检测完成';
    } catch (e) {
      if (run !== liveRun) return;
      box.textContent = '检测失败: ' + e.message;
      $('#lv-err').textContent = '检测失败: ' + e.message;
      state.lv.streaming = false;
    }
    return;
  }

  box.innerHTML = '';
  const img = new Image();
  img.onerror = () => {
    if (run === liveRun) {
      box.textContent = '加载失败：请检查文件路径、模型是否可加载，或查看下方状态';
    }
  };
  img.src = `/api/live/stream?${params}`;
  box.appendChild(img);
  livePoller.start();
};
$('#lv-stop').onclick = async () => {
  const run = ++liveRun;
  liveSeenRunning = false;
  livePoller.stop();
  state.lv.streaming = false;
  if (imageUrl) { URL.revokeObjectURL(imageUrl); imageUrl = null; }
  let ok = false, data = {};
  try {
    const r = await fetch('/api/live/stop', { method: 'POST' });
    ok = r.ok;
    data = await r.json();
  } catch (e) {
    data = { error: e.message };
  }
  if (run !== liveRun) return;   // 停止期间又启动了新任务，不覆盖新界面
  if (data.stopped === false) {
    $('#lv-box').innerHTML = '正在停止旧推理线程…';
    $('#lv-err').textContent = '旧推理线程仍在退出，请稍后再试';
  } else if (ok) {
    $('#lv-box').innerHTML = '已停止，点击「开始」重新加载';
    $('#lv-err').textContent = '已停止';
  } else {
    $('#lv-box').innerHTML = '停止失败，请重试';
    $('#lv-err').textContent = data.error || '停止失败';
  }
};
