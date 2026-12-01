import { $, qs } from './utils.js';
import { state } from './state.js';

// ---------- 实时测试 ----------
$('#lv-start').onclick = () => {
  const model = $('#lv-model').value;
  if (!model) { alert('请选择模型 .pt'); return; }
  const params = qs({ model, source: $('#lv-source').value, camera: $('#lv-camera').value,
    conf: $('#lv-conf-th').value, imgsz: $('#lv-imgsz').value, device: $('#lv-device').value });
  $('#lv-box').innerHTML = `<img src="/api/live/stream?${params}">`;
  state.lv.streaming = true;
  clearInterval(state.lv.timer);
  state.lv.timer = setInterval(async () => {
    const s = await (await fetch('/api/live/status')).json();
    const st = s.stats || {};
    $('#lv-fps').textContent = st.fps ?? '—';
    $('#lv-lat').textContent = st.latency_ms ?? '—';
    $('#lv-n').textContent = st.n ?? '—';
    $('#lv-conf-max').textContent = st.conf ?? '—';
    $('#lv-err').textContent = st.error || (s.running ? '运行中' : '未运行');
  }, 800);
};
$('#lv-stop').onclick = () => {
  fetch('/api/live/stop', { method: 'POST' });
  $('#lv-box').innerHTML = '已停止，点击「开始」重新加载';
  state.lv.streaming = false; clearInterval(state.lv.timer);
};
