import { $ } from './utils.js';
import { state } from './state.js';
import { loadProjects } from './projects.js';
import { loadModels } from './models.js';
import { loadAnnProject } from './annotate.js';
import { syncTrain } from './train.js';

export async function init() {
  await loadProjects();
  loadAnnProject();
  await loadModels();
  const src = await (await fetch('/api/live/sources')).json();
  state.cameras = src.cameras || {};
  const sel = $('#lv-source');
  sel.innerHTML = src.sources.map(s => `<option value="${s}">${s==='realsense'?'RealSense 相机':'摄像头 webcam'}</option>`).join('');
  fillCameraSelect();
  syncTrain();
}

function fillCameraSelect() {
  const src = $('#lv-source').value;
  const list = (state.cameras && state.cameras[src]) || [];
  const sel = $('#lv-camera');
  if (!list.length) { sel.innerHTML = '<option value="">自动</option>'; return; }
  sel.innerHTML = list.map(c => {
    const short = (c.id && c.id.length > 6) ? '…' + c.id.slice(-4) : '';
    return `<option value="${c.id}">${c.name}${short}</option>`;
  }).join('');
}
$('#lv-source').onchange = fillCameraSelect;
