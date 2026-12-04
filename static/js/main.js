import { $ } from './utils.js';
import { state } from './state.js';
import { loadModels } from './models.js';
import { syncTrain } from './train.js';
import { init } from './init.js';
import './annotate.js';
import './editor.js';
import './train.js';
import './live.js';
import './data.js';

document.querySelectorAll('nav button').forEach(b => b.onclick = () => {
  document.querySelectorAll('nav button').forEach(x => x.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  $('#tab-' + b.dataset.tab).classList.add('active');
  if (b.dataset.tab === 'live' && !state.lv.streaming) {
    $('#lv-box').innerHTML = '点击「开始」加载实时画面';
  }
  if (b.dataset.tab === 'train') { syncTrain(); loadModels(); }
});

init();
