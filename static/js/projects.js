import { $ } from './utils.js';
import { state } from './state.js';

export async function loadProjects(selectId) {
  const pj = await (await fetch('/api/projects')).json();
  state.projects = pj.projects;
  fillProjectSelects();
  if (selectId && state.projects.some(p => p.id === selectId)) {
    $('#ann-project').value = selectId;
  }
  return state.projects;
}

function fillProjectSelects() {
  const a = $('#ann-project').value, t = $('#tr-project').value;
  const html = state.projects.map(p => `<option value="${p.id}">${p.name}（${p.task}·${p.format}）</option>`).join('');
  $('#ann-project').innerHTML = html;
  $('#tr-project').innerHTML = html;
  if (a && state.projects.some(p => p.id === a)) $('#ann-project').value = a;
  if (t && state.projects.some(p => p.id === t)) $('#tr-project').value = t;
}
