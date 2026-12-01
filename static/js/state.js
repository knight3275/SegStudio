export const state = {
  projects: [], models: [],
  ann: { project: null, split: 'all', pending: false, offset: 0, limit: 100, total: 0, view: 'grid',
         imgToken: 0, labelToken: 0,
         navGrid: { kind: 'grid', items: [], index: -1, offset: 0, limit: 100, total: 0 },
         navLabels: { kind: 'labels', items: [], index: -1, offset: 0, limit: 100, total: 0 },
         lbl: { offset: 0, limit: 100, total: 0, class: '', state: 'all', sort: 'name', q: '' } },
  ed: { project: null, rel: null, img: null, shapes: [], classes: [],
        scaleDown: 1, mode: 'select', selected: null, activeVertex: null,
        hoverVertex: null, draft: [], undo: [], width: 0, height: 0, token: 0,
        nav: null, session: 0, pageReq: 0 },
  tr: { timer: null },
  cv: { timer: null, shown: 0 },
  ai: { timer: null, shown: 0 },
  manage: { on: false, selected: new Set() },
  lv: { timer: null, streaming: false },
};
export function proj(id) { return state.projects.find(p => p.id === id); }
