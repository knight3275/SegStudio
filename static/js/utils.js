export const $ = s => document.querySelector(s);
export const qs = (o={}) => Object.entries(o).filter(([,v]) => v!=='' && v!=null)
  .map(([k,v]) => `${k}=${encodeURIComponent(v)}`).join('&');
export const esc = s => String(s ?? '').replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

