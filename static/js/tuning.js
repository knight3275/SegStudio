// Recommendation helpers contain no DOM or network side effects.
export function parseExtra(text) {
  const value = text.trim() ? JSON.parse(text) : {};
  if (!value || Array.isArray(value) || typeof value !== 'object') {
    throw new Error('高级参数必须是 JSON 对象');
  }
  return value;
}

export function mergeTunedExtra(extra, params, additions = {}) {
  const merged = { ...extra, ...additions };
  // Controls now represent these keys; eliminate stale overrides of their values.
  for (const key of Object.keys(params)) delete merged[key];
  return merged;
}

export function setTunedValue(el, value) {
  const text = String(value);
  if (el.tagName === 'SELECT' && !Array.from(el.options).some(o => o.value === text)) {
    el.add(new Option(text, text));
  }
  el.value = text;
}
