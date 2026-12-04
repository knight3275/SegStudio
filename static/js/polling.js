// 共享任务轮询：启动/停止、在途请求去重、过期响应判断和异常兜底。
export function createPoller({ onTick, interval = 1000, immediate = true, onError = null }) {
  let timer = null;
  let generation = 0;
  let pendingGen = null;   // 同一代只允许一个在途请求；新一代不被旧请求阻塞

  async function run(gen) {
    if (gen !== generation || pendingGen === gen) return;
    pendingGen = gen;
    try {
      await onTick({ isCurrent: () => gen === generation });
    } catch (e) {
      if (gen === generation && onError) onError(e);
    } finally {
      if (pendingGen === gen) pendingGen = null;
    }
  }

  function stop() {
    generation += 1;
    if (timer !== null) clearInterval(timer);
    timer = null;
  }

  function start() {
    stop();
    const gen = ++generation;
    timer = setInterval(() => run(gen), interval);
    if (immediate) run(gen);
  }

  return {
    start,
    stop,
    get active() { return timer !== null; },
  };
}
