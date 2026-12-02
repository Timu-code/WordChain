// 브라우저 버전(서버 없음): 게임 코드(src/*.py)를 브라우저 안의 Python(Pyodide)으로 실행한다.
// 화면(index.html)과 따로 도는 작업 공간(Web Worker)이라 최적해 판정이 길어져도 화면이 멈추지 않는다.
// 받을 파일 목록은 py/manifest.json(src/build_site.py가 만듦)에 있다.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/";
importScripts(PYODIDE + "pyodide.js");

let py, manifest, handler;
const have = new Set();

async function fetchTo(rel) {
  if (have.has(rel)) return;
  const r = await fetch("py/" + rel);
  if (!r.ok) throw new Error(`파일을 받지 못했습니다: ${rel}`);
  const path = "/app/" + rel;
  py.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
  py.FS.writeFile(path, new Uint8Array(await r.arrayBuffer()));
  have.add(rel);
}

const ready = (async () => {
  postMessage({progress: "Python 실행 환경을 받는 중"});
  manifest = await (await fetch("py/manifest.json")).json();
  py = await loadPyodide({indexURL: PYODIDE});
  postMessage({progress: "numpy를 받는 중"});
  await py.loadPackage("numpy");
  postMessage({progress: "게임 코드를 받는 중"});
  await Promise.all(manifest.common.map(fetchTo));
  py.runPython("import sys; sys.path.insert(0, '/app/src'); import web_api; handler = web_api.StaticHandler()");
  handler = py.globals.get("handler");
  postMessage({progress: null});
})();

onmessage = async e => {
  const {id, path, body} = e.data;
  try {
    await ready;
    if (path === "/api/new") {   // 고른 단어 목록의 단어·모델 파일은 처음 고를 때 받는다
      const files = manifest.presets[body.preset];
      if (files) {
        if (files.some(f => !have.has(f))) postMessage({progress: "AI 모델을 받는 중"});
        await Promise.all(files.map(fetchTo));
        postMessage({progress: null});
      }
    }
    const out = JSON.parse(handler.handle(path, JSON.stringify(body ?? null)));
    postMessage({id, status: out.status, data: out.data});
  } catch (err) {
    postMessage({id, status: 500, data: {error: "브라우저에서 게임을 실행하지 못했습니다. 페이지를 새로 고쳐 주세요. (" + err.message + ")"}});
  }
};
