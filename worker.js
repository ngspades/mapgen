// The generator's site, the part that works: the Python generator itself
// (src/mapgen, zipped by scripts/build_site.py) run by Pyodide in this
// worker, so the page stays alive while a map is made.
//
//   page -> worker   {type: 'generate', size, seed, theme, height}
//   worker -> page   {type: 'boot', step: 'runtime'|'numpy'|'generator'}   while it starts
//                    {type: 'ready', ms}
//                    {type: 'log', text}                                   a line of the generator
//                    {type: 'done', name, seed, meta, toml, faces, vxl, ms, heap}
//                    {type: 'error', text}
//   page -> worker   {type: 'ngmap', id, vxl, size, depth, quality}      encode a VXL as .ngmap
//   worker -> page   {type: 'ngmap', id, ngmap | error}
//                    (the encoder is the game's own codec, ngmap.wasm, built by scripts/build_ngmap_wasm.sh)
const BUILD = '46479bbc10';
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.0/full/';
importScripts(PYODIDE + 'pyodide.js');

let py = null;

async function boot() {
  const t0 = performance.now();
  postMessage({type: 'boot', step: 'runtime'});
  py = await loadPyodide({indexURL: PYODIDE});
  postMessage({type: 'boot', step: 'numpy'});
  await py.loadPackage('numpy');
  postMessage({type: 'boot', step: 'generator'});
  const res = await fetch('mapgen.zip?v=' + BUILD);
  if (!res.ok) throw new Error('mapgen.zip: HTTP ' + res.status);
  py.unpackArchive(await res.arrayBuffer(), 'zip', {extractDir: '/lib'});
  py.globals.set('js_log', text => postMessage({type: 'log', text: String(text)}));
  py.runPython(`
import json, os, sys
sys.path.insert(0, '/lib')
from mapgen import export

def site_make(size, seed, theme, height):
    r = export.make(int(size), int(seed), theme, log=js_log, height=int(height))
    os.makedirs('/out', exist_ok=True)
    with open('/out/faces.bin', 'wb') as f:
        f.write(r['faces'])
    with open('/out/map.vxl', 'wb') as f:
        f.write(r['vxl'])
    return json.dumps(dict(name=r['name'], seed=r['seed'], meta=r['meta'], toml=r['toml']))
`);
  postMessage({type: 'ready', ms: Math.round(performance.now() - t0)});
}

const booting = boot().catch(e => { postMessage({type: 'error', text: 'Could not start the generator: ' + (e.message || e)}); throw e; });

let codec = null;
async function encodeNgmap(m) {
  try {
    if (!codec) {
      importScripts('ngmap.js?v=' + BUILD);
      codec = NgmapModule({locateFile: f => f + '?v=' + BUILD});
    }
    const M = await codec;
    const src = new Uint8Array(m.vxl);
    const ptr = M._malloc(src.length), outp = M._malloc(8);
    M.HEAPU8.set(src, ptr);
    const err = M._ngmap_encode(ptr, src.length, m.size, m.size, m.depth, m.quality, outp, outp + 4);
    M._free(ptr);
    if (err) { M._free(outp); throw new Error(M.UTF8ToString(M._ngmap_strerror(err))); }
    const at = M.getValue(outp, 'i32') >>> 0, n = M.getValue(outp + 4, 'i32') >>> 0;
    const out = M.HEAPU8.slice(at, at + n);          // a copy: the wasm memory stays here
    M._free(at); M._free(outp);
    postMessage({type: 'ngmap', id: m.id, ngmap: out.buffer}, [out.buffer]);
  } catch (e) {
    postMessage({type: 'ngmap', id: m.id, error: String(e.message || e)});
  }
}

onmessage = async ev => {
  const m = ev.data;
  if (m.type === 'ngmap') return encodeNgmap(m);
  if (m.type !== 'generate') return;
  try { await booting; } catch (e) { return; }
  const t0 = performance.now();
  try {
    const make = py.globals.get('site_make');
    const out = JSON.parse(make(m.size, m.seed, m.theme, m.height));
    make.destroy();
    // FS.readFile hands back a copy, so its buffer can be given away
    const faces = py.FS.readFile('/out/faces.bin'), vxl = py.FS.readFile('/out/map.vxl');
    py.FS.unlink('/out/faces.bin'); py.FS.unlink('/out/map.vxl');
    postMessage({type: 'done', name: out.name, seed: out.seed, meta: out.meta, toml: out.toml, faces: faces.buffer, vxl: vxl.buffer,
                 ms: Math.round(performance.now() - t0), heap: py._module.HEAPU8.length}, [faces.buffer, vxl.buffer]);
  } catch (e) {
    const text = String(e.message || e);
    // the last line of a Python traceback is the error itself
    const last = text.trim().split('\n').pop();
    const oom = /memory|Aborted|RangeError|allocation/i.test(text);
    postMessage({type: 'error', text: /no seed gave an acceptable world/.test(text) ? 'NO_SEED' : oom ? 'MEMORY' : last});
  }
};
