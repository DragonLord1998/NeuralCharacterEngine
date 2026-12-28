// Files come although the server is busy now and then: node tests/load.mjs
import { createServer } from 'node:http';
import { load } from '../js/load.js';

const asked = {},
  whole = Buffer.alloc(300000, 7);
const server = createServer((question, answer) => {
  const name = question.url.slice(1),
    k = (asked[name] = (asked[name] || 0) + 1);
  if (name === 'gone') answer.writeHead(404).end();
  else if (name === 'always') answer.writeHead(503).end();
  else if (name === 'busy' && k < 3) answer.writeHead(k === 1 ? 503 : 429).end();
  else if (name === 'broken' && k < 2) {
    answer.writeHead(200, { 'content-length': whole.length });
    answer.write(whole.subarray(0, 100000), () => setTimeout(() => answer.destroy(), 50));
  } else if (name === 'silent' && k < 2) question.socket.destroy();
  else answer.writeHead(200).end(whole);
});
await new Promise((go) => server.listen(0, '127.0.0.1', go));
const at = (name) => `http://127.0.0.1:${server.address().port}/${name}`;
let bad = 0;
async function check(name, times, seconds, status) {
  const began = performance.now();
  let there = 0,
    said = null,
    right = false;
  try {
    const bytes = await load(at(name), { part: (n) => (there += n) });
    right = status === undefined && there === whole.length && whole.equals(bytes);
  } catch (e) {
    said = e.status;
    right = said === status;
  }
  const took = (performance.now() - began) / 1000;
  const good = right && asked[name] === times && Math.abs(took - seconds) < 0.4;
  if (!good) bad++;
  console.log(
    `${good ? 'ok ' : 'BAD'} ${name.padEnd(7)} asked ${asked[name]} times in ${took.toFixed(1)} s${said === null ? '' : `, then given up with ${said}`}`,
  );
}
await Promise.all([
  check('there', 1, 0),
  check('busy', 3, 2),
  check('silent', 2, 0.5),
  check('broken', 2, 0.55),
  check('gone', 1, 0, 404),
  check('always', 4, 6, 503),
]);
server.close();
server.closeAllConnections();
process.exit(bad ? 1 : 0);
