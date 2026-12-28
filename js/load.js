// A file, as bytes. A server that is busy (429 or 5xx), or from which nothing or only a part arrives, is asked again up to three times;
// one that says no, for example 404, is believed at once.
const WAITS = [500, 1500, 4000]; // milliseconds

/** status: what the server said, 0 if there was no answer */
export class NotLoaded extends Error {
  constructor(url, status) {
    super(`${url}: ${status || 'no answer'}`);
    this.status = status;
  }
}

/** part(n): n more bytes are there; below 0 if they have to come once more. The rest is for `fetch` */
export async function load(url, { part = () => {}, ...how } = {}) {
  for (let k = 0; ; k++) {
    const parts = [];
    let status = 0;
    try {
      const answer = await fetch(url, how);
      if (answer.ok) {
        for await (const some of pieces(answer)) (parts.push(some), part(some.length));
        return new Uint8Array(await new Blob(parts).arrayBuffer());
      }
      status = answer.status;
    } catch {
      part(-parts.reduce((n, some) => n + some.length, 0));
    }
    if (k === WAITS.length || (status && status !== 429 && status < 500)) throw new NotLoaded(url, status);
    await new Promise((go) => setTimeout(go, WAITS[k]));
  }
}
async function* pieces({ body }) {
  for (const reader = body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) return;
    yield value;
  }
}
