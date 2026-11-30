export function randomStream(seed) {
  let state = seed >>> 0;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  };
}

export function chooseAction(probs, retained, random) {
  let total = 0;
  for (let index = 0; index < retained.length; index++) {
    if (retained[index]) total += probs[index];
  }
  if (!(total > 0 && Number.isFinite(total))) throw new Error('Invalid deletion probabilities.');
  const threshold = random() * total;
  let cumulative = 0;
  for (let index = 0; index < retained.length; index++) {
    if (!retained[index]) continue;
    cumulative += probs[index];
    if (cumulative > threshold) return index;
  }
  throw new Error('The deletion model produced no valid action.');
}

export function reconstructionInputs(rows, order, start, stop, quarters) {
  const count = stop - start;
  const width = order.length - start;
  const context = new BigInt64Array(count * width * 7);
  const valid = new Uint8Array(count * width);
  const target = new BigInt64Array(count * 4);
  for (let i = 0; i < count; i++) {
    const step = start + i;
    const remaining = order.slice(step + 1).sort((a, b) => a - b);
    const anchor = [...rows[remaining[0]]];
    const removed = rows[order[step]];
    const delta = removed[0] - anchor[0];
    const coarse = Math.floor(delta / 480);
    const fine = delta - 480 * coarse;
    anchor[1] = 315;
    anchor[2] = 0;
    const contextRows = [anchor, ...remaining.map((index) => rows[index])];
    context.set(BigInt64Array.from(contextRows.flat(), BigInt), i * width * 7);
    valid.fill(1, i * width, i * width + contextRows.length);
    target.set(BigInt64Array.from([coarse + quarters, fine, removed[1], removed[2] - 1], BigInt), i * 4);
  }
  return { count, width, context, valid, target };
}
