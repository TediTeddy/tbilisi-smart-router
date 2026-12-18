// Binary min-heap on (key, insertion number): equal keys leave first-in, first-out, the same
// order Python's heapq gives with (key, seq, value) tuples, so every port agrees.
export class MinHeap {
  constructor() {
    this.k = [];
    this.s = [];
    this.v = [];
    this.seq = 0;
  }
  get size() {
    return this.v.length;
  }
  push(key, value) {
    const { k, s, v } = this;
    let i = v.length;
    k.push(key);
    s.push(this.seq);
    v.push(value);
    const seq = this.seq++;
    while (i) {
      const p = (i - 1) >> 1;
      if (!(key < k[p] || (key === k[p] && seq < s[p]))) break;
      k[i] = k[p];
      s[i] = s[p];
      v[i] = v[p];
      i = p;
    }
    k[i] = key;
    s[i] = seq;
    v[i] = value;
  }
  topKey() {
    return this.k[0];
  }
  topValue() {
    return this.v[0];
  }
  pop() {
    const { k, s, v } = this;
    const top = v[0];
    const lk = k.pop();
    const ls = s.pop();
    const lv = v.pop();
    const n = v.length;
    if (n) {
      let i = 0;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && (k[c + 1] < k[c] || (k[c + 1] === k[c] && s[c + 1] < s[c]))) c++;
        if (!(k[c] < lk || (k[c] === lk && s[c] < ls))) break;
        k[i] = k[c];
        s[i] = s[c];
        v[i] = v[c];
        i = c;
      }
      k[i] = lk;
      s[i] = ls;
      v[i] = lv;
    }
    return top;
  }
}
