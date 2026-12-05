// Downsamples the microphone to 16 kHz mono and posts 100 ms frames.
// Each output sample averages the input samples it covers (a boxcar filter),
// which keeps aliasing down without a heavier resampler.
class To16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;
    this.pos = 0;
    this.acc = 0;
    this.n = 0;
    this.out = new Float32Array(1600);
    this.fill = 0;
    this.peak = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i];
      this.n += 1;
      this.pos += 1;
      if (this.pos >= this.step) {
        this.pos -= this.step;
        const v = this.acc / this.n;
        this.acc = 0;
        this.n = 0;
        this.out[this.fill++] = v;
        const a = Math.abs(v);
        if (a > this.peak) this.peak = a;
        if (this.fill === this.out.length) {
          this.port.postMessage({ pcm: this.out, peak: this.peak }, [this.out.buffer]);
          this.out = new Float32Array(1600);
          this.fill = 0;
          this.peak = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("to16k", To16k);
