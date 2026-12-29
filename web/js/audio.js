// Subtle procedural Web Audio optical synth feedback (muted by default).

export class OpticalAudio {
  constructor() {
    this.enabled = false;
    this.ctx = null;
  }

  toggle() {
    this.enabled = !this.enabled;
    if (this.enabled && !this.ctx && typeof window !== "undefined") {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    if (this.enabled && this.ctx && this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    if (this.enabled) this.playChime(523.25, 0.045, 0.18);
    return this.enabled;
  }

  playChime(freq = 440, gainPeak = 0.03, dur = 0.16) {
    if (!this.enabled || !this.ctx) return;
    try {
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(freq * 1.015, now + dur);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(gainPeak, now + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + dur);
      osc.connect(gain).connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + dur + 0.02);
    } catch {
      // Ignore audio errors on locked browsers
    }
  }

  playActSwitch(actIdx) {
    const scale = [392.0, 440.0, 493.88, 523.25, 587.33, 659.25, 783.99];
    this.playChime(scale[actIdx % scale.length], 0.028, 0.22);
  }

  playGateStatus(status) {
    if (status === "do_not_retrain") {
      this.playChime(523.25, 0.026, 0.25);
      setTimeout(() => this.playChime(659.25, 0.022, 0.28), 70);
    } else if (status === "retrain_recommended") {
      this.playChime(329.63, 0.032, 0.22);
      setTimeout(() => this.playChime(246.94, 0.032, 0.26), 90);
    }
  }
}
