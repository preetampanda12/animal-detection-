import { LANGUAGE_TAGS, messageText, type AudioOutput, type Language, type MessagePart } from '@road-hazard/core';

/**
 * `AudioOutput` for the web.
 *
 * M1 status: pre-recorded clips (the primary method in brief §9) do not exist
 * yet, so M1 speaks with the browser's text-to-speech (Web Speech API), which
 * is the planned fallback. If the phone has no voice for the chosen language
 * (Odia voices are often missing), we fall back Odia → Hindi → English and
 * report it via `voiceStatus()` so the UI can say so honestly.
 *
 * Mobile browsers block sound until the user taps: call `unlock()` from the
 * "Start drive" button handler.
 */
export class WebAudioOutput implements AudioOutput {
  private ctx: AudioContext | null = null;
  private speaking = false;

  async unlock(): Promise<void> {
    const Ctor = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (Ctor && !this.ctx) this.ctx = new Ctor();
    await this.ctx?.resume();
    if ('speechSynthesis' in window) {
      // An (almost) silent utterance inside the user gesture unlocks TTS on Android/iOS.
      const u = new SpeechSynthesisUtterance(' ');
      u.volume = 0;
      window.speechSynthesis.speak(u);
    }
  }

  playTone(kind: 'caution' | 'danger'): void {
    const ctx = this.ctx;
    if (!ctx) return;
    const beeps = kind === 'danger' ? [0, 0.18, 0.36] : [0];
    for (const at of beeps) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'square';
      osc.frequency.value = kind === 'danger' ? 1100 : 880;
      const t = ctx.currentTime + at;
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.4, t + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.14);
      osc.connect(gain).connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.15);
    }
  }

  /** Which language will actually be spoken for `lang` on this device. */
  voiceStatus(lang: Language): { spoken: Language | null; voiceName: string | null } {
    if (!('speechSynthesis' in window)) return { spoken: null, voiceName: null };
    const voices = window.speechSynthesis.getVoices();
    const order: Language[] = lang === 'or' ? ['or', 'hi', 'en'] : lang === 'hi' ? ['hi', 'en'] : ['en'];
    for (const l of order) {
      const prefix = LANGUAGE_TAGS[l].split('-')[0]!;
      const v =
        voices.find((x) => x.lang.replace('_', '-') === LANGUAGE_TAGS[l]) ?? voices.find((x) => x.lang.toLowerCase().startsWith(prefix));
      if (v) return { spoken: l, voiceName: v.name };
    }
    return { spoken: null, voiceName: null };
  }

  async speak(parts: readonly MessagePart[], lang: Language): Promise<void> {
    if (!('speechSynthesis' in window)) return;
    // `parts` must already be in `lang`. Callers pick `lang` with voiceStatus()
    // so that we never read Odia text with a Hindi voice.
    const status = this.voiceStatus(lang);
    if (status.spoken !== lang) return;
    const voice = window.speechSynthesis.getVoices().find((v) => v.name === status.voiceName) ?? null;
    const u = new SpeechSynthesisUtterance(messageText(parts));
    u.lang = LANGUAGE_TAGS[lang];
    u.voice = voice;
    u.rate = 1.15; // short messages: speaking time eats braking distance
    window.speechSynthesis.cancel();
    this.speaking = true;
    await new Promise<void>((resolve) => {
      u.onend = () => resolve();
      u.onerror = () => resolve();
      window.speechSynthesis.speak(u);
    });
    this.speaking = false;
  }

  isSpeaking(): boolean {
    return this.speaking;
  }
}
