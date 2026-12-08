/**
 * Keeps the screen on while driving (Screen Wake Lock API). The browser drops
 * the lock whenever the tab is hidden, so we re-acquire it when it is visible again.
 */
export class ScreenWakeLock {
  private sentinel: WakeLockSentinel | null = null;
  private wanted = false;

  get supported(): boolean {
    return 'wakeLock' in navigator;
  }

  get active(): boolean {
    return this.sentinel !== null && !this.sentinel.released;
  }

  async acquire(): Promise<void> {
    this.wanted = true;
    document.addEventListener('visibilitychange', this.onVisibility);
    await this.request();
  }

  release(): void {
    this.wanted = false;
    document.removeEventListener('visibilitychange', this.onVisibility);
    void this.sentinel?.release();
    this.sentinel = null;
  }

  private onVisibility = () => {
    if (this.wanted && document.visibilityState === 'visible') void this.request();
  };

  private async request() {
    if (!this.supported) return;
    try {
      this.sentinel = await navigator.wakeLock.request('screen');
    } catch {
      this.sentinel = null; // e.g. battery saver; UI shows "screen may sleep"
    }
  }
}
