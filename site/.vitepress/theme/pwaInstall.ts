import { ref } from 'vue';

export interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed' }>;
}

const DISMISS_KEY = 'ml-co-ban-pwa-dismissed-until';
const DISMISS_DAYS = 7;

export const deferredPrompt = ref<BeforeInstallPromptEvent | null>(null);
export const isStandalone = ref(false);
export const isIos = ref(false);
export const dismissed = ref(false);
export const updateReady = ref(false);

let waitingWorker: ServiceWorker | null = null;
let initialized = false;

function checkStandalone(): boolean {
  if (typeof window === 'undefined') return false;
  return (
    window.matchMedia('(display-mode: standalone)').matches ||
    (window.navigator as Navigator & { standalone?: boolean }).standalone === true
  );
}

function checkDismissed(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    const raw = window.localStorage.getItem(DISMISS_KEY);
    if (!raw) return false;
    const until = Number(raw);
    if (Number.isFinite(until) && Date.now() < until) return true;
    window.localStorage.removeItem(DISMISS_KEY);
  } catch {
    /* ignore storage errors */
  }
  return false;
}

export function dismissInstallPrompt() {
  dismissed.value = true;
  if (typeof window === 'undefined') return;
  try {
    const until = Date.now() + DISMISS_DAYS * 24 * 60 * 60 * 1000;
    window.localStorage.setItem(DISMISS_KEY, String(until));
  } catch {
    /* ignore storage errors */
  }
}

export async function triggerInstallPrompt(): Promise<'accepted' | 'dismissed' | 'ios' | 'unavailable'> {
  if (deferredPrompt.value) {
    const evt = deferredPrompt.value;
    await evt.prompt();
    const choice = await evt.userChoice;
    deferredPrompt.value = null;
    if (choice.outcome === 'accepted') {
      isStandalone.value = true;
    }
    return choice.outcome;
  }
  if (isIos.value) return 'ios';
  return 'unavailable';
}

export function applyServiceWorkerUpdate() {
  if (waitingWorker) {
    waitingWorker.postMessage({ type: 'SKIP_WAITING' });
  } else if (typeof window !== 'undefined') {
    window.location.reload();
  }
}

export function initPwaInstall() {
  if (initialized || typeof window === 'undefined') return;
  initialized = true;

  isStandalone.value = checkStandalone();
  dismissed.value = checkDismissed();
  isIos.value =
    /iphone|ipad|ipod/i.test(window.navigator.userAgent) &&
    !(window as Window & { MSStream?: unknown }).MSStream;

  window.addEventListener('beforeinstallprompt', (e: Event) => {
    e.preventDefault();
    deferredPrompt.value = e as BeforeInstallPromptEvent;
  });

  window.addEventListener('appinstalled', () => {
    isStandalone.value = true;
    deferredPrompt.value = null;
  });

  const media = window.matchMedia('(display-mode: standalone)');
  media.addEventListener?.('change', (ev) => {
    if (ev.matches) isStandalone.value = true;
  });

  // Register /sw.js in all environments so beforeinstallprompt is never missed
  // (sw.js skips Vite dev/HMR requests safely).
  if ('serviceWorker' in navigator) {
    let refreshing = false;
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (refreshing) return;
      refreshing = true;
      window.location.reload();
    });

    const registerSw = async () => {
      try {
        const reg = await navigator.serviceWorker.register('/sw.js');
        if (reg.waiting && navigator.serviceWorker.controller) {
          waitingWorker = reg.waiting;
          updateReady.value = true;
        }
        reg.addEventListener('updatefound', () => {
          const worker = reg.installing;
          if (!worker) return;
          worker.addEventListener('statechange', () => {
            if (worker.state === 'installed' && navigator.serviceWorker.controller) {
              waitingWorker = worker;
              updateReady.value = true;
            }
          });
        });
      } catch {
        /* ignore registration failure in restricted environments */
      }
    };

    if (document.readyState === 'complete') {
      registerSw();
    } else {
      window.addEventListener('load', registerSw, { once: true });
    }
  }
}
