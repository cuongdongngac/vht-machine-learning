<template>
  <!-- Compact floating install pill at bottom-left -->
  <div v-if="showInstall" class="pwa-install-pill" role="region" aria-label="Cài đặt ứng dụng đọc sách">
    <button type="button" class="pwa-install-btn" @click="onInstall">
      <span class="pwa-install-arrow" aria-hidden="true">⬇</span>
      <span>Cài app</span>
    </button>
    <button
      type="button"
      class="pwa-install-close"
      title="Ẩn trong 7 ngày"
      aria-label="Ẩn nút cài app trong 7 ngày"
      @click="dismissInstallPrompt"
    >
      ×
    </button>
  </div>

  <!-- Update toast when a new service worker is ready -->
  <div v-if="updateReady" class="pwa-update-toast" role="status" aria-live="polite">
    <span>Đã có bản sách mới</span>
    <button type="button" class="pwa-update-btn" @click="applyServiceWorkerUpdate">
      Tải lại
    </button>
  </div>

  <!-- iOS Safari 3-step install sheet -->
  <Teleport to="body">
    <div v-if="iosHelp" class="pwa-ios-backdrop" @click.self="iosHelp = false">
      <div class="pwa-ios-sheet" role="dialog" aria-modal="true" aria-label="Hướng dẫn cài app trên iPhone / iPad">
        <h3>Cài app trên iPhone / iPad</h3>
        <ol>
          <li>Chạm nút <strong>Chia sẻ</strong> (hình vuông có mũi tên lên) trên thanh công cụ Safari.</li>
          <li>Cuộn xuống và chọn <strong>Thêm vào MH chính</strong> (Add to Home Screen).</li>
          <li>Chạm <strong>Thêm</strong> ở góc trên để hoàn tất cài đặt đọc offline.</li>
        </ol>
        <button type="button" class="pwa-ios-done" @click="iosHelp = false">Đã hiểu</button>
      </div>
    </div>
  </Teleport>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue';
import {
  deferredPrompt,
  isStandalone,
  isIos,
  dismissed,
  updateReady,
  dismissInstallPrompt,
  triggerInstallPrompt,
  applyServiceWorkerUpdate,
} from '../pwaInstall';

const iosHelp = ref(false);

const showInstall = computed(() => {
  if (isStandalone.value || dismissed.value) return false;
  return Boolean(deferredPrompt.value) || isIos.value;
});

async function onInstall() {
  const result = await triggerInstallPrompt();
  if (result === 'ios') {
    iosHelp.value = true;
  }
}
</script>

<style scoped>
.pwa-install-pill {
  position: fixed;
  left: 16px;
  bottom: calc(16px + env(safe-area-inset-bottom, 0px));
  z-index: 60;
  display: inline-flex;
  align-items: center;
  gap: 2px;
  padding: 4px 5px 4px 12px;
  border-radius: 999px;
  background: var(--vp-c-brand-1);
  color: #ffffff;
  box-shadow: 0 8px 24px rgba(37, 99, 235, 0.38);
  animation: pwa-pop 0.22s ease;
}

@keyframes pwa-pop {
  from {
    opacity: 0;
    transform: translateY(8px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.pwa-install-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: none;
  background: transparent;
  color: inherit;
  font-size: 13.5px;
  font-weight: 700;
  padding: 5px 8px 5px 0;
  cursor: pointer;
  white-space: nowrap;
}

.pwa-install-arrow {
  font-size: 14px;
  line-height: 1;
}

.pwa-install-close {
  border: none;
  background: rgba(255, 255, 255, 0.18);
  color: #ffffff;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  font-size: 15px;
  line-height: 1;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
}

.pwa-install-close:hover {
  background: rgba(255, 255, 255, 0.32);
}

.pwa-update-toast {
  position: fixed;
  right: 16px;
  bottom: calc(16px + env(safe-area-inset-bottom, 0px));
  z-index: 65;
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 8px 10px 8px 14px;
  border-radius: 999px;
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  border: 1px solid var(--vp-c-brand-1);
  box-shadow: 0 10px 28px rgba(15, 23, 42, 0.22);
  font-size: 13px;
  font-weight: 600;
}

.pwa-update-btn {
  border: none;
  border-radius: 999px;
  padding: 5px 12px;
  background: var(--vp-c-brand-1);
  color: #ffffff;
  font-size: 12.5px;
  font-weight: 700;
  cursor: pointer;
}

.pwa-update-btn:hover {
  background: var(--vp-c-brand-2);
}

.pwa-ios-backdrop {
  position: fixed;
  inset: 0;
  z-index: 200;
  background: rgba(15, 23, 42, 0.55);
  display: flex;
  align-items: flex-end;
  justify-content: center;
}

.pwa-ios-sheet {
  width: min(440px, calc(100vw - 24px));
  margin-bottom: calc(14px + env(safe-area-inset-bottom, 0px));
  border-radius: 16px;
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  border: 1px solid var(--vp-c-divider);
  padding: 18px 20px;
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.32);
}

.pwa-ios-sheet h3 {
  margin: 0 0 10px;
  font-size: 16px;
  font-weight: 700;
}

.pwa-ios-sheet ol {
  margin: 0 0 16px;
  padding-left: 20px;
  font-size: 14px;
  line-height: 1.65;
}

.pwa-ios-done {
  width: 100%;
  padding: 10px;
  border-radius: 10px;
  border: none;
  background: var(--vp-c-brand-1);
  color: #ffffff;
  font-size: 14px;
  font-weight: 700;
  cursor: pointer;
}

@media (min-width: 960px) {
  .pwa-ios-backdrop {
    align-items: center;
  }

  .pwa-ios-sheet {
    margin-bottom: 0;
  }
}
</style>
