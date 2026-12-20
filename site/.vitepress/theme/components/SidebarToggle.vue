<template>
  <button
    v-if="hasSidebar"
    type="button"
    class="sidebar-collapse-btn"
    :class="{ collapsed: isCollapsed }"
    :title="isCollapsed ? 'Mở mục lục chương (phím [)' : 'Ẩn mục lục chương (phím [)'"
    :aria-label="isCollapsed ? 'Mở sidebar' : 'Ẩn sidebar'"
    :aria-expanded="!isCollapsed"
    @click="toggle"
  >
    <span class="sidebar-collapse-icon">{{ isCollapsed ? '»' : '«' }}</span>
  </button>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount, watch } from 'vue';
import { useData } from 'vitepress';

const STORAGE_KEY = 'bilingual-book-sidebar-collapsed';
const { frontmatter, page } = useData();
const isCollapsed = ref(false);

const hasSidebar = computed(() => {
  if (frontmatter.value.sidebar === false) return false;
  return !page.value.isNotFound;
});

function syncClass() {
  if (typeof document === 'undefined') return;
  document.documentElement.classList.toggle(
    'sidebar-collapsed',
    isCollapsed.value && hasSidebar.value
  );
}

function toggle() {
  isCollapsed.value = !isCollapsed.value;
  if (typeof window !== 'undefined') {
    window.localStorage.setItem(STORAGE_KEY, isCollapsed.value ? '1' : '0');
  }
  syncClass();
}

function onKeyDown(e: KeyboardEvent) {
  if (!hasSidebar.value) return;
  const tag = (e.target as HTMLElement | null)?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || (e.target as HTMLElement | null)?.isContentEditable) {
    return;
  }
  if (e.key === '[' && !e.ctrlKey && !e.metaKey && !e.altKey) {
    e.preventDefault();
    toggle();
  }
}

onMounted(() => {
  const saved = window.localStorage.getItem(STORAGE_KEY);
  isCollapsed.value = saved === '1';
  syncClass();
  window.addEventListener('keydown', onKeyDown);
});

onBeforeUnmount(() => {
  window.removeEventListener('keydown', onKeyDown);
  if (typeof document !== 'undefined') {
    document.documentElement.classList.remove('sidebar-collapsed');
  }
});

watch(hasSidebar, () => {
  syncClass();
});
</script>

<style scoped>
.sidebar-collapse-btn {
  position: fixed;
  top: calc(var(--vp-nav-height) + env(safe-area-inset-top, 0px) + 14px);
  left: calc(max(0px, (100vw - var(--vp-layout-max-width)) / 2) + var(--vp-sidebar-width) - 14px);
  z-index: 40;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  border: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-2);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: left 0.25s ease, color 0.15s ease, border-color 0.15s ease, background 0.15s ease;
}

.sidebar-collapse-btn:hover {
  color: var(--vp-c-brand-1);
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-bg-soft);
}

.sidebar-collapse-btn.collapsed {
  left: 12px;
}

.sidebar-collapse-icon {
  font-size: 16px;
  font-weight: 700;
  line-height: 1;
  transform: translateY(-1px);
}

@media (max-width: 959px) {
  .sidebar-collapse-btn {
    display: none;
  }
}
</style>
