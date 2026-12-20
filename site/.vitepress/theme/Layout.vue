<template>
  <Layout>
    <template #nav-bar-content-before>
      <ChapterNav placement="desktop" />
    </template>

    <template #doc-before>
      <ChapterNav placement="mobile" />
    </template>

    <template #layout-bottom>
      <SidebarToggle />
      <PwaInstall />
    </template>
  </Layout>
</template>

<script setup lang="ts">
import DefaultTheme from 'vitepress/theme';
import ChapterNav from './components/ChapterNav.vue';
import PwaInstall from './components/PwaInstall.vue';
import SidebarToggle from './components/SidebarToggle.vue';

const { Layout } = DefaultTheme;
</script>
