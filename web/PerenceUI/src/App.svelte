<script lang="ts">
  import { onMount } from "svelte";
  import BenchmarksView from "./components/BenchmarksView.svelte";
  import NodesView from "./components/NodesView.svelte";
  import SiliconView from "./components/SiliconView.svelte";
  import TimelineLogsView from "./components/TimelineLogsView.svelte";
  import TopBar from "./components/TopBar.svelte";
  import { store } from "./lib/store.svelte";

  onMount(() => {
    store.connect();
    return () => store.disconnect();
  });
</script>

<TopBar />

<main class="page-shell">
  {#if store.activeTab === "silicon"}
    <SiliconView />
  {:else if store.activeTab === "timeline"}
    <TimelineLogsView />
  {:else if store.activeTab === "benchmarks"}
    <BenchmarksView />
  {:else}
    <NodesView />
  {/if}
</main>

<style>
  .page-shell {
    max-width: 1440px;
    margin: 0 auto;
    padding: 20px 24px 36px;
  }

  @media (max-width: 720px) {
    .page-shell {
      padding: 14px 14px 28px;
    }
  }
</style>
