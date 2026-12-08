<script lang="ts">
  import { store } from "../lib/store.svelte";
  import type { ThemeMode, ViewTab } from "../lib/types";
  import PcificLogo from "./PcificLogo.svelte";
  import styles from "./TopBar.module.css";

  const tabs: { id: ViewTab; label: string }[] = [
    { id: "silicon", label: "Silicon" },
    { id: "timeline", label: "Timeline & Logs" },
    { id: "benchmarks", label: "Benchmarks" },
    { id: "nodes", label: "Nodes" },
  ];

  const themes: { id: ThemeMode; label: string }[] = [
    { id: "auto", label: "Auto" },
    { id: "light", label: "Light" },
    { id: "dark", label: "Dark" },
  ];

  function onNodeChange(event: Event) {
    const target = event.currentTarget as HTMLSelectElement;
    store.selectedNodeId = target.value;
  }
</script>

<header class={styles.bar}>
  <div class={styles.inner}>
    <div class={styles.left}>
      <div class={styles.brand}>
        <PcificLogo size={22} />
        <span class={styles.wordmark}>PerenceUI</span>
      </div>

      <nav class={styles.nav} aria-label="Primary views">
        {#each tabs as tab}
          <button
            type="button"
            class={`${styles.navBtn} ${store.activeTab === tab.id ? styles.navBtnActive : ""}`}
            aria-current={store.activeTab === tab.id ? "page" : undefined}
            onclick={() => (store.activeTab = tab.id)}
          >
            {tab.label}
          </button>
        {/each}
      </nav>
    </div>

    <div class={styles.right}>
      {#if store.nodeList.length > 0}
        <label class={styles.nodeSelectWrap} aria-label="Active node">
          <select
            class={styles.nodeSelect}
            value={store.selectedNode?.id ?? ""}
            onchange={onNodeChange}
          >
            {#each store.nodeList as node}
              <option value={node.id}>
                {node.id} · {node.topology?.chip_name ?? "Connecting"}
              </option>
            {/each}
          </select>
        </label>
      {/if}

      <span class={styles.connStatus}>
        {#if store.wsStatus === "connected"}
          <span class={styles.connOk}>Live</span>
          <span class={styles.connMuted}>5 Hz</span>
        {:else if store.wsStatus === "connecting"}
          <span class={styles.connMuted}>Connecting</span>
        {:else}
          <span class={styles.connBad}>Reconnecting</span>
        {/if}
      </span>

      <div class={styles.themeGroup} role="group" aria-label="Theme mode">
        {#each themes as t}
          <button
            type="button"
            class={`${styles.themeBtn} ${store.themeMode === t.id ? styles.themeBtnActive : ""}`}
            aria-pressed={store.themeMode === t.id}
            onclick={() => store.setThemeMode(t.id)}
          >
            {t.label}
          </button>
        {/each}
      </div>
    </div>
  </div>
</header>
