<script lang="ts">
  import { classifyThrottle, formatGiB, formatMiB } from "../lib/format";
  import { store } from "../lib/store.svelte";
  import type { NodeTransport } from "../lib/types";
  import styles from "./NodesView.module.css";

  let transportKind = $state<"ssh_tunnel" | "direct">("ssh_tunnel");
  let nodeId = $state("");
  let wsUrl = $state("ws://127.0.0.1:7788/ws");
  let sshUser = $state("");
  let sshHost = $state("");
  let sshPort = $state(22);
  let sshKey = $state("");
  let remotePort = $state(7788);
  let submitting = $state(false);
  let formError = $state<string | null>(null);

  async function onSubmit(ev: SubmitEvent) {
    ev.preventDefault();
    formError = null;
    const id = nodeId.trim();
    if (!id) {
      formError = "Node ID is required.";
      return;
    }

    let transport: NodeTransport;
    if (transportKind === "direct") {
      if (!wsUrl.trim()) {
        formError = "WebSocket URL is required.";
        return;
      }
      transport = { kind: "direct", url: wsUrl.trim() };
    } else {
      if (!sshHost.trim() || !sshUser.trim()) {
        formError = "SSH user and host are required.";
        return;
      }
      const parsedSshPort = Number(sshPort);
      transport = {
        kind: "ssh_tunnel",
        user: sshUser.trim(),
        host: sshHost.trim(),
        ssh_port: parsedSshPort && parsedSshPort !== 22 ? parsedSshPort : null,
        ssh_key: sshKey.trim() || null,
        remote_port: Number(remotePort) || 7788,
      };
    }

    submitting = true;
    try {
      await store.addNode({ id, label: id, transport });
      nodeId = "";
      sshHost = "";
    } catch (e) {
      formError = e instanceof Error ? e.message : "Failed to connect node";
    } finally {
      submitting = false;
    }
  }
</script>

<div class={styles.root}>
  <section class={styles.nodeGrid}>
    {#each store.nodeList as node (node.id)}
      {@const topo = node.topology}
      {@const f = node.latest}
      {@const th = f ? classifyThrottle(f.gpu.throttle_reasons) : null}
      <article class={`card-surface ${styles.nodeCard}`}>
        <div class={styles.nodeHeader}>
          <div>
            <h2 class={styles.nodeTitle}>{node.id}</h2>
            <div class={`mono ${styles.nodeHost}`}>
              {topo ? `${topo.chip_name} · ${topo.os}/${topo.arch}` : "Awaiting handshake"}
            </div>
          </div>
          <span
            class={`mono ${styles.stateTag} ${node.connected ? styles.stateOk : styles.stateBad}`}
          >
            {node.connected ? "Connected" : "Offline"}
          </span>
        </div>

        <div class={`panel-surface ${styles.specBox}`}>
          <div class={styles.specLine}>
            <span class={styles.specKey}>Compute</span>
            <span class={`mono ${styles.specVal}`}>
              {topo ? `${topo.sm_count} ${topo.vendor === "NVIDIA" ? "SMs" : "cores"} · ${formatMiB(topo.l2_cache_bytes)} L2` : "--"}
            </span>
          </div>
          <div class={styles.specLine}>
            <span class={styles.specKey}>Memory</span>
            <span class={`mono ${styles.specVal}`}>
              {topo ? `${formatGiB(topo.memory_total_bytes)} ${topo.memory_type} · ${topo.peak_bandwidth_gbps.toFixed(0)} GB/s` : "--"}
            </span>
          </div>
          <div class={styles.specLine}>
            <span class={styles.specKey}>Interconnect</span>
            <span class={`mono ${styles.specVal}`}>
              {topo ? topo.interconnect : "--"}
            </span>
          </div>
          <div class={styles.specLine}>
            <span class={styles.specKey}>Live vitals</span>
            <span class={`mono ${styles.specVal}`}>
              {#if f && f.gpu.available}
                SM {f.gpu.sm_util_pct.toFixed(0)}% · {f.gpu.clock_mhz} MHz · {f.gpu.power_w.toFixed(1)}W · {f.gpu.temp_c.toFixed(0)}C · {th?.label}
              {:else if f}
                CPU {f.cpu.total_util_pct.toFixed(0)}% · RAM {formatGiB(f.memory.used_bytes)} used
              {:else}
                {node.error ?? "Waiting for first frame"}
              {/if}
            </span>
          </div>
        </div>

        <div class={styles.cardActions}>
          <button
            type="button"
            class={styles.btnPrimary}
            onclick={() => {
              store.selectedNodeId = node.id;
              store.activeTab = "silicon";
            }}
          >
            Inspect silicon
          </button>

          {#if node.transport.kind !== "local"}
            <button
              type="button"
              class={styles.btnQuiet}
              onclick={() => store.removeNode(node.id)}
            >
              Disconnect
            </button>
          {/if}
        </div>
      </article>
    {/each}
  </section>

  <!-- Connect New Node Form -->
  <section class={`card-surface ${styles.formCard}`}>
    <div>
      <h2 class={styles.nodeTitle}>Connect probe node</h2>
      <div class={styles.nodeHost}>
        Attach any Linux/NVIDIA DGX Spark or workstation running perence-probe via direct WebSocket or managed SSH tunnel.
      </div>
    </div>

    <form class={styles.formGrid} onsubmit={onSubmit}>
      <label class={styles.field}>
        <span>Node ID</span>
        <input class={styles.input} placeholder="spark-node-2" bind:value={nodeId} />
      </label>

      <label class={styles.field}>
        <span>Transport</span>
        <select class={styles.select} bind:value={transportKind}>
          <option value="ssh_tunnel">SSH tunnel</option>
          <option value="direct">Direct WebSocket</option>
        </select>
      </label>

      {#if transportKind === "direct"}
        <label class={styles.field}>
          <span>Probe WebSocket URL</span>
          <input class={styles.input} bind:value={wsUrl} placeholder="ws://192.0.2.10:7788/ws" />
        </label>
      {:else}
        <label class={styles.field}>
          <span>SSH user</span>
          <input class={styles.input} bind:value={sshUser} placeholder="ubuntu" />
        </label>
        <label class={styles.field}>
          <span>Host / IP</span>
          <input class={styles.input} bind:value={sshHost} placeholder="192.0.2.10" />
        </label>
        <label class={styles.field}>
          <span>SSH port</span>
          <input class={styles.input} type="number" bind:value={sshPort} placeholder="22" />
        </label>
        <label class={styles.field}>
          <span>SSH key path (optional)</span>
          <input class={styles.input} bind:value={sshKey} placeholder="/path/to/ssh-key" />
        </label>
        <label class={styles.field}>
          <span>Remote probe port</span>
          <input class={styles.input} type="number" bind:value={remotePort} />
        </label>
      {/if}

      <div>
        <button type="submit" class={styles.btnPrimary} disabled={submitting}>
          {submitting ? "Connecting..." : "Add node"}
        </button>
      </div>
    </form>

    {#if formError}
      <div class={styles.formError}>{formError}</div>
    {/if}
  </section>
</div>
