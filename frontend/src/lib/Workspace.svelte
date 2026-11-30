<script>
  let { side, stage } = $props()
</script>

<div class="workspace">
  <aside class="panel">{@render side()}</aside>
  <section class="panel stage">{@render stage()}</section>
</div>

<style>
  .workspace {
    display: grid;
    grid-template-columns: 320px 1fr;
    gap: 1.25rem;
    padding: 1.25rem;
    height: calc(100vh - 64px);
  }

  .panel {
    padding: 1.5rem;
    border: 1px solid var(--border);
    border-radius: 14px;
    background: var(--panel);
    overflow: auto;
  }

  .stage {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: radial-gradient(circle at center, #1a0f2a, var(--panel) 70%);
  }
</style>
