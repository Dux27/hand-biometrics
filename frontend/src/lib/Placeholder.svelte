<script>
  let { text = 'Tu pojawi się podgląd kamery.' } = $props()
</script>

<p class="placeholder">{text}</p>

<style>
  .placeholder {
    color: var(--muted);
    text-align: center;
  }
</style>
