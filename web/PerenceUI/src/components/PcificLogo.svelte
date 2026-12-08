<script lang="ts">
  interface Props {
    size?: number;
  }
  let { size = 22 }: Props = $props();
</script>

<svg
  width={size}
  height={size}
  viewBox="32 68 448 378"
  fill="currentColor"
  aria-hidden="true"
  style="display: block; flex-shrink: 0;"
>
  <path
    d="M80 135H322Q331 135 329 144L319 184Q317 190 311 190H108Q94 192 97 207L124 330Q129 352 152 352H293Q312 352 317 333L370 100Q376 73 405 73H465Q474 73 472 82L464 120Q462 128 453 128H433Q418 128 414 143L361 372Q352 408 318 408H115Q85 408 78 378L40 192C33 160 50 135 80 135Z"
  />
  <rect x="200" y="404" width="36" height="28" rx="3" />
  <rect x="168" y="428" width="105" height="11" rx="5.5" />
</svg>
