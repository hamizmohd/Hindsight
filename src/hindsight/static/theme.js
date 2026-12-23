// Runs before the first paint, so a saved theme never flashes the other one.
try {
  const theme = localStorage.getItem("hindsight-theme");
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
} catch {
  // Storage can be blocked; the system theme then applies.
}
