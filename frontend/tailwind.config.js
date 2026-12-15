/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        soc: {
          bg: "#0b1220",
          panel: "#111a2e",
          border: "#1e2d4a",
          muted: "#8ba3c7",
          text: "#e8eef8",
          accent: "#3dd6c6",
          warn: "#f0b429",
          danger: "#f07178",
          critical: "#ff5c5c",
          ok: "#5eead4",
        },
      },
      fontFamily: {
        display: ["\"IBM Plex Sans\"", "Segoe UI", "sans-serif"],
        mono: ["\"IBM Plex Mono\"", "Consolas", "monospace"],
      },
      boxShadow: {
        panel: "0 0 0 1px rgba(30,45,74,0.9), 0 12px 40px rgba(0,0,0,0.35)",
      },
    },
  },
  plugins: [],
};
