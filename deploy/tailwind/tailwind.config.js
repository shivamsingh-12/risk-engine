// Tailwind for the risk story (static/story.css). Prefix tw- and no preflight, so it adds to style.css without
// resetting the rest of the app or colliding with its class names.
module.exports = {
  content: ["../../python_reference/qre/web/static/app.js"],
  prefix: "tw-",
  corePlugins: { preflight: false },
  theme: {
    extend: {
      colors: {
        obsidian: "#0B0D12",     // page background
        slate: { DEFAULT: "#141821", hi: "#1B202B" },   // elevated surfaces
        ink: "#F4F4F6",          // primary text
        muted: "#9CA3AF",        // secondary text
        amber: { DEFAULT: "#F59E0B" },   // the one accent: highlights, active markers, primary actions
      },
      fontFamily: {
        serif: ['"Fraunces Variable"', "Georgia", "serif"],
        sans: ['"Plus Jakarta Sans Variable"', "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono Variable"', "ui-monospace", "monospace"],
      },
      transitionTimingFunction: { calm: "cubic-bezier(0.22, 0.61, 0.36, 1)" },
    },
  },
};
