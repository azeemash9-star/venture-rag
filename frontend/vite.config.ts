import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    // In dev, proxy /api to the backend so we don't need CORS.
    // In prod (nginx container), nginx handles the proxy.
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: "happy-dom",
    globals: true,
    setupFiles: ["./src/test-setup.ts"],
    coverage: {
      provider: "v8",
      reporter: ["text", "html"],
      reportsDirectory: "../docs/coverage-frontend",
      thresholds: {
        lines: 75,
        statements: 75,
        functions: 75,
        branches: 70,
      },
      exclude: [
        "src/main.tsx",
        "src/vite-env.d.ts",
        "src/test-setup.ts",
        "**/*.config.*",
        "**/*.test.*",
        "**/__tests__/**",
        "node_modules/**",
        "dist/**",
      ],
    },
  },
});
