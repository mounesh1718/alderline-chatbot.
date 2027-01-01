import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // The browser calls /chat on the Vite server (port 5173), and Vite
    // forwards it to FastAPI (port 8000). Because the browser only ever
    // talks to one origin, no CORS setup is needed in the backend.
    // 127.0.0.1 (not "localhost") avoids an IPv6 lookup issue on Windows.
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/chat": "http://127.0.0.1:8000",
    },
  },
});
