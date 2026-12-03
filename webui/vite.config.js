import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
const t = 'http://localhost:8000'
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': t, '/media': t, '/ws': { target: t, ws: true } } },   // npm run dev
})
