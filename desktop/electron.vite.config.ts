import { defineConfig } from 'electron-vite'
import react from '@vitejs/plugin-react'
import { resolve } from 'node:path'

export default defineConfig({
  main: {},
  preload: {},
  renderer: {
    server: { fs: { allow: [__dirname, resolve(__dirname, '../logos')] } },
    // Vite inlines small assets as data: URLs, which the page's CSP blocks for fonts (font-src falls
    // back to default-src 'self'). Emit fonts, such as KaTeX's, as files instead.
    build: { assetsInlineLimit: file => /\.(woff2?|ttf|otf)$/.test(file) ? false : undefined },
    plugins: [
      react(),
      {
        name: 'patchwork-dev-refresh',
        apply: 'serve',
        transformIndexHtml: html => html.replace("default-src 'self';", "default-src 'self'; script-src 'self' 'unsafe-inline';"),
      },
    ],
  },
})
