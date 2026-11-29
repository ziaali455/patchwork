import { join } from 'node:path'
import { app } from 'electron'

declare const __PATCHWORK_REPOSITORY__: string

// The desktop app runs Patchwork from the repository's .venv. In development the app lives in
// <repo>/desktop. A packaged app lives in its own bundle, so the build records the checkout it
// was built from. PATCHWORK_REPOSITORY overrides both.
export const repository = process.env.PATCHWORK_REPOSITORY
  || (app.isPackaged ? __PATCHWORK_REPOSITORY__ : join(app.getAppPath(), '..'))
