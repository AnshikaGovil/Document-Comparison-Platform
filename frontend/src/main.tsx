import React from 'react'
import ReactDOM from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import App from './App'
import './index.css'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
      /**
       * Never pause a request because the browser thinks it is offline.
       *
       * React Query's default `networkMode: 'online'` holds queries in
       * `fetchStatus: 'paused'` — pending forever, never run, never failed —
       * when its online manager reports no connectivity. That is right for an
       * app talking to the internet and wrong for this one: the backend is a
       * process on **127.0.0.1**, and whether the machine has a WAN link says
       * nothing about whether it is reachable.
       *
       * The failure it produces has no symptom to debug: a paused query shows
       * neither data nor an error, so the UI renders its empty state forever and
       * the "backend unreachable" notice in `App.tsx` cannot fire, because there
       * is no error to fire on. The health query was observed in exactly that
       * state (`status: 'pending', fetchStatus: 'paused'`) while
       * `navigator.onLine` and `onlineManager.isOnline()` both read true.
       *
       * Set defensively rather than as a verified fix: that observation was in a
       * CDP-driven browser tab and has not been reproduced in an ordinary one.
       * It is the right setting for this app either way.
       */
      networkMode: 'always',
    },
    mutations: { networkMode: 'always' },
  },
})

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </React.StrictMode>,
)
