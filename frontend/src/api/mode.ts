const configured = import.meta.env.VITE_API_BASE_URL || import.meta.env.VITE_API_URL;
export const publicDemo = import.meta.env.VITE_PUBLIC_DEMO === 'true' && !configured;
export const apiBase = configured || (publicDemo ? '' : 'http://127.0.0.1:8000');
