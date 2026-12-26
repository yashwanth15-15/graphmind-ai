import { publicDemo, apiBase } from './api/mode';
import React from 'react';
import { AppProvider, useApp } from './context/AppContext';
import { Sidebar } from './components/layout/Sidebar';
import { Header } from './components/layout/Header';
import { SettingsModal } from './components/layout/SettingsModal';
import { AskWorkspace } from './components/ask/AskWorkspace';
import { LibraryWorkspace } from './components/library/LibraryWorkspace';
import { GraphWorkspace } from './components/graph/GraphWorkspace';
import { QuizzesWorkspace } from './components/quizzes/QuizzesWorkspace';
import { VectorExplorer } from './components/search/VectorExplorer';
import { AlertCircle, RefreshCw } from 'lucide-react';
import { Button } from './components/common/Button';

const MainContent: React.FC = () => {
  const { activeTab, backendStatus, checkBackendHealth, isSettingsOpen, setIsSettingsOpen } = useApp();

  return (
    <div style={{ display: 'flex', height: '100vh', width: '100%', maxWidth: '100vw', overflow: 'hidden', backgroundColor: 'var(--bg-app)' }}>
      {/* Navigation Sidebar */}
      <Sidebar />

      {/* Main Workspace Column */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', height: '100%', minWidth: 0, overflow: 'hidden' }}>
        {/* Offline Alert Banner */}
        {backendStatus === 'offline' && (
          <div
            role="alert"
            style={{
              backgroundColor: 'var(--accent-rose)',
              color: '#ffffff',
              padding: '0.45rem 1.25rem',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              fontSize: '12px',
              fontWeight: 500,
              flexShrink: 0,
              zIndex: 50,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <AlertCircle size={15} />
              <span>
                {publicDemo ? 'Public search unavailable. Retry shortly.' : 'GraphMind backend disconnected. Check your API at ' }
                <code style={{ backgroundColor: 'rgba(0,0,0,0.25)', padding: '1px 6px', borderRadius: '3px', fontFamily: 'var(--font-mono)' }}>
                  {publicDemo ? '' : apiBase}
                </code>
              </span>
            </div>
            <Button
              variant="ghost"
              size="sm"
              style={{ color: '#fff', padding: '2px 8px', fontSize: '11px', border: '1px solid rgba(255,255,255,0.35)' }}
              onClick={checkBackendHealth}
              icon={<RefreshCw size={11} />}
            >
              Retry Connection
            </Button>
          </div>
        )}

        {/* Page Header */}
        <Header />

        {/* Active Workspace */}
        <main style={{ flex: 1, overflow: 'hidden', position: 'relative', display: 'flex' }}>
          {activeTab === 'ask'      && <AskWorkspace />}
          {activeTab === 'library'  && <LibraryWorkspace />}
          {activeTab === 'graph'    && <GraphWorkspace />}
          {activeTab === 'quizzes'  && <QuizzesWorkspace />}
          {activeTab === 'tools'    && <VectorExplorer />}
        </main>
      </div>

      {/* Global Settings & Diagnostics Modal */}
      <SettingsModal isOpen={isSettingsOpen} onClose={() => setIsSettingsOpen(false)} />
    </div>
  );
};

export function App() {
  return (
    <AppProvider>
      <MainContent />
    </AppProvider>
  );
}

export default App;
