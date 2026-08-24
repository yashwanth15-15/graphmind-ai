import React from 'react';
import { AppProvider, useApp } from './context/AppContext';
import { Sidebar } from './components/layout/Sidebar';
import { Header } from './components/layout/Header';
import { ChatContainer } from './components/chat/ChatContainer';
import { DocumentList } from './components/documents/DocumentList';
import { VectorExplorer } from './components/search/VectorExplorer';
import { AlertCircle, RefreshCw } from 'lucide-react';
import { Button } from './components/common/Button';

const MainContent: React.FC = () => {
  const { activeTab, backendStatus, checkBackendHealth } = useApp();

  return (
    <div style={{ display: 'flex', height: '100vh', width: '100vw', overflow: 'hidden' }}>
      {/* Navigation Sidebar */}
      <Sidebar />

      {/* Main Workspace Area */}
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', height: '100%', minWidth: 0 }}>
        {/* Offline Alert Banner */}
        {backendStatus === 'offline' && (
          <div
            style={{
              backgroundColor: 'var(--accent-rose)',
              color: '#ffffff',
              padding: '0.5rem 1.5rem',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              fontSize: '12px',
              fontWeight: 500,
              zIndex: 100,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <AlertCircle size={15} />
              <span>
                Backend disconnected. Make sure the GraphMind FastAPI server is running on <code>http://127.0.0.1:8000</code>.
              </span>
            </div>
            <Button
              variant="ghost"
              size="sm"
              style={{ color: '#fff', padding: '2px 8px', fontSize: '11px', border: '1px solid rgba(255,255,255,0.4)' }}
              onClick={checkBackendHealth}
              icon={<RefreshCw size={12} />}
            >
              Retry Connection
            </Button>
          </div>
        )}

        {/* Global Header */}
        <Header />

        {/* Dynamic View Body */}
        <main style={{ flex: 1, overflow: 'hidden', position: 'relative' }}>
          {activeTab === 'chat' && <ChatContainer />}
          {activeTab === 'documents' && <DocumentList />}
          {activeTab === 'search' && <VectorExplorer />}
        </main>
      </div>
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
