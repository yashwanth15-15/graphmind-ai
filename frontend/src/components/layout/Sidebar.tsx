import { publicDemo } from '../../api/mode';
import React from 'react';
import {
  MessageSquare,
  BookOpen,
  Network,
  HelpCircle,
  Search,
  Sparkles,
  Layers,
  RefreshCw,
  Settings,
  X,
} from 'lucide-react';
import { useApp } from '../../context/AppContext';
import type { TabType } from '../../context/AppContext';
import { Badge } from '../common/Badge';

export const Sidebar: React.FC = () => {
  const {
    activeTab,
    setActiveTab,
    backendStatus,
    checkBackendHealth,
    documents,
    selectedDocId,
    setSelectedDocId,
    setIsSettingsOpen,
    mobileMenuOpen,
    setMobileMenuOpen,
  } = useApp();

  const navItems: { id: TabType; label: string; icon: React.ReactNode; badge?: string | number }[] = [
    { id: 'ask', label: 'Ask GraphMind', icon: <MessageSquare size={17} /> },
    {
      id: 'library',
      label: 'Library',
      icon: <BookOpen size={17} />,
      badge: documents.length > 0 ? documents.length : undefined,
    },
    { id: 'graph', label: 'Knowledge Graph', icon: <Network size={17} /> },
    { id: 'quizzes', label: 'Quizzes', icon: <HelpCircle size={17} />, badge: 'Coming Soon' },
    { id: 'tools', label: 'Vector Tools', icon: <Search size={17} /> },
  ];

  // Close sidebar on Escape key
  React.useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && mobileMenuOpen) {
        setMobileMenuOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [mobileMenuOpen, setMobileMenuOpen]);

  return (
    <>
      {/* Mobile Backdrop Overlay */}
      {mobileMenuOpen && (
        <div
          className="mobile-backdrop"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      <aside
        className={`app-sidebar ${mobileMenuOpen ? 'open' : ''}`}
        style={{
          backgroundColor: 'var(--bg-sidebar)',
          borderRight: '1px solid var(--border-subtle)',
          display: 'flex',
          flexDirection: 'column',
          height: '100%',
          userSelect: 'none',
        }}
      >
        {/* Brand Header */}
        <div
          style={{
            padding: '1.25rem 1.25rem 1.15rem',
            borderBottom: '1px solid var(--border-subtle)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
            <div
              style={{
                width: '36px',
                height: '36px',
                borderRadius: 'var(--radius-md)',
                background: 'linear-gradient(135deg, var(--primary) 0%, var(--accent-cyan) 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#fff',
                boxShadow: 'var(--shadow-glow)',
                flexShrink: 0,
              }}
            >
              <Sparkles size={19} />
            </div>
            <div>
              <div style={{ fontSize: '1.05rem', fontWeight: 800, letterSpacing: '-0.02em', color: '#fff', lineHeight: 1.2 }}>
                GraphMind <span style={{ color: 'var(--primary)' }}>AI</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '5px', marginTop: '2px' }}>
                <span style={{ fontSize: '9.5px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', fontWeight: 600 }}>
                  Agentic RAG Workspace
                </span>
              </div>
            </div>
          </div>

          {mobileMenuOpen && (
            <button
              onClick={() => setMobileMenuOpen(false)}
              style={{ color: 'var(--text-muted)', padding: '4px', borderRadius: 'var(--radius-sm)' }}
              title="Close navigation"
            >
              <X size={18} />
            </button>
          )}
        </div>

        {/* Navigation Links */}
        <nav style={{ padding: '0.9rem 0.75rem', display: 'flex', flexDirection: 'column', gap: '3px' }}>
          <div style={{ padding: '0 0.5rem 0.4rem', fontSize: '10.5px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
            Workspace
          </div>
          {navItems.filter(item => !publicDemo || !['tools','quizzes'].includes(item.id)).map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  setActiveTab(item.id);
                  setMobileMenuOpen(false);
                }}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '0.62rem 0.85rem',
                  borderRadius: 'var(--radius-md)',
                  backgroundColor: isActive ? 'var(--primary-light)' : 'transparent',
                  color: isActive ? 'var(--text-primary)' : 'var(--text-secondary)',
                  fontWeight: isActive ? 600 : 500,
                  fontSize: '0.88rem',
                  border: isActive ? '1px solid rgba(99, 102, 241, 0.35)' : '1px solid transparent',
                  transition: 'all var(--transition-fast)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                  <span style={{ color: isActive ? 'var(--primary)' : 'var(--text-muted)' }}>
                    {item.icon}
                  </span>
                  <span>{item.label}</span>
                </div>
                {item.badge !== undefined && (
                  <Badge variant={isActive ? 'primary' : 'neutral'} size="sm">
                    {item.badge}
                  </Badge>
                )}
              </button>
            );
          })}
        </nav>

        {/* Document Scope Filter Card */}
        <div style={{ padding: '0.85rem', margin: '0.25rem 0.75rem', backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.45rem' }}>
            <span style={{ fontSize: '10.5px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Knowledge Scope
            </span>
            <Layers size={12} style={{ color: selectedDocId ? 'var(--primary)' : 'var(--text-muted)' }} />
          </div>

          <select
            value={selectedDocId || ''}
            onChange={(e) => setSelectedDocId(e.target.value || null)}
            style={{
              width: '100%',
              fontSize: '11.5px',
              padding: '0.4rem 0.55rem',
              backgroundColor: 'var(--bg-card)',
              color: 'var(--text-primary)',
              borderRadius: 'var(--radius-sm)',
              borderColor: selectedDocId ? 'var(--primary)' : 'var(--border-subtle)',
            }}
          >
            <option value="">Global (All Documents)</option>
            {documents.map((doc) => (
              <option key={doc.doc_id} value={doc.doc_id}>
                {doc.filename} ({doc.total_chunks} chunks)
              </option>
            ))}
          </select>

          {selectedDocId && (
            <button
              onClick={() => setSelectedDocId(null)}
              style={{
                marginTop: '6px',
                fontSize: '11px',
                color: 'var(--primary)',
                fontWeight: 500,
                display: 'block',
                textAlign: 'left',
              }}
            >
              Reset to All Documents ×
            </button>
          )}
        </div>

        {/* Spacer */}
        <div style={{ flex: 1 }} />

        {/* Settings & System Diagnostic Trigger */}
        <div style={{ padding: '0.5rem 0.75rem', borderTop: '1px solid var(--border-subtle)' }}>
          <button
            onClick={() => setIsSettingsOpen(true)}
            style={{
              width: '100%',
              display: 'flex',
              alignItems: 'center',
              gap: '0.75rem',
              padding: '0.55rem 0.85rem',
              borderRadius: 'var(--radius-md)',
              color: 'var(--text-secondary)',
              fontSize: '0.85rem',
              fontWeight: 500,
              backgroundColor: 'transparent',
            }}
            onMouseEnter={(e) => {
              e.currentTarget.style.backgroundColor = 'rgba(255, 255, 255, 0.04)';
              e.currentTarget.style.color = 'var(--text-primary)';
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.backgroundColor = 'transparent';
              e.currentTarget.style.color = 'var(--text-secondary)';
            }}
          >
            <Settings size={16} style={{ color: 'var(--text-muted)' }} />
            <span>Settings & Diagnostics</span>
          </button>
        </div>

        {/* Backend Status Footer */}
        <div
          style={{
            padding: '0.85rem 1rem',
            borderTop: '1px solid var(--border-subtle)',
            backgroundColor: 'rgba(0, 0, 0, 0.25)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <div
              style={{
                width: '8px',
                height: '8px',
                borderRadius: '50%',
                backgroundColor:
                  backendStatus === 'online'
                    ? 'var(--accent-emerald)'
                    : backendStatus === 'offline'
                    ? 'var(--accent-rose)'
                    : 'var(--accent-amber)',
                boxShadow:
                  backendStatus === 'online'
                    ? '0 0 8px var(--accent-emerald)'
                    : backendStatus === 'offline'
                    ? '0 0 8px var(--accent-rose)'
                    : 'none',
              }}
            />
            <span style={{ fontSize: '11.5px', color: 'var(--text-secondary)', fontWeight: 500 }}>
              {backendStatus === 'online'
                ? 'Backend Online'
                : backendStatus === 'offline'
                ? 'Backend Offline'
                : 'Connecting...'}
            </span>
          </div>

          <button
            onClick={checkBackendHealth}
            title="Re-check backend connection"
            style={{
              color: 'var(--text-muted)',
              padding: '4px',
              borderRadius: 'var(--radius-sm)',
            }}
          >
            <RefreshCw size={13} className={backendStatus === 'checking' ? 'animate-spin' : ''} />
          </button>
        </div>
      </aside>
    </>
  );
};
