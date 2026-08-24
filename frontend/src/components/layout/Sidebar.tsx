import React from 'react';
import {
  MessageSquare,
  FileText,
  Search,
  Sparkles,
  Layers,
  RefreshCw,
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
  } = useApp();

  const navItems: { id: TabType; label: string; icon: React.ReactNode; badge?: string | number }[] = [
    { id: 'chat', label: 'Unified Chat', icon: <MessageSquare size={18} /> },
    {
      id: 'documents',
      label: 'Document Base',
      icon: <FileText size={18} />,
      badge: documents.length > 0 ? documents.length : undefined,
    },
    { id: 'search', label: 'Vector Explorer', icon: <Search size={18} /> },
  ];

  return (
    <aside
      style={{
        width: '260px',
        backgroundColor: 'var(--bg-sidebar)',
        borderRight: '1px solid var(--border-subtle)',
        display: 'flex',
        flexDirection: 'column',
        flexShrink: 0,
        height: '100%',
        userSelect: 'none',
      }}
    >
      {/* Brand Header */}
      <div
        style={{
          padding: '1.5rem 1.25rem 1.25rem',
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          alignItems: 'center',
          gap: '0.75rem',
        }}
      >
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
          }}
        >
          <Sparkles size={20} />
        </div>
        <div>
          <h1 style={{ fontSize: '1.05rem', fontWeight: 700, letterSpacing: '-0.02em', color: '#fff' }}>
            GraphMind <span style={{ color: 'var(--primary)' }}>AI</span>
          </h1>
          <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <span style={{ fontSize: '10px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
              Agentic RAG v0.1
            </span>
          </div>
        </div>
      </div>

      {/* Navigation Links */}
      <nav style={{ padding: '1rem 0.75rem', display: 'flex', flexDirection: 'column', gap: '4px' }}>
        {navItems.map((item) => {
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setActiveTab(item.id)}
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                padding: '0.65rem 0.85rem',
                borderRadius: 'var(--radius-md)',
                backgroundColor: isActive ? 'var(--primary-light)' : 'transparent',
                color: isActive ? 'var(--text-primary)' : 'var(--text-secondary)',
                fontWeight: isActive ? 600 : 500,
                border: isActive ? '1px solid rgba(99, 102, 241, 0.3)' : '1px solid transparent',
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

      {/* Document Scope Selector */}
      <div style={{ padding: '0.75rem', margin: '0 0.5rem', borderTop: '1px solid var(--border-subtle)' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.5rem' }}>
          <span style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Query Scope Filter
          </span>
          <Layers size={12} style={{ color: 'var(--text-muted)' }} />
        </div>
        <select
          value={selectedDocId || ''}
          onChange={(e) => setSelectedDocId(e.target.value || null)}
          style={{
            width: '100%',
            fontSize: '12px',
            padding: '0.45rem 0.6rem',
            backgroundColor: 'var(--bg-card)',
            color: 'var(--text-primary)',
            borderColor: selectedDocId ? 'var(--primary)' : 'var(--border-subtle)',
          }}
        >
          <option value="">All Documents (Global)</option>
          {documents.map((doc) => (
            <option key={doc.doc_id} value={doc.doc_id}>
              {doc.filename} ({doc.total_chunks} chunks)
            </option>
          ))}
        </select>
      </div>

      {/* Spacer */}
      <div style={{ flex: 1 }} />

      {/* Backend Status Footer */}
      <div
        style={{
          padding: '0.85rem 1rem',
          borderTop: '1px solid var(--border-subtle)',
          backgroundColor: 'rgba(0, 0, 0, 0.2)',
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
          <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
            {backendStatus === 'online'
              ? 'Backend Online'
              : backendStatus === 'offline'
              ? 'Backend Offline'
              : 'Connecting...'}
          </span>
        </div>
        <button
          onClick={checkBackendHealth}
          title="Re-check backend health"
          style={{
            color: 'var(--text-muted)',
            padding: '4px',
            borderRadius: 'var(--radius-sm)',
          }}
        >
          <RefreshCw size={14} className={backendStatus === 'checking' ? 'animate-spin' : ''} />
        </button>
      </div>
    </aside>
  );
};
