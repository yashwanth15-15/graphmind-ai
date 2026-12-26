import { publicDemo } from '../../api/mode';
import React from 'react';
import { Modal } from '../common/Modal';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';
import { useApp } from '../../context/AppContext';
import {
  Server,
  Cpu,
  Database,
  Layers,
  Sparkles,
  ShieldCheck,
  RefreshCw,
} from 'lucide-react';

export interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({ isOpen, onClose }) => {
  const { backendStatus, checkBackendHealth, documents, refreshDocuments, loadingDocuments } = useApp();

  if (publicDemo) return (
    <Modal isOpen={isOpen} onClose={onClose} title="Public demo">
      <p>Hosted BM25 search · {backendStatus} · {documents.length} sample documents</p>
      <p>For uploads, vector search and generation, run the full application locally.</p>
      <a href="https://github.com/yashwanth15-15/graphmind-ai">View setup instructions</a>
    </Modal>
  );

  return (
    <Modal isOpen={isOpen} onClose={onClose} title="System Configuration & Diagnostics" maxWidth="620px">
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
        {/* Workspace Identity */}
        <div
          style={{
            backgroundColor: 'var(--bg-card)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-md)',
            padding: '1rem 1.25rem',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.85rem' }}>
            <div
              style={{
                width: '40px',
                height: '40px',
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
              <h4 style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                GraphMind AI Knowledge Workspace
              </h4>
              <p style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                Agentic RAG · Evidence-First Grounding · Structural Knowledge Graph
              </p>
            </div>
          </div>
          <Badge variant="primary" size="sm">
            v0.1.0-beta
          </Badge>
        </div>

        {/* Backend & Services Status Grid */}
        <div>
          <span
            style={{
              fontSize: '11px',
              fontWeight: 700,
              color: 'var(--text-muted)',
              textTransform: 'uppercase',
              letterSpacing: '0.05em',
              display: 'block',
              marginBottom: '0.6rem',
            }}
          >
            Connected AI Stack
          </span>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
            {/* FastAPI Backend */}
            <div
              style={{
                backgroundColor: 'var(--bg-input)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-md)',
                padding: '0.85rem',
                display: 'flex',
                flexDirection: 'column',
                gap: '0.4rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)' }}>
                  <Server size={14} style={{ color: 'var(--primary)' }} />
                  FastAPI Server
                </div>
                <Badge variant={backendStatus === 'online' ? 'emerald' : 'rose'} size="sm">
                  {backendStatus.toUpperCase()}
                </Badge>
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                http://127.0.0.1:8000
              </div>
            </div>

            {/* Qdrant Vector Store */}
            <div
              style={{
                backgroundColor: 'var(--bg-input)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-md)',
                padding: '0.85rem',
                display: 'flex',
                flexDirection: 'column',
                gap: '0.4rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)' }}>
                  <Database size={14} style={{ color: 'var(--accent-cyan)' }} />
                  Qdrant Vector DB
                </div>
                <Badge variant="cyan" size="sm">
                  Port 6333
                </Badge>
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                Collection: <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>graphmind_knowledge</span>
              </div>
            </div>

            {/* Ollama Local LLM */}
            <div
              style={{
                backgroundColor: 'var(--bg-input)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-md)',
                padding: '0.85rem',
                display: 'flex',
                flexDirection: 'column',
                gap: '0.4rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)' }}>
                  <Cpu size={14} style={{ color: 'var(--accent-amber)' }} />
                  Local Inference
                </div>
                <Badge variant="amber" size="sm">
                  Ollama
                </Badge>
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                Model: <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>qwen2.5:3b</span>
              </div>
            </div>

            {/* Document Collection Stats */}
            <div
              style={{
                backgroundColor: 'var(--bg-input)',
                border: '1px solid var(--border-subtle)',
                borderRadius: 'var(--radius-md)',
                padding: '0.85rem',
                display: 'flex',
                flexDirection: 'column',
                gap: '0.4rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)' }}>
                  <Layers size={14} style={{ color: 'var(--accent-violet)' }} />
                  Vector Inventory
                </div>
                <span style={{ fontSize: '11px', fontWeight: 700, color: 'var(--accent-emerald)' }}>
                  {documents.length} docs
                </span>
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                Total indexed chunks:{' '}
                <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>
                  {documents.reduce((acc, d) => acc + (d.total_chunks || 0), 0)}
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Security & Reliability Highlights */}
        <div
          style={{
            backgroundColor: 'rgba(16, 185, 129, 0.08)',
            border: '1px solid rgba(16, 185, 129, 0.22)',
            borderRadius: 'var(--radius-md)',
            padding: '0.85rem 1rem',
            display: 'flex',
            alignItems: 'center',
            gap: '0.75rem',
          }}
        >
          <ShieldCheck size={20} style={{ color: 'var(--accent-emerald)', flexShrink: 0 }} />
          <div style={{ fontSize: '12px', color: '#d1fae5', lineHeight: 1.4 }}>
            <strong>Local Privacy Guaranteed:</strong> All document text chunking, vector embeddings, and LLM synthesis
            execute locally without external data exfiltration.
          </div>
        </div>

        {/* Actions */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            borderTop: '1px solid var(--border-subtle)',
            paddingTop: '1rem',
          }}
        >
          <Button
            variant="secondary"
            size="sm"
            onClick={() => {
              checkBackendHealth();
              refreshDocuments();
            }}
            loading={loadingDocuments}
            icon={<RefreshCw size={13} />}
          >
            Re-check Health & Sync
          </Button>

          <Button variant="ghost" size="sm" onClick={onClose}>
            Done
          </Button>
        </div>
      </div>
    </Modal>
  );
};
