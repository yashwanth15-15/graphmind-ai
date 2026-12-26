import { publicDemo } from '../../api/mode';
import React, { useState, useRef, useEffect } from 'react';
import { Sparkles, Trash2, AlertCircle, FileText, ArrowRight } from 'lucide-react';
import type { ChatMessage as ChatMessageType } from '../../types/api';
import { sendUnifiedQuery } from '../../api/client';
import { useApp } from '../../context/AppContext';
import { ChatMessage } from './ChatMessage';
import { ChatInput } from './ChatInput';
import { Button } from '../common/Button';

const generateSessionId = () => {
  return 'session_' + Math.random().toString(36).substring(2, 11) + '_' + Date.now();
};

export const ChatContainer: React.FC = () => {
  const {
    selectedDocId,
    selectedDocName,
    documents,
    setActiveTab,
    setActiveSources,
    setActiveCitationIndex,
  } = useApp();

  const [messages, setMessages] = useState<ChatMessageType[]>([]);
  const [loading, setLoading] = useState(false);
  const [sessionId, setSessionId] = useState<string>(() => generateSessionId());
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading]);

  const handleSendMessage = async (queryText: string) => {
    const userMsg: ChatMessageType = {
      id: `user_${Date.now()}`,
      role: 'user',
      content: queryText,
      timestamp: new Date(),
      docScope: selectedDocId ? selectedDocName : undefined,
    };

    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const response = await sendUnifiedQuery(queryText, 5, selectedDocId || undefined, sessionId);
      const assistantMsg: ChatMessageType = {
        id: `assistant_${Date.now()}`,
        role: 'assistant',
        content: response.answer,
        timestamp: new Date(),
        routeDecision: response.route_decision,
        sources: response.sources || [],
      };
      setMessages((prev) => [...prev, assistantMsg]);
      // Sync evidence panel
      setActiveSources(response.sources || []);
      setActiveCitationIndex(null);
    } catch (err: any) {
      const errorMsg: ChatMessageType = {
        id: `error_${Date.now()}`,
        role: 'assistant',
        content: err.detail || err.message || 'An error occurred while processing your request. Please ensure local AI services are active.',
        timestamp: new Date(),
        isError: true,
      };
      setMessages((prev) => [...prev, errorMsg]);
      setActiveSources([]);
      setActiveCitationIndex(null);
    } finally {
      setLoading(false);
    }
  };

  const handleClearHistory = () => {
    setMessages([]);
    setActiveSources([]);
    setActiveCitationIndex(null);
    setSessionId(generateSessionId());
  };

  const samplePrompts = publicDemo ? [
    'How does hybrid search work?',
    'Why does a major page fault slow a program down?',
    'What is reciprocal rank fusion?',
    'Why does binary search take O(log n) comparisons?',
  ] : [
    'Summarize the uploaded documents',
    'Find the key technical decisions',
    'Compare information across documents',
    'What evidence supports this conclusion?',
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', backgroundColor: 'var(--bg-app)', minWidth: 0 }}>
      {/* Top Action / History Bar */}
      <div
        style={{
          padding: '0.6rem 1.5rem',
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          fontSize: '11.5px',
          color: 'var(--text-muted)',
          flexShrink: 0,
          backgroundColor: 'rgba(0, 0, 0, 0.12)',
        }}
      >
        <span>
          {messages.length} research exchange{messages.length === 1 ? '' : 's'}
        </span>
        {messages.length > 0 && (
          <Button variant="ghost" size="sm" onClick={handleClearHistory} icon={<Trash2 size={12} />} style={{ fontSize: '11px', padding: '2px 8px' }}>
            Clear Session
          </Button>
        )}
      </div>

      {/* Message List */}
      <div style={{ flex: 1, overflowY: 'auto', minHeight: 0 }}>
        {messages.length === 0 ? (
          <div
            style={{
              padding: '3rem 1.5rem',
              maxWidth: '680px',
              margin: '0 auto',
              textAlign: 'center',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
            }}
          >
            {/* Identity Badge Icon */}
            <div
              style={{
                width: '56px',
                height: '56px',
                borderRadius: 'var(--radius-lg)',
                background: 'linear-gradient(135deg, var(--primary) 0%, var(--accent-cyan) 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#fff',
                boxShadow: 'var(--shadow-glow)',
                marginBottom: '1.25rem',
              }}
            >
              <Sparkles size={26} />
            </div>

            <h3 style={{ fontSize: '1.35rem', fontWeight: 800, color: 'var(--text-primary)', marginBottom: '0.4rem', letterSpacing: '-0.02em' }}>
              GraphMind Intelligence
            </h3>
            <p style={{ fontSize: '0.92rem', color: 'var(--text-secondary)', lineHeight: 1.5, marginBottom: '2rem' }}>
              {publicDemo ? 'Search three sample documents. Answers quote matching passages with citations. This demo uses BM25 keyword search, without a language model. Please avoid personal information.' : 'Ask anything across your knowledge base. Queries are automatically routed between direct AI synthesis and Qdrant vector retrieval for grounded evidence.'}
            </p>

            {/* Ingestion notice if library is empty */}
            {documents.length === 0 && (
              <div
                style={{
                  backgroundColor: 'rgba(245, 158, 11, 0.08)',
                  border: '1px solid rgba(245, 158, 11, 0.25)',
                  borderRadius: 'var(--radius-md)',
                  padding: '1rem 1.25rem',
                  marginBottom: '1.75rem',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.75rem',
                  textAlign: 'left',
                  width: '100%',
                }}
              >
                <AlertCircle size={18} style={{ color: 'var(--accent-amber)', flexShrink: 0 }} />
                <div style={{ flex: 1, fontSize: '0.84rem', color: '#fde68a' }}>
                  No indexed documents found. Upload PDF, PPTX, or TXT documents in the Library to enable grounded RAG answering.
                </div>
                <Button variant="primary" size="sm" onClick={() => setActiveTab('library')} icon={<FileText size={13} />}>
                  Open Library
                </Button>
              </div>
            )}

            {/* Suggested Research Prompts */}
            <div style={{ width: '100%', textAlign: 'left' }}>
              <span
                style={{
                  fontSize: '11px',
                  fontWeight: 700,
                  color: 'var(--text-muted)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.06em',
                  display: 'block',
                  marginBottom: '0.75rem',
                }}
              >
                Suggested Research Inquiries
              </span>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(280px, 100%), 1fr))', gap: '0.65rem' }}>
                {samplePrompts.map((prompt, idx) => (
                  <button
                    key={idx}
                    onClick={() => handleSendMessage(prompt)}
                    style={{
                      padding: '0.85rem 1rem',
                      backgroundColor: 'var(--bg-card)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 'var(--radius-md)',
                      textAlign: 'left',
                      fontSize: '0.85rem',
                      color: 'var(--text-secondary)',
                      lineHeight: 1.4,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: '0.5rem',
                      transition: 'all var(--transition-fast)',
                    }}
                    onMouseEnter={(e) => {
                      e.currentTarget.style.borderColor = 'var(--primary)';
                      e.currentTarget.style.color = 'var(--text-primary)';
                      e.currentTarget.style.backgroundColor = 'var(--bg-card-hover)';
                    }}
                    onMouseLeave={(e) => {
                      e.currentTarget.style.borderColor = 'var(--border-subtle)';
                      e.currentTarget.style.color = 'var(--text-secondary)';
                      e.currentTarget.style.backgroundColor = 'var(--bg-card)';
                    }}
                  >
                    <span>"{prompt}"</span>
                    <ArrowRight size={13} style={{ color: 'var(--primary)', flexShrink: 0, opacity: 0.8 }} />
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          messages.map((msg) => <ChatMessage key={msg.id} message={msg} />)
        )}

        {/* Loading Indicator */}
        {loading && (
          <div
            style={{
              padding: '1.25rem 1.75rem',
              display: 'flex',
              alignItems: 'center',
              gap: '1rem',
              backgroundColor: 'rgba(255, 255, 255, 0.025)',
              borderBottom: '1px solid var(--border-subtle)',
            }}
          >
            <div
              style={{
                width: '34px',
                height: '34px',
                borderRadius: 'var(--radius-md)',
                backgroundColor: 'var(--primary)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#fff',
                boxShadow: 'var(--shadow-glow)',
              }}
            >
              <Sparkles size={16} className="animate-spin" />
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
              <span>{publicDemo ? 'Finding matching passages…' : 'Searching Qdrant vectors and synthesizing grounded answer with local Ollama...'}</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input */}
      <ChatInput onSendMessage={handleSendMessage} loading={loading} />
    </div>
  );
};
