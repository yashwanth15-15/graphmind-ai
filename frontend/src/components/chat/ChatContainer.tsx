import React, { useState, useRef, useEffect } from 'react';
import { Sparkles, Trash2, AlertCircle, FileText } from 'lucide-react';
import type { ChatMessage as ChatMessageType } from '../../types/api';
import { sendUnifiedQuery } from '../../api/client';
import { useApp } from '../../context/AppContext';
import { ChatMessage } from './ChatMessage';
import { ChatInput } from './ChatInput';
import { Button } from '../common/Button';

export const ChatContainer: React.FC = () => {
  const { selectedDocId, selectedDocName, documents, setActiveTab } = useApp();
  const [messages, setMessages] = useState<ChatMessageType[]>([]);
  const [loading, setLoading] = useState(false);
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
      const response = await sendUnifiedQuery(queryText, 5, selectedDocId || undefined);
      const assistantMsg: ChatMessageType = {
        id: `assistant_${Date.now()}`,
        role: 'assistant',
        content: response.answer,
        timestamp: new Date(),
        routeDecision: response.route_decision,
        sources: response.sources,
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err: any) {
      const errorMsg: ChatMessageType = {
        id: `error_${Date.now()}`,
        role: 'assistant',
        content: err.detail || err.message || 'An error occurred while processing your request.',
        timestamp: new Date(),
        isError: true,
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setLoading(false);
    }
  };

  const handleClearHistory = () => {
    setMessages([]);
  };

  const samplePrompts = [
    'What is GraphMind AI and what are its core capabilities?',
    'Summarize the key takeaways from the uploaded documents.',
    'How are passwords and user credentials secured in the system?',
    'Which graph and relational databases are used?',
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', backgroundColor: 'var(--bg-app)' }}>
      {/* Top action bar */}
      <div
        style={{
          padding: '0.6rem 1.5rem',
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          fontSize: '12px',
          color: 'var(--text-muted)',
        }}
      >
        <span>
          {messages.length} message{messages.length === 1 ? '' : 's'} in history
        </span>
        {messages.length > 0 && (
          <Button variant="ghost" size="sm" onClick={handleClearHistory} icon={<Trash2 size={13} />}>
            Clear Chat
          </Button>
        )}
      </div>

      {/* Message List */}
      <div style={{ flex: 1, overflowY: 'auto' }}>
        {messages.length === 0 ? (
          <div
            style={{
              padding: '3rem 1.5rem',
              maxWidth: '640px',
              margin: '0 auto',
              textAlign: 'center',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
            }}
          >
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
              <Sparkles size={28} />
            </div>

            <h3 style={{ fontSize: '1.4rem', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '0.5rem' }}>
              Explore GraphMind Knowledge
            </h3>
            <p style={{ fontSize: '0.95rem', color: 'var(--text-secondary)', lineHeight: 1.5, marginBottom: '2rem' }}>
              Ask questions across your indexed knowledge base. GraphMind automatically routes general questions to
              direct AI and queries Qdrant for grounded document evidence.
            </p>

            {documents.length === 0 && (
              <div
                style={{
                  backgroundColor: 'rgba(245, 158, 11, 0.1)',
                  border: '1px solid rgba(245, 158, 11, 0.25)',
                  borderRadius: 'var(--radius-md)',
                  padding: '1rem',
                  marginBottom: '1.5rem',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.75rem',
                  textAlign: 'left',
                  width: '100%',
                }}
              >
                <AlertCircle size={20} style={{ color: 'var(--accent-amber)', flexShrink: 0 }} />
                <div style={{ flex: 1, fontSize: '0.85rem', color: '#fde68a' }}>
                  No documents indexed yet. Upload a PDF, PPTX, or TXT file to enable grounded RAG answering.
                </div>
                <Button variant="primary" size="sm" onClick={() => setActiveTab('documents')} icon={<FileText size={14} />}>
                  Upload
                </Button>
              </div>
            )}

            <div style={{ width: '100%', textAlign: 'left' }}>
              <span style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: '0.75rem' }}>
                Suggested Prompts
              </span>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '0.6rem' }}>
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
                      transition: 'all var(--transition-fast)',
                    }}
                    onMouseEnter={(e) => {
                      e.currentTarget.style.borderColor = 'var(--primary)';
                      e.currentTarget.style.color = 'var(--text-primary)';
                    }}
                    onMouseLeave={(e) => {
                      e.currentTarget.style.borderColor = 'var(--border-subtle)';
                      e.currentTarget.style.color = 'var(--text-secondary)';
                    }}
                  >
                    "{prompt}"
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          messages.map((msg) => <ChatMessage key={msg.id} message={msg} />)
        )}

        {/* Loading / Thinking Indicator */}
        {loading && (
          <div
            style={{
              padding: '1.25rem 1.5rem',
              display: 'flex',
              alignItems: 'center',
              gap: '1rem',
              backgroundColor: 'rgba(255, 255, 255, 0.03)',
              borderBottom: '1px solid var(--border-subtle)',
            }}
          >
            <div
              style={{
                width: '32px',
                height: '32px',
                borderRadius: 'var(--radius-md)',
                backgroundColor: 'var(--primary)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#fff',
              }}
            >
              <Sparkles size={16} className="animate-spin" />
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
              <span>Retrieving grounding context and synthesizing answer...</span>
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
