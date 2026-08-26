import React from 'react';
import {
  HelpCircle,
  Sparkles,
  BookOpen,
  BrainCircuit,
  CheckCircle2,
  Clock,
  Layers,
  ArrowRight,
  MessageSquare,
  BarChart3,
} from 'lucide-react';
import { useApp } from '../../context/AppContext';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';

export const QuizzesWorkspace: React.FC = () => {
  const { documents, setActiveTab } = useApp();

  const roadmapFeatures = [
    {
      icon: <BrainCircuit size={20} style={{ color: 'var(--primary)' }} />,
      title: 'Automated Question Generation',
      description:
        'Synthesizes multiple choice, true/false, and open-ended recall challenges directly from indexed document chunks.',
    },
    {
      icon: <CheckCircle2 size={20} style={{ color: 'var(--accent-emerald)' }} />,
      title: 'Source-Grounded Verification',
      description:
        'Every question maps back to exact citations and page numbers in your indexed documents, ensuring zero hallucinations.',
    },
    {
      icon: <Clock size={20} style={{ color: 'var(--accent-amber)' }} />,
      title: 'Adaptive Spaced Repetition',
      description:
        'Dynamic flashcard schedules that trigger retention drills right when memory decay begins, powered by vector distance.',
    },
    {
      icon: <BarChart3 size={20} style={{ color: 'var(--accent-cyan)' }} />,
      title: 'Knowledge Mastery Tracking',
      description:
        'Holistic retention analytics displaying comprehension breakdowns across all indexed documents in Qdrant.',
    },
  ];

  return (
    <div
      className="workspace-padding"
      style={{
        padding: '2.5rem 2rem',
        overflowY: 'auto',
        height: '100%',
        backgroundColor: 'var(--bg-app)',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
      }}
    >
      <div style={{ maxWidth: '800px', width: '100%' }}>
        {/* Hero Card */}
        <div
          style={{
            backgroundColor: 'var(--bg-card)',
            border: '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-lg)',
            padding: '2.5rem 2rem',
            textAlign: 'center',
            boxShadow: 'var(--shadow-sm)',
            position: 'relative',
            overflow: 'hidden',
            marginBottom: '2rem',
          }}
        >
          {/* Background Ambient Glow */}
          <div
            style={{
              position: 'absolute',
              top: '-40px',
              left: '50%',
              transform: 'translateX(-50%)',
              width: '320px',
              height: '160px',
              background: 'radial-gradient(circle, rgba(99, 102, 241, 0.18) 0%, transparent 70%)',
              pointerEvents: 'none',
            }}
          />

          <div
            style={{
              width: '64px',
              height: '64px',
              borderRadius: 'var(--radius-lg)',
              background: 'linear-gradient(135deg, var(--primary) 0%, var(--accent-cyan) 100%)',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#ffffff',
              boxShadow: 'var(--shadow-glow)',
              marginBottom: '1.25rem',
            }}
          >
            <HelpCircle size={32} />
          </div>

          <div style={{ display: 'flex', justifyContent: 'center', marginBottom: '0.75rem' }}>
            <Badge variant="primary" size="md" icon={<Sparkles size={12} />}>
              COMING SOON · v0.2 ROADMAP
            </Badge>
          </div>

          <h2 style={{ fontSize: '1.65rem', fontWeight: 800, color: 'var(--text-primary)', marginBottom: '0.5rem', letterSpacing: '-0.02em' }}>
            Knowledge Quizzes & Active Recall
          </h2>

          <p style={{ fontSize: '0.94rem', color: 'var(--text-secondary)', lineHeight: 1.6, maxWidth: '600px', margin: '0 auto 1.75rem' }}>
            Turn your indexed documents into active recall exercises and self-testing modules. GraphMind will
            automatically generate verified flashcards and quizzes grounded in your Qdrant vector knowledge.
          </p>

          {/* Action buttons */}
          <div style={{ display: 'flex', justifyContent: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
            <Button
              variant="primary"
              size="md"
              onClick={() => setActiveTab('ask')}
              icon={<MessageSquare size={15} />}
            >
              Ask AI to Quiz You in Chat →
            </Button>
            <Button
              variant="secondary"
              size="md"
              onClick={() => setActiveTab('library')}
              icon={<BookOpen size={15} />}
            >
              Manage Documents ({documents.length})
            </Button>
          </div>
        </div>

        {/* Feature Roadmap Grid */}
        <div style={{ marginBottom: '2rem' }}>
          <h3
            style={{
              fontSize: '0.95rem',
              fontWeight: 700,
              color: 'var(--text-primary)',
              marginBottom: '1rem',
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              textTransform: 'uppercase',
              letterSpacing: '0.05em',
            }}
          >
            <Layers size={15} style={{ color: 'var(--primary)' }} />
            Planned Capabilities
          </h3>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
              gap: '1rem',
            }}
          >
            {roadmapFeatures.map((feat, idx) => (
              <div
                key={idx}
                style={{
                  backgroundColor: 'var(--bg-card)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 'var(--radius-md)',
                  padding: '1.25rem',
                  display: 'flex',
                  gap: '1rem',
                  alignItems: 'flex-start',
                  transition: 'border-color var(--transition-fast)',
                }}
              >
                <div
                  style={{
                    width: '40px',
                    height: '40px',
                    borderRadius: 'var(--radius-md)',
                    backgroundColor: 'rgba(255, 255, 255, 0.04)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    flexShrink: 0,
                  }}
                >
                  {feat.icon}
                </div>
                <div>
                  <h4 style={{ fontSize: '0.95rem', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '0.3rem' }}>
                    {feat.title}
                  </h4>
                  <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                    {feat.description}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Tip Banner */}
        <div
          style={{
            backgroundColor: 'rgba(99, 102, 241, 0.08)',
            border: '1px solid rgba(99, 102, 241, 0.25)',
            borderRadius: 'var(--radius-md)',
            padding: '1rem 1.25rem',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '1rem',
            flexWrap: 'wrap',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
            <Sparkles size={20} style={{ color: 'var(--primary)', flexShrink: 0 }} />
            <div style={{ fontSize: '0.84rem', color: '#c7d2fe' }}>
              <strong>Interactive Tip:</strong> In the meantime, you can prompt GraphMind in the Ask tab:{' '}
              <em>"Generate a 3-question quiz with multiple choices based on the uploaded documents."</em>
            </div>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => setActiveTab('ask')}
            style={{ color: '#ffffff', backgroundColor: 'rgba(99, 102, 241, 0.25)', fontSize: '12px' }}
            icon={<ArrowRight size={13} />}
          >
            Try in Ask Tab
          </Button>
        </div>
      </div>
    </div>
  );
};

export default QuizzesWorkspace;
