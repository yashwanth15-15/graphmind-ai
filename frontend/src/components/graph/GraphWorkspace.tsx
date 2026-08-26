import React, { useState, useEffect, useMemo, useRef, useCallback } from 'react';
import {
  Network,
  FileText,
  Search,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  MessageSquare,
  Info,
  X,
} from 'lucide-react';
import { useApp } from '../../context/AppContext';
import { getDocumentDetails } from '../../api/client';
import type { DocumentDetailResponse, ChunkPreview } from '../../types/api';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';
import { LoadingState } from '../common/LoadingState';

// ── Graph Data Model (Extensible for future /api/v1/graph APIs) ──
export interface GraphNode {
  id: string;
  type: 'document' | 'chunk';
  label: string;
  docId: string;
  chunkIndex?: number;
  pageNumber?: number;
  chunkId?: string;
  textPreview?: string;
  totalChunks?: number;
  documentType?: string;
  x: number;
  y: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  label: string;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/**
 * Builds an honest local graph from real document metadata and chunk splits.
 * Document (Hub) ──[CONTAINS_CHUNK]──> Chunk (Satellites)
 */
function buildDocumentChunkGraph(
  docDetails: DocumentDetailResponse[],
  width: number,
  height: number
): GraphData {
  const nodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];

  if (docDetails.length === 0) {
    return { nodes, edges };
  }

  const centerX = width / 2;
  const centerY = height / 2;

  if (docDetails.length === 1) {
    const doc = docDetails[0];
    const docNodeId = `doc_${doc.doc_id}`;
    nodes.push({
      id: docNodeId,
      type: 'document',
      label: doc.filename,
      docId: doc.doc_id,
      totalChunks: doc.total_chunks,
      documentType: doc.document_type,
      x: centerX,
      y: centerY,
    });

    const chunks = doc.chunks || [];
    const chunkCount = chunks.length;
    const radius = Math.min(centerX, centerY) * 0.65;

    chunks.forEach((chunk: ChunkPreview, idx: number) => {
      const chunkIdx = chunk.chunk_index !== undefined ? chunk.chunk_index : idx;
      const chunkNodeId = `chunk_${doc.doc_id}_${chunkIdx}`;
      const angle = (2 * Math.PI * idx) / Math.max(1, chunkCount) - Math.PI / 2;
      const cx = centerX + radius * Math.cos(angle);
      const cy = centerY + radius * Math.sin(angle);

      nodes.push({
        id: chunkNodeId,
        type: 'chunk',
        label: `Chunk #${chunkIdx}`,
        docId: doc.doc_id,
        chunkIndex: chunkIdx,
        pageNumber: chunk.page_number,
        chunkId: chunk.chunk_id,
        textPreview: chunk.text_preview,
        documentType: doc.document_type,
        x: cx,
        y: cy,
      });

      edges.push({
        id: `edge_${docNodeId}_${chunkNodeId}`,
        source: docNodeId,
        target: chunkNodeId,
        label: 'CONTAINS_CHUNK',
      });
    });
  } else {
    const docCount = docDetails.length;
    const clusterRadius = Math.min(centerX, centerY) * 0.6;

    docDetails.forEach((doc, dIdx) => {
      const docAngle = (2 * Math.PI * dIdx) / docCount - Math.PI / 2;
      const docCenterX = centerX + clusterRadius * Math.cos(docAngle);
      const docCenterY = centerY + clusterRadius * Math.sin(docAngle);
      const docNodeId = `doc_${doc.doc_id}`;

      nodes.push({
        id: docNodeId,
        type: 'document',
        label: doc.filename,
        docId: doc.doc_id,
        totalChunks: doc.total_chunks,
        documentType: doc.document_type,
        x: docCenterX,
        y: docCenterY,
      });

      const chunks = doc.chunks || [];
      const chunkCount = chunks.length;
      const satelliteRadius = 110;

      chunks.forEach((chunk: ChunkPreview, cIdx: number) => {
        const chunkIdx = chunk.chunk_index !== undefined ? chunk.chunk_index : cIdx;
        const chunkNodeId = `chunk_${doc.doc_id}_${chunkIdx}`;
        const chunkAngle = (2 * Math.PI * cIdx) / Math.max(1, chunkCount) + docAngle;
        const cx = docCenterX + satelliteRadius * Math.cos(chunkAngle);
        const cy = docCenterY + satelliteRadius * Math.sin(chunkAngle);

        nodes.push({
          id: chunkNodeId,
          type: 'chunk',
          label: `Chunk #${chunkIdx}`,
          docId: doc.doc_id,
          chunkIndex: chunkIdx,
          pageNumber: chunk.page_number,
          chunkId: chunk.chunk_id,
          textPreview: chunk.text_preview,
          documentType: doc.document_type,
          x: cx,
          y: cy,
        });

        edges.push({
          id: `edge_${docNodeId}_${chunkNodeId}`,
          source: docNodeId,
          target: chunkNodeId,
          label: 'CONTAINS_CHUNK',
        });
      });
    });
  }

  return { nodes, edges };
}

export const GraphWorkspace: React.FC = () => {
  const {
    documents,
    setSelectedDocId,
    setActiveTab,
    graphFocusDocId,
  } = useApp();

  const [selectedDocFilter, setSelectedDocFilter] = useState<string>('all');
  const [docDetailsMap, setDocDetailsMap] = useState<Record<string, DocumentDetailResponse>>({});
  const [loadingDetails, setLoadingDetails] = useState<boolean>(false);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState<string>('');

  // Canvas Viewport Pan & Zoom
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState<boolean>(false);
  const [startPan, setStartPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const containerRef = useRef<HTMLDivElement>(null);

  // Sync graphFocusDocId from context if navigated from Ask citation or Document card
  useEffect(() => {
    if (graphFocusDocId) {
      setSelectedDocFilter(graphFocusDocId);
      setSelectedNodeId(`doc_${graphFocusDocId}`);
    }
  }, [graphFocusDocId]);

  // Close node inspector on Escape key
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && selectedNodeId) {
        setSelectedNodeId(null);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [selectedNodeId]);

  // Fetch real chunk details for indexed documents
  useEffect(() => {
    if (documents.length === 0) return;

    const fetchAllDetails = async () => {
      setLoadingDetails(true);
      const newMap: Record<string, DocumentDetailResponse> = {};
      try {
        await Promise.all(
          documents.map(async (doc) => {
            try {
              const res = await getDocumentDetails(doc.doc_id);
              newMap[doc.doc_id] = res;
            } catch {
              newMap[doc.doc_id] = {
                doc_id: doc.doc_id,
                filename: doc.filename,
                document_type: doc.document_type,
                total_chunks: doc.total_chunks,
                page_count: doc.page_count,
                page_numbers: [],
                chunks: [],
              };
            }
          })
        );
        setDocDetailsMap(newMap);
      } finally {
        setLoadingDetails(false);
      }
    };

    fetchAllDetails();
  }, [documents]);

  const activeDocs = useMemo(() => {
    if (selectedDocFilter === 'all') {
      return Object.values(docDetailsMap);
    }
    const single = docDetailsMap[selectedDocFilter];
    return single ? [single] : [];
  }, [selectedDocFilter, docDetailsMap]);

  const graphData = useMemo(() => {
    const width = 860;
    const height = 620;
    return buildDocumentChunkGraph(activeDocs, width, height);
  }, [activeDocs]);

  const nodeMap = useMemo(() => {
    const map = new Map<string, GraphNode>();
    graphData.nodes.forEach((n) => map.set(n.id, n));
    return map;
  }, [graphData.nodes]);

  const selectedNode = useMemo(() => {
    if (!selectedNodeId) return null;
    return nodeMap.get(selectedNodeId) || null;
  }, [selectedNodeId, nodeMap]);

  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.target === containerRef.current || (e.target as HTMLElement).tagName === 'svg') {
      setIsPanning(true);
      setStartPan({ x: e.clientX - pan.x, y: e.clientY - pan.y });
    }
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!isPanning) return;
    setPan({
      x: e.clientX - startPan.x,
      y: e.clientY - startPan.y,
    });
  };

  const handleMouseUp = () => {
    setIsPanning(false);
  };

  const handleResetZoom = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const handleAskAboutNode = (node: GraphNode) => {
    setSelectedDocId(node.docId);
    setActiveTab('ask');
  };

  const isNodeMatching = useCallback(
    (node: GraphNode) => {
      if (!searchTerm.trim()) return false;
      const term = searchTerm.toLowerCase();
      return (
        node.label.toLowerCase().includes(term) ||
        (node.textPreview && node.textPreview.toLowerCase().includes(term)) ||
        (node.chunkId && node.chunkId.toLowerCase().includes(term))
      );
    },
    [searchTerm]
  );

  return (
    <div
      style={{
        display: 'flex',
        height: '100%',
        width: '100%',
        overflow: 'hidden',
        backgroundColor: 'var(--bg-app)',
      }}
    >
      {/* Main Graph Visualization Viewport */}
      <div
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          minWidth: 0,
          height: '100%',
          position: 'relative',
          overflow: 'hidden',
        }}
      >
        {/* Controls Toolbar */}
        <div
          style={{
            padding: '0.65rem 1.25rem',
            borderBottom: '1px solid var(--border-subtle)',
            backgroundColor: 'var(--bg-card)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: '0.75rem',
            zIndex: 10,
          }}
        >
          {/* Document Scope Filter */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <Network size={16} style={{ color: 'var(--primary)' }} />
              <span style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Graph Scope:
              </span>
            </div>

            <select
              value={selectedDocFilter}
              onChange={(e) => {
                setSelectedDocFilter(e.target.value);
                setSelectedNodeId(null);
              }}
              style={{
                fontSize: '12px',
                padding: '3px 8px',
                backgroundColor: 'var(--bg-input)',
                color: 'var(--text-primary)',
                borderRadius: 'var(--radius-md)',
                border: '1px solid var(--border-subtle)',
                maxWidth: '240px',
              }}
            >
              <option value="all">All Documents ({documents.length})</option>
              {documents.map((d) => (
                <option key={d.doc_id} value={d.doc_id}>
                  {d.filename} ({d.total_chunks} chunks)
                </option>
              ))}
            </select>

            {/* Quick Search */}
            <div style={{ position: 'relative', width: '200px' }}>
              <input
                type="text"
                placeholder="Search nodes & chunks..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                style={{
                  width: '100%',
                  paddingLeft: '1.8rem',
                  fontSize: '11px',
                  paddingTop: '3px',
                  paddingBottom: '3px',
                }}
              />
              <Search
                size={12}
                style={{ position: 'absolute', left: '0.55rem', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }}
              />
            </div>
          </div>

          {/* Zoom & View Controls */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              {graphData.nodes.length} nodes · {graphData.edges.length} relations
            </span>

            <div style={{ display: 'flex', alignItems: 'center', gap: '2px', backgroundColor: 'var(--bg-input)', borderRadius: 'var(--radius-sm)', padding: '2px' }}>
              <button
                onClick={() => setZoom((z) => Math.min(z + 0.15, 2.2))}
                style={{ padding: '3px 6px', color: 'var(--text-secondary)' }}
                title="Zoom in"
              >
                <ZoomIn size={14} />
              </button>
              <span style={{ fontSize: '10.5px', color: 'var(--text-muted)', minWidth: '32px', textAlign: 'center', fontFamily: 'var(--font-mono)' }}>
                {Math.round(zoom * 100)}%
              </span>
              <button
                onClick={() => setZoom((z) => Math.max(z - 0.15, 0.4))}
                style={{ padding: '3px 6px', color: 'var(--text-secondary)' }}
                title="Zoom out"
              >
                <ZoomOut size={14} />
              </button>
              <button
                onClick={handleResetZoom}
                style={{ padding: '3px 6px', color: 'var(--text-secondary)' }}
                title="Reset view"
              >
                <RotateCcw size={13} />
              </button>
            </div>
          </div>
        </div>

        {/* Canvas Area */}
        <div
          ref={containerRef}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          style={{
            flex: 1,
            position: 'relative',
            cursor: isPanning ? 'grabbing' : 'grab',
            backgroundColor: 'var(--bg-app)',
            overflow: 'hidden',
            backgroundImage: 'radial-gradient(rgba(255, 255, 255, 0.04) 1px, transparent 1px)',
            backgroundSize: '24px 24px',
          }}
        >
          {loadingDetails && Object.keys(docDetailsMap).length === 0 ? (
            <LoadingState message="Constructing structural Knowledge Graph from Qdrant vector points..." />
          ) : documents.length === 0 ? (
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                height: '100%',
                gap: '1rem',
                color: 'var(--text-muted)',
                textAlign: 'center',
                padding: '2rem',
              }}
            >
              <Network size={44} style={{ color: 'var(--primary)', opacity: 0.7 }} />
              <div>
                <h3 style={{ fontSize: '1.15rem', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '0.25rem' }}>
                  No Knowledge Nodes Available
                </h3>
                <p style={{ fontSize: '0.84rem', color: 'var(--text-muted)', maxWidth: '420px', lineHeight: 1.5 }}>
                  Index documents in the Library to extract chunk nodes and explore their structural relationships.
                </p>
              </div>
              <Button variant="primary" size="sm" onClick={() => setActiveTab('library')} icon={<FileText size={13} />}>
                Go to Library
              </Button>
            </div>
          ) : (
            <svg
              width="100%"
              height="100%"
              style={{ display: 'block' }}
              viewBox="0 0 860 620"
            >
              <g
                transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}
                style={{ transformOrigin: 'center center', transition: isPanning ? 'none' : 'transform 0.05s ease-out' }}
              >
                {/* Edges */}
                {graphData.edges.map((edge) => {
                  const sourceNode = nodeMap.get(edge.source);
                  const targetNode = nodeMap.get(edge.target);
                  if (!sourceNode || !targetNode) return null;

                  const isEdgeActive =
                    selectedNodeId === edge.source || selectedNodeId === edge.target;

                  return (
                    <g key={edge.id}>
                      <line
                        x1={sourceNode.x}
                        y1={sourceNode.y}
                        x2={targetNode.x}
                        y2={targetNode.y}
                        stroke={isEdgeActive ? 'var(--primary)' : 'rgba(255, 255, 255, 0.12)'}
                        strokeWidth={isEdgeActive ? 2 : 1}
                        strokeDasharray={isEdgeActive ? 'none' : '3 3'}
                      />
                    </g>
                  );
                })}

                {/* Nodes */}
                {graphData.nodes.map((node) => {
                  const isSelected = selectedNodeId === node.id;
                  const isDoc = node.type === 'document';
                  const isSearched = isNodeMatching(node);

                  return (
                    <g
                      key={node.id}
                      transform={`translate(${node.x}, ${node.y})`}
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedNodeId(node.id);
                      }}
                      style={{ cursor: 'pointer' }}
                    >
                      {/* Selection / Search Halo */}
                      {(isSelected || isSearched) && (
                        <circle
                          r={isDoc ? 36 : 22}
                          fill="none"
                          stroke={isSelected ? 'var(--primary)' : 'var(--accent-amber)'}
                          strokeWidth={2}
                          strokeDasharray={isSelected ? 'none' : '2 2'}
                          className="animate-pulse"
                          opacity={0.85}
                        />
                      )}

                      {/* Main Node Body */}
                      <circle
                        r={isDoc ? 26 : 14}
                        fill={
                          isDoc
                            ? 'url(#docGrad)'
                            : isSelected
                            ? 'var(--primary)'
                            : 'rgba(20, 26, 46, 0.95)'
                        }
                        stroke={
                          isDoc
                            ? 'rgba(99, 102, 241, 0.85)'
                            : isSelected
                            ? '#a5b4fc'
                            : 'rgba(255, 255, 255, 0.22)'
                        }
                        strokeWidth={isDoc ? 2 : 1.5}
                        style={{
                          filter: isDoc || isSelected ? 'drop-shadow(0 0 10px rgba(99, 102, 241, 0.45))' : 'none',
                          transition: 'all 0.2s ease',
                        }}
                      />

                      {/* Node Label Text */}
                      <text
                        y={isDoc ? 42 : 26}
                        textAnchor="middle"
                        fill={isSelected ? '#ffffff' : isDoc ? '#e2e8f0' : '#94a3b8'}
                        fontSize={isDoc ? '11px' : '9.5px'}
                        fontWeight={isDoc ? 700 : 500}
                        style={{ userSelect: 'none', pointerEvents: 'none' }}
                      >
                        {node.label.length > 20 ? `${node.label.slice(0, 18)}…` : node.label}
                      </text>

                      {/* Center Node Text */}
                      {isDoc ? (
                        <text
                          y={4}
                          textAnchor="middle"
                          fill="#ffffff"
                          fontSize="9.5px"
                          fontWeight={800}
                          style={{ userSelect: 'none', pointerEvents: 'none' }}
                        >
                          DOC
                        </text>
                      ) : (
                        <text
                          y={3}
                          textAnchor="middle"
                          fill="#cbd5e1"
                          fontSize="8.5px"
                          fontWeight={600}
                          style={{ userSelect: 'none', pointerEvents: 'none' }}
                        >
                          #{node.chunkIndex}
                        </text>
                      )}
                    </g>
                  );
                })}

                {/* SVG Gradients */}
                <defs>
                  <linearGradient id="docGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stopColor="#6366f1" />
                    <stop offset="100%" stopColor="#06b6d4" />
                  </linearGradient>
                </defs>
              </g>
            </svg>
          )}

          {/* Graph Legend Overlay */}
          <div
            style={{
              position: 'absolute',
              bottom: '12px',
              left: '12px',
              backgroundColor: 'rgba(12, 16, 32, 0.9)',
              backdropFilter: 'blur(8px)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 'var(--radius-md)',
              padding: '6px 12px',
              fontSize: '11px',
              color: 'var(--text-secondary)',
              display: 'flex',
              alignItems: 'center',
              gap: '12px',
              zIndex: 5,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <div style={{ width: '11px', height: '11px', borderRadius: '50%', background: 'linear-gradient(135deg, #6366f1, #06b6d4)' }} />
              <span>Document Hub</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <div style={{ width: '9px', height: '9px', borderRadius: '50%', backgroundColor: 'rgba(20, 26, 46, 0.95)', border: '1px solid rgba(255,255,255,0.3)' }} />
              <span>Chunk Satellite</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <div style={{ width: '14px', height: '1px', borderTop: '1px dashed rgba(255,255,255,0.35)' }} />
              <span>Contains Chunk</span>
            </div>
          </div>
        </div>
      </div>

      {/* Right Drawer: Selected Node Inspector */}
      {selectedNode && (
        <>
          <div
            className="graph-inspector-backdrop"
            onClick={() => setSelectedNodeId(null)}
          />
          <aside
            className="graph-inspector-panel animate-slide-right"
            style={{
              backgroundColor: 'var(--bg-sidebar)',
              display: 'flex',
              flexDirection: 'column',
              height: '100%',
              overflow: 'hidden',
            }}
          >
            {/* Drawer Header */}
            <div
              style={{
                padding: '0.85rem 1.25rem',
                borderBottom: '1px solid var(--border-subtle)',
                backgroundColor: 'rgba(0, 0, 0, 0.18)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexShrink: 0,
                gap: '0.5rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', minWidth: 0 }}>
                <Info size={15} style={{ color: 'var(--primary)', flexShrink: 0 }} />
                <span style={{ fontSize: '0.88rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                  Node Inspector
                </span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', flexShrink: 0 }}>
                <Badge variant={selectedNode.type === 'document' ? 'primary' : 'cyan'} size="sm">
                  {selectedNode.type.toUpperCase()}
                </Badge>
                <button
                  onClick={() => setSelectedNodeId(null)}
                  style={{
                    color: 'var(--text-muted)',
                    padding: '3px',
                    borderRadius: 'var(--radius-sm)',
                  }}
                  title="Close node inspector"
                  aria-label="Close node inspector"
                >
                  <X size={15} />
                </button>
              </div>
            </div>

            {/* Drawer Body */}
            <div style={{ flex: 1, overflowY: 'auto', padding: '1rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              {/* Primary Label */}
              <div>
                <span style={{ fontSize: '10.5px', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                  {selectedNode.type === 'document' ? 'Document Entity' : 'Chunk Vector Point'}
                </span>
                <h3 style={{ fontSize: '1rem', fontWeight: 700, color: 'var(--text-primary)', marginTop: '2px', wordBreak: 'break-word' }}>
                  {selectedNode.label}
                </h3>
              </div>

              {/* Metadata Details Grid */}
              <div
                style={{
                  backgroundColor: 'var(--bg-card)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 'var(--radius-md)',
                  padding: '0.85rem',
                  display: 'grid',
                  gridTemplateColumns: '1fr 1fr',
                  gap: '0.65rem',
                  fontSize: '11px',
                }}
              >
                <div>
                  <span style={{ color: 'var(--text-muted)', display: 'block' }}>Doc ID</span>
                  <span style={{ fontFamily: 'var(--font-mono)', color: '#a5b4fc', wordBreak: 'break-all' }}>
                    {selectedNode.docId}
                  </span>
                </div>

                {selectedNode.documentType && (
                  <div>
                    <span style={{ color: 'var(--text-muted)', display: 'block' }}>Format</span>
                    <Badge variant="neutral" size="sm">
                      {selectedNode.documentType.toUpperCase()}
                    </Badge>
                  </div>
                )}

                {selectedNode.chunkIndex !== undefined && (
                  <div>
                    <span style={{ color: 'var(--text-muted)', display: 'block' }}>Chunk Index</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                      #{selectedNode.chunkIndex}
                    </span>
                  </div>
                )}

                {selectedNode.pageNumber !== undefined && (
                  <div>
                    <span style={{ color: 'var(--text-muted)', display: 'block' }}>Page / Section</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                      Page {selectedNode.pageNumber}
                    </span>
                  </div>
                )}

                {selectedNode.totalChunks !== undefined && (
                  <div>
                    <span style={{ color: 'var(--text-muted)', display: 'block' }}>Total Chunks</span>
                    <span style={{ fontWeight: 700, color: 'var(--accent-cyan)' }}>
                      {selectedNode.totalChunks} chunks
                    </span>
                  </div>
                )}

                {selectedNode.chunkId && (
                  <div style={{ gridColumn: 'span 2' }}>
                    <span style={{ color: 'var(--text-muted)', display: 'block' }}>Qdrant Point ID</span>
                    <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)', fontSize: '10px' }}>
                      {selectedNode.chunkId}
                    </span>
                  </div>
                )}
              </div>

              {/* Chunk Text Preview */}
              {selectedNode.type === 'chunk' && (
                <div>
                  <span style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', display: 'block', marginBottom: '0.4rem' }}>
                    Chunk Text Preview
                  </span>
                  <div
                    style={{
                      backgroundColor: 'var(--bg-input)',
                      border: '1px solid var(--border-subtle)',
                      borderRadius: 'var(--radius-md)',
                      padding: '0.75rem 0.85rem',
                      fontSize: '0.84rem',
                      color: '#e2e8f0',
                      lineHeight: 1.45,
                      maxHeight: '220px',
                      overflowY: 'auto',
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                    }}
                  >
                    {selectedNode.textPreview || '(No text preview stored for this chunk)'}
                  </div>
                </div>
              )}

              {/* Ask About This Node Action */}
              <div style={{ paddingTop: '0.5rem' }}>
                <Button
                  variant="primary"
                  size="md"
                  style={{ width: '100%' }}
                  onClick={() => handleAskAboutNode(selectedNode)}
                  icon={<MessageSquare size={14} />}
                >
                  Ask About This {selectedNode.type === 'document' ? 'Document' : 'Chunk'} →
                </Button>
              </div>
            </div>
          </aside>
        </>
      )}
    </div>
  );
};

export default GraphWorkspace;
