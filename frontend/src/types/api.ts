export interface HealthResponse {
  status: string;
  message: string;
}

export interface DocumentSummary {
  doc_id: string;
  filename: string;
  document_type: string;
  total_chunks: number;
  page_count: number;
}

export interface DocumentListResponse {
  total_documents: number;
  documents: DocumentSummary[];
}

export interface ChunkPreview {
  chunk_id?: string;
  chunk_index?: number;
  page_number?: number;
  text_preview?: string;
}

export interface DocumentDetailResponse {
  doc_id: string;
  filename: string;
  document_type: string;
  total_chunks: number;
  page_count: number;
  page_numbers: number[];
  chunks: ChunkPreview[];
}

export interface DocumentDeleteResponse {
  status: string;
  message: string;
  doc_id: string;
  deleted_chunks: number;
}

export interface DocumentIndexResponse {
  doc_id: string;
  filename: string;
  number_of_chunks: number;
  number_of_vectors_stored: number;
  collection_name: string;
}

export interface SearchResultItem {
  score: number;
  text: string;
  source: string;
  page_number?: number;
  chunk_index?: number;
  document_type?: string;
  doc_id?: string;
  chunk_id?: string;
  metadata?: Record<string, any>;
}

export interface SearchResponse {
  query: string;
  results: SearchResultItem[];
}

export interface RAGSource {
  source: string;
  page_number?: number;
  chunk_index?: number;
  score?: number;
  document_type?: string;
  doc_id?: string;
  chunk_id?: string;
  metadata?: Record<string, any>;
}

export interface RouteDecision {
  route: 'DIRECT' | 'DOCUMENT';
  confidence: number;
  reason: string;
}

export interface UnifiedQueryResponse {
  query: string;
  answer: string;
  route_decision: RouteDecision;
  sources: RAGSource[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
  routeDecision?: RouteDecision;
  sources?: RAGSource[];
  isError?: boolean;
  docScope?: string;
}
