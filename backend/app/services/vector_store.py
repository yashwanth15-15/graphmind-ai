import hashlib
import uuid
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models

class QdrantService:
    def __init__(
        self,
        location: str = "http://localhost:6333",
        collection_name: str = "graphmind_documents",
        vector_size: int = 384,
        api_key: Optional[str] = None
    ):
        # We allow :memory: location for testing
        if location == ":memory:":
            self.client = QdrantClient(location)
        else:
            self.client = QdrantClient(url=location, api_key=api_key, timeout=2.0)
            
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        try:
            collections_response = self.client.get_collections()
            collection_names = [collection.name for collection in collections_response.collections]
            
            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE
                    )
                )
        except Exception as e:
            # We catch exceptions for when Qdrant is completely down, 
            # so the API can still boot, but vector operations will fail later.
            print(f"Warning: Could not connect to Qdrant or create collection: {e}")

    def _generate_id(
        self,
        source: str,
        chunk_index: int,
        doc_id: Optional[str] = None,
        chunk_id: Optional[str] = None
    ) -> str:
        """Generate a deterministic UUID-like string from chunk_id, doc_id, or source and index."""
        if chunk_id:
            try:
                # Check if it's already a valid UUID string
                _ = uuid.UUID(chunk_id)
                return chunk_id
            except (ValueError, AttributeError, TypeError):
                return hashlib.md5(chunk_id.encode('utf-8')).hexdigest()
        unique_string = f"{doc_id or source}_{chunk_index}"
        return hashlib.md5(unique_string.encode('utf-8')).hexdigest()

    def upsert_chunks(self, embedded_chunks: List[Dict[str, Any]]) -> int:
        """
        Takes chunks with embeddings and inserts them into Qdrant.
        Expects chunk to have: text, source, document_type, page_number, chunk_index, embedding
        Optional: doc_id, chunk_id, metadata
        """
        if not embedded_chunks:
            return 0

        points = []
        for chunk in embedded_chunks:
            # Remove embedding from payload, as Qdrant stores it separately
            payload = {k: v for k, v in chunk.items() if k != "embedding"}

            # Generate deterministic ID
            source = payload.get("source", "unknown")
            chunk_index = payload.get("chunk_index", 0)
            doc_id = payload.get("doc_id")
            chunk_id = payload.get("chunk_id")
            point_id = self._generate_id(source, chunk_index, doc_id=doc_id, chunk_id=chunk_id)

            if "chunk_id" not in payload:
                payload["chunk_id"] = point_id
            if "doc_id" not in payload and doc_id:
                payload["doc_id"] = doc_id

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=chunk["embedding"],
                    payload=payload
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        return len(points)

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter_conditions: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors with optional metadata filter conditions.
        """
        try:
            query_filter = None
            if filter_conditions:
                must_conditions = []
                for key, value in filter_conditions.items():
                    if value is not None:
                        must_conditions.append(
                            models.FieldCondition(
                                key=key,
                                match=models.MatchValue(value=value)
                            )
                        )
                if must_conditions:
                    query_filter = models.Filter(must=must_conditions)

            search_result = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k
            ).points

            results = []
            for hit in search_result:
                payload = hit.payload or {}
                results.append({
                    "score": hit.score,
                    **payload
                })
            return results
        except Exception as e:
            print(f"Search failed: {e}")
            return []

    def delete_document(self, doc_id: str) -> int:
        """
        Deletes all vector points associated with a specific doc_id.
        Returns the number of deleted chunks.
        """
        try:
            doc_filter = models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
            count_res = self.client.count(
                collection_name=self.collection_name,
                count_filter=doc_filter
            )
            total_points = count_res.count
            if total_points > 0:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.FilterSelector(filter=doc_filter)
                )
            return total_points
        except Exception as e:
            print(f"Error deleting document {doc_id}: {e}")
            return 0

    def get_document_chunks(self, doc_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Retrieves all indexed chunks for a specific document ordered by chunk_index.
        """
        try:
            doc_filter = models.Filter(
                should=[
                    models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                    models.FieldCondition(key="source", match=models.MatchValue(value=doc_id)),
                ]
            )
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=doc_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )
            if not points:
                return []

            chunks = []
            for p in points:
                pl = p.payload or {}
                chunks.append({
                    "score": 1.0,
                    "text": pl.get("text", ""),
                    "source": pl.get("source", "unknown"),
                    "document_type": pl.get("document_type", "unknown"),
                    "page_number": pl.get("page_number", 1),
                    "chunk_index": pl.get("chunk_index", 0),
                    "doc_id": pl.get("doc_id", doc_id),
                    "chunk_id": pl.get("chunk_id", str(p.id)),
                    "metadata": pl.get("metadata", {})
                })
            chunks.sort(key=lambda x: x.get("chunk_index", 0))
            return chunks
        except Exception as e:
            print(f"Error retrieving chunks for document {doc_id}: {e}")
            return []

    def get_document_metadata(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves aggregated metadata for a specific indexed document.
        """
        try:
            doc_filter = models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=doc_filter,
                limit=1000,
                with_payload=True,
                with_vectors=False
            )
            if not points:
                return None

            first_payload = points[0].payload or {}
            filename = first_payload.get("source", "unknown")
            doc_type = first_payload.get("document_type", "unknown")
            page_numbers = sorted(list({p.payload.get("page_number") for p in points if p.payload and p.payload.get("page_number") is not None}))

            chunk_previews = []
            for p in points:
                pl = p.payload or {}
                chunk_previews.append({
                    "chunk_id": pl.get("chunk_id", str(p.id)),
                    "chunk_index": pl.get("chunk_index", 0),
                    "page_number": pl.get("page_number"),
                    "text_preview": (pl.get("text", "")[:120] + "...") if len(pl.get("text", "")) > 120 else pl.get("text", "")
                })
            chunk_previews.sort(key=lambda x: x["chunk_index"])

            return {
                "doc_id": doc_id,
                "filename": filename,
                "document_type": doc_type,
                "total_chunks": len(points),
                "page_count": len(page_numbers),
                "page_numbers": page_numbers,
                "chunks": chunk_previews
            }
        except Exception as e:
            print(f"Error retrieving metadata for document {doc_id}: {e}")
            return None

    def list_indexed_documents(self) -> List[Dict[str, Any]]:
        """
        Lists all uniquely indexed documents and their summary metadata.
        Optimized to retrieve only lightweight summary metadata fields without full text.
        """
        try:
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                limit=10000,
                with_payload=["doc_id", "source", "document_type", "page_number"],
                with_vectors=False
            )

            docs_map: Dict[str, Dict[str, Any]] = {}
            for p in points:
                pl = p.payload or {}
                doc_id = pl.get("doc_id") or pl.get("source") or "unknown"
                if doc_id not in docs_map:
                    docs_map[doc_id] = {
                        "doc_id": doc_id,
                        "filename": pl.get("source", "unknown"),
                        "document_type": pl.get("document_type", "unknown"),
                        "total_chunks": 0,
                        "pages_set": set()
                    }
                docs_map[doc_id]["total_chunks"] += 1
                if pl.get("page_number") is not None:
                    docs_map[doc_id]["pages_set"].add(pl.get("page_number"))

            result = []
            for doc_id, data in docs_map.items():
                result.append({
                    "doc_id": data["doc_id"],
                    "filename": data["filename"],
                    "document_type": data["document_type"],
                    "total_chunks": data["total_chunks"],
                    "page_count": len(data["pages_set"])
                })
            result.sort(key=lambda x: x["filename"])
            return result
        except Exception as e:
            print(f"Error listing indexed documents: {e}")
            return []

