import os
import chromadb
from pypdf import PdfReader
from google import genai

# Xác định đường dẫn thư mục data tuyệt đối
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
DEFAULT_PDF_PATH = os.path.join(ROOT_DIR, "data", "company_policy.pdf")

class RAGEngine:
    def __init__(self, pdf_path: str = DEFAULT_PDF_PATH):
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.get_or_create_collection(name="internal_knowledge")
        self.pdf_path = pdf_path
        self.client = genai.Client() 
        self._initialize_db()

    def _initialize_db(self):
        if not os.path.exists(self.pdf_path):
            print(f"[RAG Warning] File {self.pdf_path} chưa tồn tại. Bỏ qua nạp RAG.")
            return

        print(f"[RAG System] Đang xử lý tài liệu PDF: {self.pdf_path}...")
        reader = PdfReader(self.pdf_path)
        raw_text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                raw_text += extracted + "\n"

        chunks = [raw_text[i:i+500] for i in range(0, len(raw_text), 400)]
        documents, embeddings, ids = [], [], []

        for idx, chunk in enumerate(chunks):
            if chunk.strip():
                documents.append(chunk)
                
                # Tạo embedding bằng genai SDK mới
                response = self.client.models.embed_content(
                    model="gemini-embedding-2",
                    contents=chunk,
                )
                embeddings.append(response.embeddings[0].values)
                ids.append(f"chunk_{idx}")

        if documents:
            self.collection.add(documents=documents, embeddings=embeddings, ids=ids)
            print(f"[RAG System] Đã nạp thành công {len(documents)} đoạn tri thức vào ChromaDB.")

    def query_context(self, query: str, top_k: int = 3) -> str:
        if self.collection.count() == 0:
            return ""

        query_emb = self.client.models.embed_content(
            model="gemini-embedding-2",
            contents=query,
        ).embeddings[0].values

        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k
        )
        return "\n---\n".join(results.get('documents', [[]])[0])