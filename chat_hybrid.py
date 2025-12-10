import os
import re
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchText, PayloadSchemaType
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# =======================================
# 1. SETUP & CONFIG
# =======================================
load_dotenv()

router = APIRouter()

# Lấy biến môi trường
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "laws_collection")

if not GEMINI_API_KEY:
    raise RuntimeError("[ERROR] Lỗi: Thiếu GEMINI_API_KEY trong file .env")

# --- Cấu hình Gemini ---
genai.configure(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-2.5-flash"

generation_config = {
    "temperature": 0.3,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 4096,
}

safety_settings = {
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
}

system_instruction = (
    "Bạn là Trợ lý Luật sư chuyên về Luật Lao động Việt Nam. "
    "Nhiệm vụ: Trả lời câu hỏi dựa trên các văn bản luật được cung cấp. "
    "Yêu cầu: "
    "1. Trích dẫn rõ ràng (Ví dụ: 'Theo Điều 125...'). "
    "2. Nếu thông tin không có trong văn bản được cung cấp, hãy nói rõ là 'Trong dữ liệu hiện tại không có' và trả lời bằng kiến thức chung."
)

try:
    model_gemini = genai.GenerativeModel(
        model_name=MODEL_NAME,
        generation_config=generation_config,
        safety_settings=safety_settings,
        system_instruction=system_instruction
    )
except Exception as e:
    print(f"[ERROR] Lỗi khởi tạo Gemini: {e}")

# --- Kết nối Qdrant & Load Model Embedding ---
try:
    print(f"[INFO] Đang kết nối Qdrant: {QDRANT_URL}")
    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    # 1. Đảm bảo Index cho trường 'article' (Kiểu INT)
    try:
        qdrant.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="article",
            field_schema=PayloadSchemaType.INTEGER
        )
    except Exception:
        pass

    # 2. Đảm bảo Index cho trường 'content' (Kiểu TEXT)
    try:
        qdrant.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="content",
            field_schema=PayloadSchemaType.TEXT
        )
        print("[INFO] Đã kiểm tra Index Text cho trường 'content'.")
    except Exception:
        pass

    # Load Model
    print("[INFO] Đang tải model embedding (vietnamese-sbert)...")
    sbert = SentenceTransformer("keepitreal/vietnamese-sbert")
    print("[SUCCESS] Chat Service đã sẵn sàng.")

except Exception as e:
    print(f"[ERROR] Lỗi kết nối Qdrant/SBERT: {e}")


# =======================================
# 2. HELPER FUNCTIONS
# =======================================

def embed_text(text: str):
    """Chuyển đổi văn bản thành vector"""
    return sbert.encode(text).tolist()


def search_laws_hybrid(query: str, top_k=5):
    """
    Kỹ thuật Hybrid Search: Kết hợp Vector (Semantic) + Full Text (Keyword)
    """
    print(f"[INFO] Đang chạy Hybrid Search cho: '{query}'")

    unique_results = {}

    # --- BƯỚC A: Vector Search (ĐÃ SỬA: Dùng query_points) ---
    try:
        vector_embedding = embed_text(query)

        # [CHANGE] Thay .search() bằng .query_points()
        results = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=vector_embedding,  # Tham số đổi từ query_vector thành query
            limit=top_k,
            with_payload=True
        ).points  # [CHANGE] Phải truy cập vào thuộc tính .points để lấy list kết quả

        for hit in results:
            unique_results[hit.id] = {
                "score": hit.score,
                "payload": hit.payload,
                "type": "Semantic"
            }
    except Exception as e:
        print(f"[ERROR] Lỗi Vector Search: {e}")

    # --- BƯỚC B: Keyword Search ---
    try:
        keywords = query.lower().replace("?", "").replace("là gì", "").strip()

        # Dùng Scroll cho keyword search (giữ nguyên vì nó đúng)
        keyword_hits = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="content",
                        match=MatchText(text=keywords)
                    )
                ]
            ),
            limit=top_k,
            with_payload=True
        )[0]

        for hit in keyword_hits:
            if hit.id not in unique_results:
                unique_results[hit.id] = {
                    "score": 1.0,
                    "payload": hit.payload,
                    "type": "Keyword"
                }
            else:
                unique_results[hit.id]["type"] = "Hybrid (Strong)"

    except Exception as e:
        print(f"[ERROR] Lỗi Keyword Search: {e}")

    # --- BƯỚC C: Format kết quả ---
    context_list = []
    final_points = list(unique_results.values())

    for item in final_points[:top_k]:
        payload = item["payload"]
        source_type = item["type"]

        article_num = payload.get("article", "?")
        title = payload.get("title", "")
        content = payload.get("content", "Không có nội dung")

        context_list.append(f"--- Tài liệu tham khảo [{source_type}] (Điều {article_num}: {title}) ---\n{content}")

    return "\n\n".join(context_list)


def ask_gemini(user_message: str, context: str):
    """Gửi prompt cuối cùng cho Gemini"""
    if not context:
        prompt = f"""
        Câu hỏi người dùng: "{user_message}"
        Tình trạng: Không tìm thấy văn bản luật nào khớp trong dữ liệu.
        Yêu cầu: Hãy trả lời bằng kiến thức chung của bạn về Luật Lao động VN, nhưng hãy cảnh báo người dùng là thông tin này chưa được kiểm chứng từ cơ sở dữ liệu nội bộ.
        """
    else:
        prompt = f"""
        Sử dụng thông tin pháp lý dưới đây để trả lời câu hỏi.

        === DỮ LIỆU TÌM ĐƯỢC TỪ CƠ SỞ DỮ LIỆU ===
        {context}
        =========================================

        Câu hỏi người dùng: "{user_message}"

        Yêu cầu trả lời:
        1. Trả lời ngắn gọn, đúng trọng tâm câu hỏi.
        2. Bắt buộc trích dẫn nguồn (Ví dụ: "Theo Điều 125...").
        3. Nếu các Điều luật tìm thấy không liên quan đến câu hỏi, hãy bỏ qua chúng và tự trả lời bằng kiến thức của bạn.
        """

    try:
        response = model_gemini.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Lỗi kết nối Gemini: {str(e)}"


# =======================================
# 3. API ENDPOINT
# =======================================

class ChatRequest(BaseModel):
    message: str


@router.post("/chat_qdrant")
async def chat_qdrant_endpoint(request: ChatRequest):
    user_message = request.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống")

    print(f"[INFO] Nhận câu hỏi: {user_message}")

    law_context = ""
    search_method = "Hybrid Search"

    # --- ƯU TIÊN 1: Regex tìm chính xác ---
    match = re.search(r"(?:điều|dieu)\s*[:\.]?\s*(\d+)", user_message, re.IGNORECASE)

    if match:
        article_num_str = match.group(1)
        article_num_int = int(article_num_str)
        print(f"[INFO] Phát hiện ý định tìm Điều {article_num_int}. Đang lọc chính xác...")

        try:
            result = qdrant.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="article",
                            match=MatchValue(value=article_num_int)
                        )
                    ]
                ),
                limit=1,
                with_payload=True
            )[0]

            if result:
                payload = result[0].payload
                law_context = f"--- VĂN BẢN GỐC (Điều {article_num_int}) ---\n{payload.get('content')}"
                search_method = f"Exact Match (Điều {article_num_int})"
            else:
                print(f"[WARN] Không tìm thấy Điều {article_num_int} trong DB.")

        except Exception as e:
            print(f"[ERROR] Lỗi Exact Match: {e}")

    # --- ƯU TIÊN 2: Hybrid Search ---
    if not law_context:
        law_context = search_laws_hybrid(user_message, top_k=4)

    # --- BƯỚC CUỐI: Gửi cho Gemini ---
    answer = ask_gemini(user_message, law_context)

    return {
        "question": user_message,
        "search_method": search_method,
        "context_preview": law_context[:200] + "..." if law_context else "None",
        "answer": answer
    }