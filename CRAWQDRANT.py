import os
import re
import hashlib
import fitz  # PyMuPDF
import uuid
from fastapi import APIRouter, UploadFile, HTTPException
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# ==========================================
# 1. SETUP & CONFIG
# ==========================================
# Load biến môi trường từ file .env
load_dotenv()

router = APIRouter()

# Lấy cấu hình từ biến môi trường
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "laws_collection")

# Kiểm tra biến môi trường quan trọng
if not QDRANT_URL or not QDRANT_API_KEY:
    # Nếu chạy local mà chưa set env thì báo lỗi để biết
    print("⚠️ Cảnh báo: Chưa tìm thấy QDRANT_URL hoặc QDRANT_API_KEY trong biến môi trường.")

# Kết nối Qdrant & Load Model
try:
    print(f"🔌 Đang kết nối Qdrant tại: {QDRANT_URL}...")
    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    print("⏳ Đang tải model embedding (vietnamese-sbert)...")
    # Dùng chung model với file chat để vector không bị lệch
    model = SentenceTransformer('keepitreal/vietnamese-sbert')
    print("✅ Upload Service đã sẵn sàng.")
except Exception as e:
    print(f"❌ Lỗi khởi tạo Upload Service: {e}")


# ==========================================
# 2. HÀM TẠO COLLECTION
# ==========================================
def init_collection():
    """Tạo collection nếu chưa có"""
    try:
        collections = qdrant.get_collections().collections
        existing = [c.name for c in collections]

        if COLLECTION_NAME not in existing:
            qdrant.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=model.get_sentence_embedding_dimension(),
                    distance=Distance.COSINE
                )
            )
            print(f"✅ Đã tạo collection mới: {COLLECTION_NAME}")
        else:
            print(f"✔ Collection '{COLLECTION_NAME}' đã tồn tại.")
    except Exception as e:
        print(f"⚠️ Lỗi kiểm tra collection: {e}")


# Chạy ngay khi khởi động file
init_collection()


# ==========================================
# 3. HÀM XỬ LÝ PDF THÔNG MINH (CORE)
# ==========================================
def extract_and_parse_pdf(file_path: str) -> list:
    """
    Đọc PDF và cắt nhỏ thành từng Điều luật.
    Sử dụng Regex nâng cao để bắt được mọi định dạng Điều luật.
    """
    try:
        doc = fitz.open(file_path)
    except Exception as e:
        print(f"Lỗi mở file PDF: {e}")
        return []

    full_text = ""
    # 1. Gom toàn bộ text
    for page in doc:
        full_text += page.get_text("text") + "\n"

    # Chuẩn hóa văn bản (xóa ký tự BOM, gộp dòng, xóa ký tự lạ)
    full_text = full_text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")

    # 2. Regex tách Điều luật (Bản nâng cấp)
    # (?m)^  : Bắt đầu dòng (multiline)
    # \s* : Chấp nhận khoảng trắng thụt đầu dòng (Quan trọng để bắt Điều 115)
    # Điều   : Chữ Điều
    # \s+    : Khoảng trắng
    # (\d+)  : Số hiệu điều (Group 1)
    # [.:]?  : Dấu chấm hoặc hai chấm hoặc không có
    # \s* : Khoảng trắng thừa
    # (.*)   : Tiêu đề (Group 2)
    pattern = r"(?m)^\s*Điều\s+(\d+)[.:]?\s*(.*)"

    matches = list(re.finditer(pattern, full_text))
    parsed_data = []

    print(f"🔍 Tìm thấy {len(matches)} điều luật trong file.")

    for i, match in enumerate(matches):
        try:
            # Lấy thông tin quan trọng
            article_num = int(match.group(1))  # Số 28 (Int)
            title = match.group(2).strip()  # "Tiền lương"

            # Xác định nội dung của điều này (từ vị trí này đến vị trí điều tiếp theo)
            start_pos = match.start()
            if i + 1 < len(matches):
                end_pos = matches[i + 1].start()
            else:
                end_pos = len(full_text)

            content = full_text[start_pos:end_pos].strip()

            # Tạo bản ghi
            item = {
                "article": article_num,  # Quan trọng: Int
                "title": title if title else f"Điều {article_num}",  # Backup nếu không có tiêu đề
                "content": content,
                "hash": hashlib.sha256(content.encode()).hexdigest()
            }
            parsed_data.append(item)

        except Exception as e:
            print(f"Lỗi parse điều thứ {i}: {e}")
            continue

    return parsed_data


# ==========================================
# 4. HÀM LƯU VÀO QDRANT
# ==========================================
def save_to_qdrant(data_items: list):
    if not data_items:
        return 0

    print("⏳ Đang tạo vector embeddings...")
    # Chỉ vector hóa phần nội dung
    texts = [item["content"] for item in data_items]
    embeddings = model.encode(texts).tolist()

    points = []
    for item, emb in zip(data_items, embeddings):
        # Payload này CHÍNH LÀ cái mà chat_qdrant.py sẽ đọc
        payload = {
            "article": item["article"],  # Để chat lọc theo số
            "title": item["title"],  # Để hiển thị
            "content": item["content"],  # Để AI đọc
            "hash": item["hash"]
        }

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=emb,
            payload=payload
        )
        points.append(point)

    # Upsert theo batch (lô) để tránh quá tải
    batch_size = 50
    total = len(points)

    for i in range(0, total, batch_size):
        batch = points[i:i + batch_size]
        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=batch
        )
        print(f"   --> Đã lưu {min(i + batch_size, total)}/{total} điều luật.")

    return total


# ==========================================
# 5. API ENDPOINT: UPLOAD PDF
# ==========================================
@router.post("/crawl_pdf")
async def crawl_pdf_data(file: UploadFile):
    """
    API Upload file PDF luật.
    Dữ liệu sẽ được tự động cắt, vector hóa và lưu vào Qdrant.
    """
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Chỉ chấp nhận file PDF.")

    temp_path = f"temp_{uuid.uuid4()}.pdf"

    try:
        # Lưu file tạm
        with open(temp_path, "wb") as f:
            f.write(await file.read())

        # Xử lý
        print(f"📂 Đang xử lý file: {file.filename}")
        parsed_data = extract_and_parse_pdf(temp_path)

        if not parsed_data:
            return {"status": "warning",
                    "message": "Không tìm thấy điều luật nào (Kiểm tra xem PDF có phải dạng ảnh không?)."}

        # Lưu Database
        total_saved = save_to_qdrant(parsed_data)

        return {
            "status": "success",
            "filename": file.filename,
            "articles_processed": len(parsed_data),
            "vectors_saved": total_saved,
            "message": "Dữ liệu đã được nạp thành công!"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi hệ thống: {str(e)}")

    finally:
        # Dọn dẹp file tạm
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ==========================================
# 6. API ENDPOINT: XÓA COLLECTION
# ==========================================
@router.delete("/delete_collection")
async def delete_collection_data():
    """
    Xóa toàn bộ dữ liệu trong collection hiện tại.
    """
    try:
        qdrant.delete_collection(collection_name=COLLECTION_NAME)
        print(f"⚠️ Đã xóa collection: {COLLECTION_NAME}")

        # Tạo lại ngay sau khi xóa
        init_collection()

        return {"status": "success", "message": f"Đã xóa sạch dữ liệu trong '{COLLECTION_NAME}'."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xóa collection: {str(e)}")